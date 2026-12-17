"""Run mini-SWE-agent on Harbor tasks with the agent on the host and its commands in the Harbor sandbox."""
# Harbor job config: `import_path: minisweagent.run.extra.harbor:HostMiniSweAgent`

import asyncio
import concurrent.futures
import copy
import json
import uuid
from pathlib import Path
from typing import Any

import litellm
from harbor.agents.base import BaseAgent
from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.installed.mini_swe_agent import convert_and_save_trajectory
from harbor.environments.base import BaseEnvironment
from harbor.llms.base import ContextLengthExceededError
from harbor.models.agent.context import AgentContext

from minisweagent import __version__
from minisweagent.agents.default import DefaultAgent
from minisweagent.config import get_config_from_spec
from minisweagent.environments.extra.harbor import Cancelled, HarborEnvironment
from minisweagent.exceptions import FormatError
from minisweagent.models import get_model
from minisweagent.utils.serialize import recursive_merge


class HistoryChanged(Exception):
    """Raised when a request does not start with the messages of the previous request."""


class HarborAgent(DefaultAgent):
    """DefaultAgent for a HarborEnvironment: stops when the run is cancelled and checks that the history only grows."""

    def __init__(self, *args, check_append_only: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.check_append_only = check_append_only
        self.n_format_errors = 0
        self._queried: list[dict] = []

    def query(self) -> dict:
        if self.env.cancelled.is_set():
            raise Cancelled
        if self.check_append_only:
            if self.messages[: len(self._queried)] != self._queried:
                raise HistoryChanged("Messages that the model has already seen were changed or removed.")
            self._queried = copy.deepcopy(self.messages)
        try:
            return super().query()
        except FormatError:
            self.n_format_errors += 1
            raise

    def save(self, path: Path | None, *extra_dicts) -> dict:
        # After cancellation the Harbor agent writes the trajectory: this thread may outlive the trial.
        return super().save(None if self.env.cancelled.is_set() else path, *extra_dicts)


class HostMiniSweAgent(BaseAgent):
    capabilities = AgentCapabilities(atif=True)

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        *args,
        config_file: str | list[str] = "mini",
        config: dict[str, Any] | None = None,
        api_base: str | None = None,
        temperature: float | None = None,
        llm_call_kwargs: dict[str, Any] | None = None,
        max_turns: int | None = None,
        save_each_step: bool = True,
        cancel_grace_sec: float = 5.0,
        check_append_only: bool = True,
        **kwargs,
    ):
        super().__init__(logs_dir, model_name, *args, **kwargs)
        model_kwargs = recursive_merge(
            llm_call_kwargs,
            {k: v for k, v in {"api_base": api_base, "temperature": temperature}.items() if v is not None},
        )
        self.mini_config = recursive_merge(
            *[get_config_from_spec(spec) for spec in ([config_file] if isinstance(config_file, str) else config_file)],
            config,
            {"model": {"model_kwargs": model_kwargs} | ({"model_name": model_name} if model_name else {})},
            {"agent": {"step_limit": max_turns}} if max_turns is not None else {},
        )
        self.save_each_step = save_each_step
        self.cancel_grace_sec = cancel_grace_sec
        self.check_append_only = check_append_only

    @staticmethod
    def name() -> str:
        return "mini-swe-agent-host"

    def version(self) -> str:
        return __version__

    async def setup(self, environment: BaseEnvironment) -> None:
        pass

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        loop = asyncio.get_running_loop()
        # Routers such as vllm-router keep the calls of one session on one engine, where its prefix is cached
        session = {"model": {"model_kwargs": {"extra_headers": {"X-Session-ID": self.session_id}}}}
        config = copy.deepcopy(recursive_merge(session if self.session_id else None, self.mini_config))
        path = self.logs_dir / "mini-swe-agent.trajectory.json"
        config.get("environment", {}).pop("environment_class", None)
        env = HarborEnvironment(harbor_environment=environment, loop=loop, **config.get("environment", {}))
        agent = HarborAgent(
            get_model(config=config.get("model", {})),
            env,
            check_append_only=self.check_append_only,
            **config.get("agent", {}) | {"output_path": path if self.save_each_step else None},
        )
        # one thread per trial: the default executor limits the number of threads
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="mini-swe-agent")
        run = loop.run_in_executor(pool, agent.run, instruction)
        try:
            await asyncio.shield(run)
        except asyncio.CancelledError:
            env.cancel()
            await asyncio.wait([run], timeout=self.cancel_grace_sec)
            raise
        except litellm.exceptions.ContextWindowExceededError as e:
            raise ContextLengthExceededError(str(e)) from e
        finally:
            pool.shutdown(wait=False)
            self._save(agent, path, context)

    def _save(self, agent: HarborAgent, path: Path, context: AgentContext) -> None:
        """Save the trajectory (also as ATIF) and fill Harbor's context from it."""
        cancelled = {"info": {"exit_status": "Cancelled", "submission": ""}} if agent.env.cancelled.is_set() else {}
        data = agent.serialize(cancelled)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2))
        context.cost_usd = data["info"]["model_stats"]["instance_cost"]
        context.metadata = (context.metadata or {}) | {
            "exit_status": data["info"]["exit_status"],
            "n_model_calls": data["info"]["model_stats"]["api_calls"],
            "n_format_errors": agent.n_format_errors,
        }
        try:  # a failure here must not hide the exception that is on its way to Harbor
            convert_and_save_trajectory(path, path.with_name("trajectory.json"), self.session_id or str(uuid.uuid4()))
            metrics = json.loads(path.with_name("trajectory.json").read_text()).get("final_metrics") or {}
        except Exception as e:
            self.logger.warning(f"Could not convert the trajectory to ATIF: {e}")
            return
        context.n_input_tokens = metrics.get("total_prompt_tokens") or 0
        context.n_output_tokens = metrics.get("total_completion_tokens") or 0
        context.n_cache_tokens = metrics.get("total_cached_tokens") or 0
