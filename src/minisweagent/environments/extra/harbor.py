"""Execute commands in a Harbor sandbox while the agent runs on the host. See `minisweagent.run.extra.harbor`."""

import asyncio
import base64
import concurrent.futures
import shlex
import subprocess
import threading
import time
from functools import cached_property
from typing import Any

from pydantic import BaseModel

from minisweagent.exceptions import InterruptAgentFlow, Submitted
from minisweagent.utils.serialize import recursive_merge


class HarborEnvironmentConfig(BaseModel):
    cwd: str = ""
    """Working directory in which to execute commands. Empty means the sandbox default."""
    env: dict[str, str] = {}
    """Environment variables to set in the sandbox."""
    timeout: int = 30
    """Timeout for executing commands in the sandbox."""
    timeout_margin: int = 60
    """Extra seconds to wait for the sandbox to return after the timeout."""
    interpreter: list[str] = ["bash", "-c"]
    """Interpreter to use to execute commands. The actual command will be appended as argument to this."""


class Cancelled(InterruptAgentFlow):
    """Raised in the agent thread after the run was cancelled."""

    def __init__(self):
        super().__init__(
            {"role": "exit", "content": "Cancelled", "extra": {"exit_status": "Cancelled", "submission": ""}}
        )


class HarborEnvironment:
    def __init__(
        self,
        *,
        harbor_environment: Any,
        loop: asyncio.AbstractEventLoop,
        config_class: type = HarborEnvironmentConfig,
        **kwargs,
    ):
        """This class executes bash commands in a Harbor sandbox. `loop` is the event loop Harbor runs on."""
        self.config = config_class(**kwargs)
        self.harbor_environment = harbor_environment
        self.loop = loop
        self.cancelled = threading.Event()
        self._running: concurrent.futures.Future | None = None

    def cancel(self):
        """Cancel the running command and refuse further ones."""
        self.cancelled.set()
        if self._running:
            self._running.cancel()

    def _await(self, coroutine):
        """Run a coroutine on Harbor's event loop and wait for its result."""
        self._running = asyncio.run_coroutine_threadsafe(coroutine, self.loop)
        if self.cancelled.is_set():
            self._running.cancel()
        try:
            return self._running.result()
        except concurrent.futures.CancelledError:
            raise Cancelled from None

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        """Execute a command in the Harbor sandbox and return the result as a dict. Sandbox errors are raised."""
        command = action.get("command", "")
        cwd = cwd or self.config.cwd
        timeout = timeout or self.config.timeout
        if self.cancelled.is_set():
            raise Cancelled
        if not isinstance(command, str):
            return self._failed(TypeError(f"command must be a string, not {type(command).__name__}"))
        env = [f"{key}={value}" for key, value in self.config.env.items()]
        # The command is passed encoded: as plain text in the arguments of a process that is still running (e.g. the
        # sandbox's `su -c`), `pkill -f`/`pgrep -f` with a pattern from the command would match the command's own shell
        decode = f'eval "$(printf %s {base64.b64encode(command.encode()).decode()} | base64 -d)"'
        argv = ["exec", "env", *env, "timeout", "-k", "5", str(timeout), *self.config.interpreter, decode]
        # < /dev/null: a command that reads stdin gets EOF instead of hanging
        script = f"{shlex.join(argv)} < /dev/null 2>&1"
        if cwd:
            script = f"cd {shlex.quote(cwd)} && {script}"
        start = time.monotonic()
        try:
            result = self._await(
                asyncio.wait_for(self.harbor_environment.exec(script), timeout + self.config.timeout_margin)
            )
        except asyncio.TimeoutError:  # e.g. a background process of the command keeps the output open
            return self._failed(subprocess.TimeoutExpired(command, timeout))
        text = (result.stdout or "") + (result.stderr or "")
        # 124 and 137 are also exit codes of commands themselves (137: killed for using too much memory)
        if result.return_code in (124, 137) and time.monotonic() - start >= timeout:
            return self._failed(subprocess.TimeoutExpired(command, timeout), text)
        output = {"output": text, "returncode": result.return_code, "exception_info": ""}
        self._check_finished(output)
        return output

    def _failed(self, e: Exception, output: str = "") -> dict[str, Any]:
        return {
            "output": output,
            "returncode": -1,
            "exception_info": f"An error occurred while executing the command: {e}",
            "extra": {"exception_type": type(e).__name__, "exception": str(e)},
        }

    def _check_finished(self, output: dict):
        """Raises Submitted if the output indicates task completion."""
        lines = output.get("output", "").lstrip().splitlines(keepends=True)
        if lines and lines[0].strip() == "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" and output["returncode"] == 0:
            submission = "".join(lines[1:])
            raise Submitted(
                {
                    "role": "exit",
                    "content": submission,
                    "extra": {"exit_status": "Submitted", "submission": submission},
                }
            )

    @cached_property
    def _uname(self) -> dict[str, str]:
        """uname of the sandbox (not of the host the agent runs on), empty if it has no uname."""
        result = self._await(self.harbor_environment.exec("uname -s; uname -r; uname -v; uname -m", timeout_sec=30))
        lines = (result.stdout or "").splitlines() if result.return_code == 0 else []
        return dict(zip(("system", "release", "version", "machine"), lines + [""] * 4))

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return recursive_merge(self.config.model_dump(), self._uname, kwargs)

    def serialize(self) -> dict:
        return {
            "info": {
                "config": {
                    "environment": self.config.model_dump(mode="json"),
                    "environment_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                }
            }
        }
