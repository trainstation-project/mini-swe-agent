"""Check the mini-SWE-agent trajectories of a Harbor job. Exits with 1 if a history is not append-only.
Usage: python -m minisweagent.run.extra.harbor_check JOB_DIR
"""

import json
import sys
from collections import Counter
from pathlib import Path

SAMPLING = ("temperature", "top_p", "top_k", "min_p", "max_tokens", "chat_template_kwargs")


def extra(message: dict) -> dict:
    return message.get("extra") or {}


def is_format_error(message: dict) -> bool:
    return extra(message).get("interrupt_type") == "FormatError"


def check_trajectory(messages: list[dict], stats: Counter) -> list[str]:
    """Add the counts of one trajectory to `stats` and return what is wrong with its history."""
    problems, prompt_tokens = [], []
    replies = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    if any(is_format_error(m) for m in messages[: replies[0] if replies else None]):
        problems.append("format error before the first reply: the rejected reply was dropped")
    for n, i in enumerate(replies):
        reply, last = messages[i], n + 1 == len(replies)
        results = messages[i + 1 : len(messages) if last else replies[n + 1]]
        response = extra(reply).get("response") or {}
        usage = response.get("usage") or {}
        stats["replies"] += 1
        stats["without reasoning"] += not reply.get("reasoning_content")
        stats["finish_reason=length"] += (response.get("choices") or [{}])[0].get("finish_reason") == "length"
        stats["command timeouts"] += sum(extra(m).get("exception_type") == "TimeoutExpired" for m in results)
        stats["max context"] = max(stats["max context"], usage.get("total_tokens") or 0)
        prompt_tokens.append(usage.get("prompt_tokens") or 0)
        calls = [call.get("id") for call in reply.get("tool_calls") or []]
        answered = [m.get("tool_call_id") for m in results if m.get("role") == "tool"]
        # the last turn submits or was interrupted, so its later calls have no result
        if answered != (calls[: len(answered)] if last else calls):
            problems.append(f"message {i}: tool calls {calls} are answered by {answered}")
        errors = [m for m in results if is_format_error(m)]
        if is_format_error(reply):
            stats["format errors"] += 1
            if not errors or (not calls and results[0].get("role") != "user"):
                problems.append(f"message {i}: rejected reply is not followed by its error")
        elif errors:
            problems.append(f"message {i + 1 + results.index(errors[0])}: format error without the rejected reply")
    for n, (before, after) in enumerate(zip(prompt_tokens, prompt_tokens[1:])):
        if after < before:
            problems.append(f"prompt_tokens fall from {before} to {after} at model call {n + 2}")
    return problems


def check_job(job_dir: Path) -> int:
    trials = sorted(
        {p.parent for p in job_dir.glob("*/result.json")} | {p.parents[1] for p in job_dir.glob("*/agent/*.json")}
    )
    stats, exits, rewards, exceptions, sampling, bad = Counter(), Counter(), Counter(), Counter(), Counter(), {}
    for trial in trials:
        result = json.loads(path.read_text()) if (path := trial / "result.json").exists() else {}
        exceptions[(result.get("exception_info") or {}).get("exception_type") or "none"] += 1
        verifier = result.get("verifier_result") or {}
        rewards[json.dumps(verifier.get("rewards"), sort_keys=True) if verifier else "not verified"] += 1
        if not (path := trial / "agent" / "mini-swe-agent.trajectory.json").exists():
            exits["no trajectory"] += 1
            continue
        trajectory = json.loads(path.read_text())
        exits[trajectory["info"].get("exit_status") or "none"] += 1
        kwargs = ((trajectory["info"].get("config") or {}).get("model") or {}).get("model_kwargs") or {}
        kwargs = kwargs | (kwargs.get("extra_body") or {})
        sampling[json.dumps({k: kwargs[k] for k in SAMPLING if k in kwargs}, sort_keys=True)] += 1
        if problems := check_trajectory(trajectory["messages"], stats):
            bad[trial.name] = problems

    def show(title: str, counts: Counter) -> None:
        print(f"{title}:")
        for key, count in counts.most_common():
            print(f"  {count:6d}  {key}")

    print(f"{len(trials)} trials in {job_dir}")
    show("exit_status", exits)
    show("rewards", rewards)
    show("exceptions (HistoryChanged means that a request did not start with the previous one)", exceptions)
    show("model_kwargs", sampling)
    replies = stats["replies"] or 1
    print(f"model calls: {stats['replies']}, max context: {stats['max context']} tokens")
    print(
        f"  replies without reasoning_content: {stats['without reasoning']} ({stats['without reasoning'] / replies:.1%})"
    )
    print(f"  finish_reason=length: {stats['finish_reason=length']}, format errors: {stats['format errors']}")
    print(f"  command timeouts: {stats['command timeouts']}")
    print(f"trials with a broken history: {len(bad)}")
    for name, problems in bad.items():
        print(
            f"  {name}: " + "; ".join(problems[:5]) + (f"; and {len(problems) - 5} more" if len(problems) > 5 else "")
        )
    return 1 if bad or exceptions["HistoryChanged"] else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(check_job(Path(sys.argv[1])))
