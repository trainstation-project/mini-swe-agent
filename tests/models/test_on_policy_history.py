from types import SimpleNamespace

import pytest

from minisweagent.exceptions import FormatError
from minisweagent.models.utils.actions_text import parse_regex_actions
from minisweagent.models.utils.actions_toolcall import TRUNCATED_TOOL_CALL, parse_toolcall_actions
from minisweagent.models.utils.on_policy import keep_rejected_reply

NOT_EXECUTED = "not executed"


def call(call_id: str, arguments: str = '{"command": "touch ran"}', name: str = "bash") -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def parse(reply: dict, finish_reason: str = "tool_calls", **kwargs) -> list[dict]:
    return parse_toolcall_actions(
        [SimpleNamespace(id=c["id"], function=SimpleNamespace(**c["function"])) for c in reply["tool_calls"] or []],
        format_error_template="{{ finish_reason }}|{{ error }}",
        template_kwargs={"finish_reason": finish_reason},
        **kwargs,
    )


def history_after_rejection(reply: dict, parse=parse, **kwargs) -> list[dict]:
    """The messages added to the history for a rejected reply, without `extra`."""
    with pytest.raises(FormatError) as error:
        parse(reply, **kwargs)
    error.value.messages[0]["extra"] |= {"response": {"id": "raw"}, "cost": 0.5}
    keep_rejected_reply(error.value, reply, NOT_EXECUTED)
    kept = error.value.messages[0]["extra"]
    assert (kept["response"], kept["cost"], kept["actions"], kept["interrupt_type"]) == (
        {"id": "raw"},
        0.5,
        [],
        "FormatError",
    )
    assert all(
        "response" not in m["extra"] and m["extra"]["interrupt_type"] == "FormatError" for m in error.value.messages[1:]
    )
    assert "extra" not in reply
    return [{k: v for k, v in m.items() if k != "extra"} for m in error.value.messages]


def test_reply_without_tool_calls_is_kept_before_the_error():
    reply = {"role": "assistant", "content": "\n just talk ", "reasoning_content": " think\n", "tool_calls": None}
    error = "length|No tool calls found in the response. Every response MUST include at least one tool call."
    assert history_after_rejection(reply, finish_reason="length") == [reply, {"role": "user", "content": error}]


@pytest.mark.parametrize(
    ("bad_call", "error"),
    [
        (call("c2", '{"command": "ls'), "Error parsing tool call arguments: Unterminated string starting at"),
        (call("c2", '"ls"'), "Missing 'command' argument in bash tool call."),
        (call("c2", name="python"), "Unknown tool 'python'."),
    ],
)
def test_one_bad_call_rejects_the_turn_and_every_call_is_answered(bad_call, error):
    reply = {
        "role": "assistant",
        "content": "",
        "reasoning_content": "r",
        "tool_calls": [call("c1"), bad_call, call("c3")],
    }
    kept, *results = history_after_rejection(reply)
    assert kept == reply and results[1]["content"].startswith(f"tool_calls|{error}")
    assert [(m["role"], m["tool_call_id"]) for m in results] == [("tool", "c1"), ("tool", "c2"), ("tool", "c3")]
    assert [results[0]["content"], results[2]["content"]] == [NOT_EXECUTED, NOT_EXECUTED]


def test_truncated_tool_calls_are_executed_unless_rejected():
    reply = {
        "role": "assistant",
        "content": None,
        "tool_calls": [call("c1"), call("c2", '{"command": "touch trunca"}')],
    }
    assert [a["command"] for a in parse(reply, finish_reason="length")] == ["touch ran", "touch trunca"]
    assert history_after_rejection(reply, finish_reason="length", reject_truncated=True) == [
        reply,
        {"role": "tool", "tool_call_id": "c1", "content": NOT_EXECUTED},
        {"role": "tool", "tool_call_id": "c2", "content": f"length|{TRUNCATED_TOOL_CALL}"},
    ]


def test_text_mode_reply_is_kept_before_the_error():
    def parse_text(reply: dict) -> list[dict]:
        return parse_regex_actions(
            reply["content"], action_regex=r"```bash\n(.*?)\n```", format_error_template="{{ error }}"
        )

    reply = {"role": "assistant", "content": "```bash\nls\n```\n```bash\npwd\n```", "reasoning_content": "r"}
    error = {"role": "user", "content": "Expected exactly 1 action, found 2."}
    assert history_after_rejection(reply, parse=parse_text) == [reply, error]
