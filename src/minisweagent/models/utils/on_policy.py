"""Keep replies that fail to parse in the message history (on-policy history)"""

import copy
import time

from pydantic import BaseModel

from minisweagent.exceptions import FormatError


class OnPolicyConfig(BaseModel):
    on_policy_history: bool = True
    """Keep a reply that fails to parse in the history, followed by the error. If False, it is dropped."""
    not_executed_message: str = (
        "Not executed: another tool call in this response was invalid, so none of its tool calls were run."
    )
    """Tool result for the other tool calls of a rejected reply."""
    reject_truncated_tool_calls: bool = False
    """Reject replies cut off at the output token limit even if tool calls were parsed from them."""


def _rejected(reply: dict, error: dict) -> dict:
    """Copy of the reply that takes over the response and cost stored on the error message."""
    extra = {
        "actions": [],
        "response": error["extra"].pop("response", None),
        "cost": error["extra"].pop("cost", 0.0),
        "timestamp": time.time(),
        "interrupt_type": "FormatError",
    }
    return copy.deepcopy(reply) | {"extra": extra}


def keep_rejected_reply(e: FormatError, reply: dict, not_executed_message: str) -> None:
    """Replace the messages of `e` by the rejected reply followed by the error (one tool result per tool call)."""
    error = e.messages[0]
    results = [
        {
            "role": "tool",
            "tool_call_id": call["id"],
            "content": error["content"] if call["id"] == error["extra"].get("tool_call_id") else not_executed_message,
            "extra": {"interrupt_type": "FormatError"},
        }
        for call in reply.get("tool_calls") or []
    ]
    e.messages = (_rejected(reply, error), *(results or [error]))


def keep_rejected_response(e: FormatError, response: dict, not_executed_message: str) -> None:
    """Like `keep_rejected_reply`, for a Responses API response."""
    error = e.messages[0]
    call_ids = [
        i.get("call_id") or i.get("id") for i in response.get("output") or [] if i.get("type") == "function_call"
    ]
    results = [
        {
            "type": "function_call_output",
            "call_id": call_id,
            "output": error["content"][0]["text"]
            if call_id == error["extra"].get("tool_call_id")
            else not_executed_message,
            "extra": {"interrupt_type": "FormatError"},
        }
        for call_id in call_ids
    ]
    e.messages = (_rejected(response, error), *(results or [error]))
