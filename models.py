from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

# Read .env into the environment
load_dotenv()


# --- The two neutral shapes the harness and the model speak in. --------------
@dataclass
class ToolCall:
    """A request from the model to run a tool. It is DATA, not an action.

    name — which tool the model wants (e.g. "write_file").
    args — the arguments it wants to pass (e.g. {"path": "notes.md", ...}).
    id   — Anthropic's id for this request, used to match a tool RESULT back to it.
    """
    name: str
    args: dict
    id: str = ""


@dataclass
class ModelResponse:
    """What the model hands back from one complete() call.

    text       — any natural-language text it produced this turn.
    tool_calls — tools it wants the harness to run. An EMPTY list means "I'm done."
    """
    text: str = ""
    tool_calls: list = field(default_factory=list)


# --- The Anthropic adapter 
class AnthropicModel:
    """Speaks to Claude. Translates the harness's (messages, tools) into Anthropic's
    content-block format and the reply back into a ModelResponse, so the harness never
    has to know anything about the API."""

    def __init__(self, model: str) -> None:
        from anthropic import Anthropic
        key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not key or key.startswith("sk-ant-..."):
            raise RuntimeError("Set a real ANTHROPIC_API_KEY in .env")
        # max_retries: the API occasionally returns 429 (rate limit) or 529 (overloaded).
        # The SDK retries those automatically with backoff; we bump it from the default 2
        # so a brief overload becomes a short pause, not a crashed cell.
        self.client = Anthropic(api_key=key, max_retries=6)
        self.name = model

    def complete(self, messages: list, tools: list) -> ModelResponse:
        from anthropic import NOT_GIVEN  # the SDK's "omit this parameter" sentinel

        # Our tiny tool dicts -> Anthropic's tool schema.
        api_tools = [{
            "name": t["name"],
            "description": t["description"],
            "input_schema": {
                "type": "object",
                "properties": {k: {"type": "string", "description": v} for k, v in t["args"].items()},
                "required": list(t["args"]),
            },
        } for t in tools]

        # Our neutral messages -> Anthropic content blocks. The subtle bit: a tool RESULT
        # must reference the tool_use id of the request it answers, so they can be matched.
        api_msgs = []
        for m in messages:
            if m["role"] == "tool":
                api_msgs.append({"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": m["id"], "content": m["content"]}]})
            elif m["role"] == "assistant" and m.get("tool_calls"):
                blocks = ([{"type": "text", "text": m["content"]}] if m["content"] else [])
                blocks += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.args}
                           for c in m["tool_calls"]]
                api_msgs.append({"role": "assistant", "content": blocks})
            else:
                api_msgs.append({"role": m["role"], "content": m["content"]})

        # Pass NOT_GIVEN (not None) when there are no tools -- tools=None is a 400 error.
        r = self.client.messages.create(
            model=self.name, max_tokens=1024, messages=api_msgs,
            tools=api_tools or NOT_GIVEN)

        text = "".join(b.text for b in r.content if b.type == "text")
        calls = [ToolCall(b.name, dict(b.input), b.id) for b in r.content if b.type == "tool_use"]
        return ModelResponse(text=text, tool_calls=calls)


def get_model() -> AnthropicModel:
    """Read MODEL_NAME from the environment and return an Anthropic model.

    One knob, one provider. No silent fallback: if MODEL_NAME is unset, it says what to fix.
    """
    name = os.environ.get("MODEL_NAME", "").strip()
    if not name:
        raise RuntimeError("MODEL_NAME is not set. Add it to .env, e.g. MODEL_NAME=claude-sonnet-4-6")
    return AnthropicModel(name)
