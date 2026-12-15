"""Build Chat Completions SDK arguments without importing the SDK."""

from .protocol import ChatMessage, ChatRequest, parse_tool_arguments, wire_call_id


def encode_chat_payload(
    request: ChatRequest, *, model: str | None = None, deepseek_thinking: str | None = None,
) -> dict:
    params = {"model": model} if model is not None else {}
    params["messages"] = [_message(message) for message in request.messages]
    if request.tools:
        params["tools"] = [{
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            },
        } for tool in request.tools]
    if deepseek_thinking == "disabled":
        params["extra_body"] = {"thinking": {"type": "disabled"}}
    elif deepseek_thinking == "high":
        params["extra_body"] = {"thinking": {"type": "enabled"}}
        params["reasoning_effort"] = "high"
    return params


def wire_arguments(raw: str) -> str:
    """Preserve valid JSON exactly. Only the wire copy of a rejected call is normalized."""
    try:
        parse_tool_arguments(raw)
    except (ValueError, RecursionError, OverflowError):
        return "{}"
    return raw


def _message(message: ChatMessage) -> dict:
    wire = {"role": message.role, "content": message.content}
    if message.tool_calls:
        calls = []
        for item in message.tool_calls:
            calls.append({
                "id": item.wire_id,
                "type": "function",
                "function": {"name": item.name, "arguments": wire_arguments(item.arguments_raw)},
            })
        wire["tool_calls"] = calls
    if message.call_id is not None:
        wire["tool_call_id"] = wire_call_id(message.call_id)
    return wire
