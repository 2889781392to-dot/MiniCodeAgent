"""Match repeated no-progress edits from the settled session prefix."""

import json
from hashlib import sha256

from ..context.events import ConversationHistory, SessionCreatedPayload, ToolResultPayload

_WINDOW = 10


def strategy_fingerprint(name: str, params: dict, patch: str | None = None) -> str:
    data = json.dumps([name, params, patch], sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return sha256(data.encode()).hexdigest()


def same_failed_strategy(history: ConversationHistory, fingerprint: str, target: str, before: str | None) -> tuple[int, ...]:
    metadata = history[0].payload if history else None
    inherited = metadata.parent_through_seq if isinstance(metadata, SessionCreatedPayload) else None
    examined = 0
    latest_failure = None
    for event in reversed(history[inherited or 0:]):
        payload = event.payload
        if not isinstance(payload, ToolResultPayload):
            continue
        if payload.details.get("execution_outcome") == "unknown":
            break
        item = payload.details.get("execution_evidence")
        if not isinstance(item, dict) or item.get("kind") not in {"file", "command"}:
            continue
        examined += 1
        if examined > _WINDOW or item.get("verified") or item.get("changed") or item.get("uncertain"):
            break
        if item.get("kind") != "file" or item.get("target") != target:
            continue
        if item.get("fingerprint") != fingerprint or item.get("before") != before or not item.get("stalled"):
            break
        if latest_failure is not None:
            return event.seq, latest_failure
        latest_failure = event.seq
    return ()
