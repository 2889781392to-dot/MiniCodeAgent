"""Identify stalled edits and redundant reads from settled tool results."""

import json
from hashlib import sha256
from uuid import UUID

from ..context.events import ConversationHistory, SessionCreatedPayload, ToolResultPayload
from ..protocol import ToolResult
from .evidence import local_test_edits

_WINDOW = 10


def _read_span(result: ToolResult) -> tuple[tuple[str, str], int, int] | None:
    obs = result.details.get("source_observation")
    if (result.status != "ok" or result.details.get("output_truncated") or " […]" in result.output
            or not isinstance(obs, dict) or obs.get("kind") != "read_file"):
        return None
    path, rev = obs.get("path"), obs.get("revision")
    start, end = obs.get("start"), obs.get("end")
    if not (isinstance(path, str) and path and isinstance(rev, str) and rev
            and type(start) is int and type(end) is int and 1 <= start <= end):
        return None
    return (path, rev), start, end


def suggest_test(history: ConversationHistory, turn_id: UUID, result: ToolResult, remaining: int) -> bool:
    """Advise once after a test edit. Never suppress a read or authorize a command."""
    current = _read_span(result)
    if remaining < 1 or not current:
        return False
    reads = [current]
    for event in reversed(history):
        item = event.payload
        if not isinstance(item, ToolResultPayload):
            continue
        if item.turn_id != turn_id or item.details.get("test_reminder"):
            return False
        if local_test_edits((event,), turn_id):
            break
        # Even a rejected command ends this read-only streak. Don't urge a retry.
        span = _read_span(item)
        if not span:
            return False
        reads.append(span)
    else:
        return False

    spans: dict[tuple[str, str], list[tuple[int, int]]] = {}
    repeated = 0
    for key, start, end in reversed(reads):
        previous = spans.setdefault(key, [])
        # A page can be covered by several earlier pages. Gaps count as new information.
        cursor = start
        for left, right in sorted(previous):
            if left > cursor:
                break
            cursor = max(cursor, right + 1)
        repeated = repeated + 1 if cursor > end else 0
        previous.append((start, end))
    return repeated >= 2 or (remaining == 1 and repeated == 1)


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
