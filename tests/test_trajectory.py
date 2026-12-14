"""Check the strategy identity and the bounded history classifier."""

from datetime import UTC, datetime
from uuid import uuid4

import pytest

from minicodeagent.context.events import SessionEvent, ToolResultPayload
from minicodeagent.execution.trajectory import same_failed_strategy, strategy_fingerprint

KEY = strategy_fingerprint("edit_file", {"path": "a.py", "new_text": "  x\n"}, "patch")
BASE = {"kind": "file", "target": "a.py", "before": "before", "fingerprint": KEY, "stalled": True}


def history(*entries):
    session, turn = uuid4(), uuid4()
    return tuple(SessionEvent(
        type="tool_result", seq=index, event_id=uuid4(), ts=datetime.now(UTC), session_id=session,
        payload=ToolResultPayload(turn_id=turn, call_id=uuid4(), output="test result", status="error",
                                  details=details),
    ) for index, details in enumerate(entries, 1))


@pytest.mark.parametrize(("middle", "should_block"), [
    ([], True),
    ([{"execution_outcome": "not_started", "error_code": "permission_denied"}], True),
    ([{"execution_outcome": "unknown"}], False),
    ([{"execution_evidence": {"kind": "command", "verified": True}}], False),
    ([{"execution_evidence": {**BASE, "fingerprint": "different"}}], False),
    ([{"execution_evidence": {**BASE, "before": "new"}}], False),
    ([{"execution_evidence": {"kind": "command"}}] * 10, False),
])
def test_only_consecutive_comparable_stalls_block(middle, should_block):
    stalled = {"execution_evidence": BASE}
    assert bool(same_failed_strategy(history(stalled, *middle, stalled), KEY, "a.py", "before")) is should_block


def test_fingerprint_preserves_patch_whitespace_and_argument_order():
    assert strategy_fingerprint("write_file", {"b": 1, "a": 2}) == strategy_fingerprint("write_file", {"a": 2, "b": 1})
    assert strategy_fingerprint("write_file", {}, "  x\n") != strategy_fingerprint("write_file", {}, " x\n")
    assert strategy_fingerprint("run_command", {"argv": ["a", "b"]}) != strategy_fingerprint(
        "run_command", {"argv": ["b", "a"]},
    )
