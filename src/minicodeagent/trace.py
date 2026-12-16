"""Read-only, allowlisted projection of validated session events for offline review."""
from importlib.resources import files
import json
from pathlib import Path

from .context.replay import SessionReplayResult
from .execution.evidence import gate_evidence

_TOOLS = frozenset("""
    list_files read_file search_code run_command write_file edit_file run_tests retrieve_archive
    inspect_project stage_plan stage_status
""".split())
_REASONS = frozenset("""
    model_stop tool_batch_limit provider_call_limit output_length context_budget interrupted
    completion_unverified unverified timeout budget_stop stage_passed model_error
""".split())


def _number(value):
    return value if type(value) is int and 0 <= value < 2**53 else None


def _tool_row(item, name, aliases):
    details = item.details
    evidence = details.get("execution_evidence")
    evidence = evidence if isinstance(evidence, dict) else {}
    kind = "Tool"
    fields = {}
    if evidence.get("kind") == "file" and evidence.get("changed") is True and item.status == "ok":
        kind = "Edit"
        target = evidence.get("target")
        if isinstance(target, str):
            fields["File"] = aliases.setdefault(target, f"File {len(aliases)+1:02}")
        fields["Change"] = "Created" if evidence.get("before") is None else "Modified"
    if evidence.get("validation_attempt") is True or name == "run_tests":
        kind = "Test" if evidence.get("validation_attempt") else "Tool"
        fields["Verified"] = "Yes" if item.status == "ok" and evidence.get("verified") is True else "No"
        cases = evidence.get("failed_cases")
        if isinstance(cases, list):
            fields["Failed or errored cases"] = len(cases)
        count = _number(evidence.get("tests_passed"))
        if count is not None:
            fields["Tests passed (verified run)"] = count if evidence.get("verified") else "Unverified"
    code = details.get("exit_code")
    if type(code) is int:
        fields["Exit code"] = code
    status = item.status
    if details.get("execution_outcome") in ("unknown", "not_started"):
        fields["Execution"] = details["execution_outcome"]
        if status == "error":
            status = details["execution_outcome"]
    return kind, status, fields


def project_trace(replay: SessionReplayResult) -> dict:
    """No raw messages, command lines, tool output, file paths or provider identifiers."""
    history = replay.state.history
    rows, calls, requests, approvals, aliases = [], {}, {}, {}, {}
    start = history[0].ts
    turn = 0
    status = "empty"
    for event in history:
        item = event.payload
        label = event.type.replace("_", " ")
        kind, outcome, facts = "Session", "recorded", {}
        match event.type:
            case "user_message":
                turn += 1
                status = "open"
                label = f"Turn {turn}"
            case "model_request_started":
                kind, outcome, label = "Model", "registered", f"Request {len(requests)+1:02}"
                requests[item.request_id] = event.seq
                facts = {"Trigger": item.trigger, "Attempt": item.attempt}
            case "assistant_message":
                kind, outcome, label = "Model", "received", "Response"
                facts = {"Request": requests.get(item.request_id), "Tool calls": len(item.tool_calls),
                         "Rejected calls": len(item.rejected_tool_calls)}
                if item.usage is not None:
                    facts.update(Input=item.usage.input_tokens, Output=item.usage.output_tokens)
                if item.finish_reason in ("stop", "tool_calls", "length", "content_filter"):
                    outcome = item.finish_reason
                if item.tool_calls:
                    facts["Requested"] = ", ".join(
                        call.name if call.name in _TOOLS else "other tool" for call in item.tool_calls
                    )
                for call in item.tool_calls:
                    calls[call.call_id] = (call.name if call.name in _TOOLS else "other tool", event.seq)
            case "tool_approval_decided":
                kind, outcome, label = "Approval", "approved" if item.approved else "denied", item.action
                approvals[item.call_id] = event.seq
            case "tool_result":
                label, origin = calls.get(item.call_id, ("other tool", None))
                kind, outcome, facts = _tool_row(item, label, aliases)
                facts["Proposed at"] = origin
                if item.call_id in approvals:
                    facts["Approval"] = approvals[item.call_id]
            case "compaction_committed":
                kind, outcome, label = "Context", "committed", " + ".join(item.levels)
                facts = {"Before": item.before_tokens, "After": item.after_tokens,
                         "Estimated savings": item.before_tokens - item.after_tokens,
                         "Trigger": item.trigger, "Replacements": len(item.replacements)}
            case "completion_gate_feedback" | "stage_replan":
                kind, outcome = "Gate", item.reason
            case "stage_graded":
                kind, outcome = "Gate", item.status
            case "turn_finished":
                kind, outcome, status = "Gate", item.status, item.status
                label = item.reason if item.reason in _REASONS else "Turn finished"
        rows.append(dict(seq=event.seq, seconds=round((event.ts - start).total_seconds(), 2),
                         turn=turn, kind=kind, label=label, status=outcome, facts=facts))

    current = replay.state.current_turn
    changed, revision, failed = gate_evidence(history, current.turn_id) if current else (False, None, False)
    return dict(title="Local session", status=status, rows=rows, pending=len(replay.pending_calls),
                unknown=len(replay.unknown_call_ids), changed=changed,
                verification="Unresolved" if failed else "Verified revision" if revision else "No current receipt")


def export_trace(path: Path, replay: SessionReplayResult | None) -> None:
    if path.suffix.lower() != ".html":
        raise ValueError("Expected .html")
    assets = files("minicodeagent")
    data = project_trace(replay) if replay is not None else json.loads(
        assets.joinpath("trace-demo.json").read_text(encoding="utf-8")
    )
    # Never interpolate session text into HTML or executable JavaScript.
    encoded = json.dumps(data, ensure_ascii=True, separators=(",", ":")).replace("<", "\\u003c")
    page = assets.joinpath("trace.html").read_text(encoding="utf-8").replace("{{TRACE_DATA}}", encoded)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(page)
