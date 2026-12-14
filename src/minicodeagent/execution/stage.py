"""Evidence-driven control for a single native edit turn.

The event log is the only durable state. The independent verifier runs outside
this module. A visible green check makes the candidate eligible for handoff.
"""
import ast
from datetime import UTC, datetime
from hashlib import sha256
import json
import re
from pathlib import Path

from ..context.events import HandoffEvidence, StageGradedPayload, StagePlanSeed, StageReplanPayload
from ..protocol import ToolResult, parse_tool_arguments
from .evidence import snapshot
from .trajectory import strategy_fingerprint

REPAIR_LIMIT = 2
EXPLORATION = {"inspect_project", "read_file", "search_code", "list_files"}
MUTATIONS = {"write_file", "edit_file"}
PLAN_FIELDS = tuple(StagePlanSeed.model_fields)


def current_stage(history):
    start = next((i for i in range(len(history)-1, -1, -1) if history[i].type == "user_message"), len(history))
    return history[start:]


def stage_state(history):
    events = current_stage(history)
    opening = events[0].payload if events else None
    seed = opening.stage_plan_seed if opening else None
    plan = (seed or StagePlanSeed.from_task(opening.content if opening else "")).model_dump(mode="json")
    if plan["required_public_tests"] and not plan["test_targets"]:
        plan["test_targets"] = plan["required_public_tests"]
    calls, seen, changed, baseline = {}, set(), {}, {}
    facts, feedback = [], []
    batches = writes = repairs = stale = commands = tests = 0
    last_plan = last_evidence = last_change = last_validation = last_failed = last_repair = repair_failure = 0
    positive = batch_new = attempted_implementation = False
    state = "pending"
    for event in events:
        p = event.payload
        if event.type == "stage_graded":
            state = "completed" if p.status == "passed" else "blocked"
        elif event.type == "turn_finished":
            state = "verifying" if p.status == "completed" else "blocked"
        elif event.type == "stage_replan":
            feedback.append((p.reason, p.source_seq))
            if p.reason == "independent_failure":
                last_failed = repair_failure = event.seq
                positive = False
                state = "repairing"
        elif event.type == "assistant_message" and p.tool_calls:
            if batches:
                stale = 0 if batch_new else stale + 1
            batch_new = False
            batches += 1
            calls.update((c.call_id, c.name) for c in p.tool_calls)
        elif event.type == "tool_result":
            name = calls.get(p.call_id)
            d = p.details
            commands += name in {"run_tests","run_command"}
            tests += name == "run_tests"
            if p.status == "ok" and "stage_plan_patch" in d:
                plan.update(d["stage_plan_patch"])
                last_plan = event.seq
                if not last_change:
                    state = "planned"
                # Rewording a plan is not new environmental evidence.
            observation = d.get("stage_observation")
            if observation and p.status == "ok":
                key = tuple(observation[k] for k in ("path","range_start","range_end","content_sha256","workspace_revision","purpose"))
                if key not in seen:
                    seen.add(key)
                    batch_new = True
                    last_evidence = event.seq
                facts.append({"seq":event.seq, **observation})
                if not last_plan and not last_change:
                    state = "exploring"
            e = d.get("execution_evidence", {})
            if e.get("changed") or e.get("uncertain"):
                positive = False
            effect = d.get("stage_effect")
            if effect and e.get("changed"):
                path = e["target"]
                baseline.setdefault(path, effect["before_signature"])
                after = effect["after_signature"]
                if not after or after == baseline[path] or not effect["in_scope"]:
                    changed.pop(path, None)
                elif effect["before_signature"] != after:
                    # Returning to a previous working revision affects handoff eligibility.
                    changed[path] = event.seq
                if effect["in_scope"]:
                    attempted_implementation = True
                    # A repair can expend its attempt without producing new semantic evidence.
                    if repair_failure > last_repair:
                        last_repair = event.seq
                        repairs += 1
                    state = "implementing"
                    key = ("implementation", path, after)
                    if path in changed and key not in seen:
                        seen.add(key)
                        batch_new = True
                        last_evidence = last_change = event.seq
                        writes += 1
            if e.get("validation_attempt") and type(d.get("exit_code")) is int:
                last_validation = event.seq
                positive = bool(e.get("verified") and changed)
                test_key = ("test", d.get("stage_test_targets"), e.get("revision"), d["exit_code"])
                if test_key not in seen:
                    seen.add(test_key)
                    last_evidence = event.seq
                    batch_new = True
                if d["exit_code"]:
                    last_failed = event.seq
                    if attempted_implementation:
                        repair_failure = event.seq
                    state = "repairing" if attempted_implementation else "testing"
                else:
                    state = "verifying" if positive else "testing"
            if e.get("uncertain") or d.get("execution_outcome") == "unknown":
                state = "blocked"
    contract = opening.stage_contract if opening else None
    plan["required_public_tests"] = list(dict.fromkeys([
        *(contract.required_tests if contract else ()), *plan["test_targets"],
    ]))
    return dict(state=state, plan=plan, plan_seq=last_plan, source_facts=facts,
                effective_files=changed, effective_edits=writes, last_evidence=last_evidence,
                last_validation=last_validation, last_failure=last_failed, last_repair=last_repair,
                repair_pending=repair_failure > last_repair,
                verified=positive, repair_attempts=repairs, tool_batches=batches,
                stale_batches=0 if batch_new else stale + int(bool(batches)), feedback=feedback,
                command_requests=commands, test_requests=tests)


def signature(path, data):
    if data is None:
        return None
    if path.suffix == ".py":
        try:
            tree = ast.parse(data)
            if not tree.body:
                return None
            data = ast.dump(tree).encode()
        except (ValueError, SyntaxError, RecursionError):
            # Invalid Python cannot establish semantic implementation progress.
            return None
    else:
        lines = [line.rstrip() for line in data.splitlines() if line.strip()]
        if path.suffix.lower() in {".toml", ".ini", ".cfg", ".yaml", ".yml", ".sh", ".ps1"}:
            lines = [line for line in lines if not line.lstrip().startswith(b"#")]
        if path.suffix.lower() == ".json" and lines:
            try:
                lines = [json.dumps(json.loads(data), sort_keys=True).encode()]
            except (ValueError, RecursionError):
                return None
        data = b"\n".join(lines)
        if not data:
            return None
    return sha256(data).hexdigest()


def preimage(workspace, call):
    if call.name not in MUTATIONS:
        return None
    try:
        path = workspace.resolve_path(parse_tool_arguments(call.arguments_raw)["path"], expect="write")
        if not path.exists():
            return path, None
        with path.open("rb") as f:
            data = f.read(256 * 1024 + 1)
        if len(data) <= 256 * 1024:
            return path, data
    except (KeyError, OSError, TypeError, ValueError):
        pass
    return None


def _rejected_strategy(call, code, history):
    try:
        args = parse_tool_arguments(call.arguments_raw)
    except (ValueError, RecursionError, OverflowError):
        args = {"raw_arguments": call.arguments_raw}
    fingerprint = strategy_fingerprint(call.name, args, code)
    same = []
    related = []
    for e in reversed(current_stage(history)):
        if e.type != "tool_result":
            continue
        prior = e.payload.details
        if prior.get("execution_evidence", {}).get("verified"):
            break
        if prior.get("rejection_fingerprint") == fingerprint:
            same.append(e.seq)
        if (call.name == "run_command" and prior.get("rejected_tool") == "run_command"
                and prior.get("rejection_code") == "command_denied"):
            related.append(e.seq)
    return fingerprint, list(reversed(same)), list(reversed(related))


def execute(registry, workspace, writer, call, **options):
    history = writer.history
    current = stage_state(history)
    if call.name == "run_command" and current["repair_attempts"] >= REPAIR_LIMIT and current["repair_pending"]:
        return ToolResult(call_id=call.call_id, status="error", output="Repair budget exhausted. Raw commands are unavailable.",
                          details={"error_code":"stage_repair_limit"})
    if call.name in MUTATIONS:
        if not current["plan_seq"]:
            return ToolResult(call_id=call.call_id, status="error", output="Record the stage plan before editing.",
                              details={"error_code":"stage_plan_required"})
        if current["repair_pending"] and current["repair_attempts"] >= REPAIR_LIMIT:
            return ToolResult(call_id=call.call_id, status="error", output="Repair budget exhausted. Preserve diagnostics.",
                              details={"error_code":"stage_repair_limit"})
    old = preimage(workspace, call)
    result = registry.execute(call, workspace, **options)
    d = dict(result.details)
    if call.name == "run_command" and d.get("error_code") == "command_denied":
        public = registry.public_test_targets(workspace)
        recovery = dict(rejection_code="command_denied", allowed_targets=public, execution_outcome="not_started",
                        next_action_hint="Use run_tests with approved visible targets or node_ids. Changing the shell command does not grant approval.")
        d.update(recovery)
        result = result.model_copy(update={"output": result.output + "\nRecovery: " + json.dumps(recovery)})
    if call.name in {"run_tests", "run_command"} and d.get("rejection_code"):
        fingerprint, same, related = _rejected_strategy(call, d["rejection_code"], history)
        d["rejected_tool"] = call.name
        d["rejection_fingerprint"] = fingerprint
        if same or related:
            repeated = dict(stalled=True, same_request_seqs=same, prior_denied_command_seqs=related)
            d["rejection_stall"] = repeated
            result = result.model_copy(update={"output": result.output + "\nRejected strategy repeated: "
                                               + json.dumps(repeated) + ". Select a legal target before retrying."})
    ev = d.get("execution_evidence", {})
    if old and ev.get("changed") and ev.get("kind") == "file":
        path, before = old
        try:
            after = path.read_bytes()
            if sha256(after).hexdigest() == ev["after"] and (before is None or sha256(before).hexdigest() == ev["before"]):
                d["stage_effect"] = dict(before_signature=signature(path,before), after_signature=signature(path,after),
                    in_scope=ev["target"] in current["plan"]["affected_files"])
        except OSError:
            pass
    if call.name in EXPLORATION and result.status == "ok":
        args = parse_tool_arguments(call.arguments_raw)
        rev = snapshot(workspace)
        src = d.get("source_observation", {})
        obs = dict(path=src.get("path", args.get("path",".")), range_start=src.get("start"), range_end=src.get("end"),
                   content_sha256=src.get("shown_sha256") or sha256(result.output.encode()).hexdigest(),
                   workspace_revision=rev.digest if rev else None,
                   purpose=args.get("mode") or args.get("query") or call.name,
                   observed_after_seq=history[-1].seq)
        obs["observed_at"] = datetime.now(UTC).isoformat()
        d["stage_observation"] = obs
    if call.name == "run_tests" and type(d.get("exit_code")) is int:
        try:
            args = parse_tool_arguments(call.arguments_raw)
            d["stage_test_targets"] = json.dumps([args.get("targets"),args.get("node_ids")], sort_keys=True)
        except ValueError:
            pass
    return result.model_copy(update={"details":d})


def feedback_reason(state):
    sent = {reason:seq for reason,seq in state["feedback"]}
    if state["verified"] and state["last_validation"] > sent.get("handoff_ready", 0):
        return "handoff_ready"
    if state["last_failure"] > max(state["last_repair"], sent.get("failed_validation",0)):
        return "failed_validation"
    if state["stale_batches"] >= 2 and state["last_evidence"] >= sent.get("stalled_batches",0):
        return "stalled_batches"
    if not state["effective_edits"] and len(state["source_facts"]) >= 4 and "exploration_without_edit" not in sent:
        return "exploration_without_edit"
    return None


def guidance(writer, remaining):
    history = writer.history
    state = stage_state(history)
    reason = feedback_reason(state)
    if reason and history[-1].type == "tool_result":
        writer.append("stage_replan", StageReplanPayload(turn_id=history[-1].payload.turn_id,
                      source_seq=history[-1].seq, reason=reason))
    msg = (" Work within one stage. Record stage_plan before the first edit. Batch independent reads. "
           "Use run_tests for visible checks. An independent grader controls release of the next stage.")
    if history[-1].type == "stage_replan" and history[-1].payload.reason == "independent_failure":
        reason = "independent_failure"
    if reason is None and history[-1].type == "stage_replan":
        reason = history[-1].payload.reason
    advice = {
        "independent_failure":"Independent acceptance failed. Recheck the public requirements, revise the implementation and rerun the required visible tests.",
        "handoff_ready":"The latest changed revision passed visible validation. If the stated requirements are covered, finish this turn now for independent grading.",
        "failed_validation":"Inspect the latest failed validation and its node diagnostics. Update only the affected plan fields, fix the cause, and retest the changed revision.",
        "stalled_batches":"Recent tool batches yielded no new evidence. Review earlier results, then update the outstanding plan gaps and use a different approach.",
        "exploration_without_edit":"Several observations are already available without a substantive edit. Use those observations for one scoped change or identify the specific unresolved dependency.",
    }
    facts = [f["seq"] for f in state["source_facts"][-5:]]
    paths = list(dict.fromkeys(f["path"] for f in state["source_facts"] if re.fullmatch(r"[\w./-]{1,100}",f["path"])))
    plan_gap = "public task recorded; affected files, implementation steps and test targets needed" if not state["plan_seq"] else "recorded"
    if reason in {"stalled_batches", "exploration_without_edit"}:
        plan = state["plan"]
        pending_files = [f for f in plan["expected_artifacts"] if f not in state["effective_files"]]
        msg += (" Recorded dependencies=" + json.dumps(plan["dependencies"][:3]) +
                "; known facts=" + json.dumps(plan["known_facts"][:2]) +
                "; next planned slice=" + json.dumps(pending_files[:2] or plan["implementation_steps"][:1]) + ".")
    return (msg + f" State={state['state']}; plan={plan_gap}, seq={state['plan_seq']}; recent source seqs={facts}; "
            f"observed paths={json.dumps(paths[-4:])}; pending validation failure seq={state['last_failure'] if not state['verified'] else 0}; "
            f"accepted tool batches remaining={remaining}; repair attempts={state['repair_attempts']}/{REPAIR_LIMIT}. "
            + advice.get(reason,"")
            + (" Reserve the final two batches for a scoped repair and its full visible verification."
               if remaining <= 4 and not state["verified"] else ""))



def handoff_evidence(history, workspace, contract):
    """Prove coverage from approved structured tests on the current candidate."""
    events = current_stage(history)
    if not events or not events[0].payload.content.strip():
        return None
    state = stage_state(history)
    if not state["verified"] or not state["plan_seq"] or state["repair_pending"]:
        return None
    plan = state["plan"]
    changed_files = state["effective_files"].keys() & set(plan["affected_files"])
    if not changed_files or not set(plan["expected_artifacts"]) <= changed_files:
        return None
    rev = snapshot(workspace)
    if rev is None or any(rev.files.get(p) != h for p, h in contract.protected_files.items()):
        return None
    needed = set(contract.required_tests) | set(plan["test_targets"])
    if not needed or not plan["acceptance_criteria"]:
        return None
    approvals, observed_hashes = {}, {}
    covered, failed, receipts = set(), set(), []
    for event in events:
        p = event.payload
        if event.type == "stage_replan" and p.reason == "independent_failure":
            if p.rejected_revision == rev.digest:
                return None
            covered.clear()
            receipts.clear()
        if event.type == "tool_approval_decided" and p.action == "run_tests" and p.approved:
            approvals[p.call_id] = p
        if event.type != "tool_result":
            continue
        d = p.details
        if d.get("execution_outcome") == "unknown":
            return None
        ev = d.get("execution_evidence", {})
        if ev.get("changed"):
            if ev.get("kind") == "file":
                observed_hashes[ev["target"]] = ev.get("after")
            if ev.get("target") in contract.protected_files or set(ev.get("changed_paths", ())) & contract.protected_files.keys():
                return None
        if ev.get("changed") or ev.get("uncertain"):
            covered.clear()
            receipts.clear()
        if not ev.get("validation_attempt"):
            continue
        approval = approvals.get(p.call_id)
        if not approval:
            if not ev.get("verified"):
                return None
            continue
        selectors = {arg for arg in approval.argv if arg.split("::")[0] in dict(approval.test_files)}
        if d.get("exit_code") != 0:
            failed.update(selectors)
            covered.clear()
            receipts.clear()
        elif (ev.get("verified") and p.status == "ok" and approval.workspace_revision == ev.get("revision") == rev.digest
              and all(rev.files.get(path) == h for path,h in approval.test_files)):
            covered.update(selectors)
            receipts.append(event.seq)
    # A coordinator may attest the complete public node inventory of an immutable file.
    for path, nodes in contract.complete_test_files.items():
        if (path in contract.protected_files and nodes and all(n.startswith(path + "::") for n in nodes)
                and set(nodes) <= covered):
            covered.add(path)
    if any(path not in rev.files or observed_hashes.get(path) != rev.files[path] for path in changed_files):
        return None
    if not receipts or not all(s in covered or s.split("::")[0] in covered for s in needed | failed):
        return None
    return HandoffEvidence(workspace_revision=rev.digest, plan_seq=state["plan_seq"],
                           validation_seqs=tuple(receipts), changed_files={p:rev.files[p] for p in sorted(changed_files)})


def checked_grade(grade_path, workspace):
    """Called by a trusted coordinator holding the lease after independent grading."""
    receipt = Path(grade_path)
    if not receipt.is_absolute() or receipt.resolve() != receipt or receipt.is_relative_to(workspace.root):
        raise ValueError("The grade must be a trusted receipt outside the candidate workspace.")
    raw = receipt.read_bytes()
    grade = json.loads(raw)
    code = grade.get("exit_code")
    if grade.get("status") not in ("passed","business_failed") or type(code) != int or not grade.get("tests"):
        raise ValueError("Independent business verdict unavailable.")
    failures = grade.get("failures")
    if (type(grade["tests"]) is not int or grade["tests"] <= 0 or type(failures) is not int
            or not 0 <= failures <= grade["tests"] or code not in (0, 1)
            or (grade["status"] == "passed") != (code == 0) or (code == 0) != (failures == 0)):
        raise ValueError("Inconsistent grade receipt.")
    rev = snapshot(workspace)
    candidate = receipt.parent / "candidate"
    from ..workspace import Workspace
    sealed = snapshot(Workspace(candidate))
    if not rev or not sealed or rev != sealed:
        raise ValueError("Current workspace differs from the independently graded candidate.")
    return grade["status"], sha256(raw).hexdigest(), rev.digest


def record_grade(writer, grade_path, workspace):
    status, receipt_sha, revision = checked_grade(grade_path, workspace)
    h = writer.history
    finished = next(e.payload for e in reversed(h) if e.type == "turn_finished")
    if finished.handoff and finished.handoff.workspace_revision != revision:
        raise ValueError("Grader candidate differs from the frozen handoff.")
    payload = StageGradedPayload(turn_id=h[-1].payload.turn_id, status=status,
        receipt_sha256=receipt_sha, workspace_revision=revision)
    if h[-1].type == "stage_graded" and h[-1].payload == payload:
        return h[-1]
    return writer.append("stage_graded",payload)
