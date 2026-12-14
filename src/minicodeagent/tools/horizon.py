"""Optional planning and bounded exploration tools for long-running changes."""

import ast
from collections.abc import Callable
from itertools import islice
import json
from typing import Annotated, Literal

from pydantic import Field

from ..context.events import ConversationHistory
from ..protocol import ProtocolModel, ToolCall, ToolResult
from .builtin import MAX_FILE_BYTES, PathArgument, _read_text
from .registry import ToolDefinition, ToolRegistry
from .testing import RunTestsArgs, TestRunner

STAGE_INSTRUCTIONS = (
    "For the current user stage, follow Plan → Execute → Verify → Update. "
    "Inspect the project map and only the source sections needed for the next vertical change. "
    "Use stage_plan once after enough discovery, preferably in the same batch as the first edit. "
    "Record only current objectives and real dependencies. Consult stage_status after an interruption or when needed. "
    "Prefer run_tests with explicit visible test files or node IDs. Keep diagnostics tied to the reported test, change and revision. "
    "Test the final changed revision before reporting completion. Put independent inspections into one batch. "
    "Re-read source after a change, or when the existing range is insufficient."
)

PlanText = Annotated[str, Field(min_length=1, max_length=300)]


class StagePlanArgs(ProtocolModel):
    goal: PlanText
    known_facts: list[PlanText] = Field(default_factory=list, max_length=6)
    files: list[PathArgument] = Field(default_factory=list, max_length=10)
    dependencies: list[PlanText] = Field(default_factory=list, max_length=6)
    steps: list[PlanText] = Field(min_length=1, max_length=6)
    tests: list[PlanText] = Field(min_length=1, max_length=8)
    expected: PlanText
    risks: list[PlanText] = Field(default_factory=list, max_length=6)


class ControlledPlanArgs(ProtocolModel):
    """Only send changed fields after the initial plan."""
    goal: PlanText | None = None
    requirements: list[PlanText] | None = Field(default=None, max_length=8)
    known_facts: list[PlanText] | None = Field(default=None, max_length=8)
    affected_files: list[PathArgument] | None = Field(default=None, min_length=1, max_length=14,
        description="Workspace files in scope for investigation or editing, including read-only dependencies.")
    dependencies: list[PlanText] | None = Field(default=None, max_length=8)
    implementation_steps: list[PlanText] | None = Field(default=None, min_length=1, max_length=8)
    test_targets: list[PlanText] | None = Field(default=None, min_length=1, max_length=12,
        description="Legacy name for required_public_tests.")
    required_public_tests: list[PlanText] | None = Field(default=None, min_length=1, max_length=12,
        description="Public test files or exact nodes to pass on the final revision, in addition to the stage contract.")
    optional_diagnostic_tests: list[PlanText] | None = Field(default=None, max_length=12,
        description="Optional public selectors for diagnosis. Listing one never grants permission to run it.")
    acceptance_criteria: list[PlanText] | None = Field(default=None, max_length=8)
    risks: list[PlanText] | None = Field(default=None, max_length=8)
    expected_artifacts: list[PlanText] | None = Field(default=None, max_length=10,
        description="Optional paths within affected_files that must actually change to deliver this stage.")


class ProjectInspectArgs(ProtocolModel):
    mode: Literal["tree", "map", "symbols", "dependencies", "tests"] = "map"
    path: PathArgument = "."
    symbol: str = Field(default="", max_length=120)
    limit: int = Field(default=24, ge=1, le=60)


class StageStatusArgs(ProtocolModel):
    pass


def stage_progress(history: ConversationHistory) -> dict:
    """Reduce the current turn's progress exclusively from its recorded tools."""
    report = {}
    changed = []
    validation = None
    facts = []
    state = "pending"
    for event in history:
        payload = event.payload
        if event.type == "user_message":
            state = "pending"
            report = {}
            changed = []
            validation = None
            facts = []
        if event.type != "tool_result":
            continue
        details = payload.details
        if payload.status == "ok" and details.get("source_observation"):
            facts.append({"seq": event.seq, **details["source_observation"]})
            if state == "pending":
                state = "discovered"
        if payload.status == "ok" and "stage_plan" in details:
            report = {"seq": event.seq, **details["stage_plan"]}
            if state in ("pending", "discovered"):
                state = "planned"
        evidence = details.get("execution_evidence", {})
        if evidence.get("uncertain") or details.get("execution_outcome") == "unknown":
            state = "blocked"
        if evidence.get("kind") == "file" and not evidence.get("uncertain"):
            if evidence.get("changed"):
                changed.append({"seq": event.seq, "path": evidence["target"], "sha256": evidence["after"]})
                state = "implemented"
            elif evidence.get("stalled") and state in ("discovered", "planned"):
                state = "in_progress"
        if evidence.get("validation_attempt"):
            validation = {"seq": event.seq, "revision": evidence.get("revision"), "exit_code": details.get("exit_code"),
                          "verified": bool(evidence.get("verified")), **details.get("test_diagnostic", {})}
            if not evidence.get("uncertain"):
                state = "verified" if changed and evidence.get("verified") else "testing"
    return {"state": state, "plan": report, "source_facts": facts[-8:], "changes": changed[-8:],
            "last_validation": validation}


def _inspect(args: ProjectInspectArgs, workspace, call_id, public_files=None):
    root = workspace.resolve_path(args.path, expect="file_or_dir")
    candidates = workspace.walk_files(root)
    rows = []
    remaining = 1024 * 1024
    file_count = 0
    for path in islice(candidates, 180):
        relative = workspace.relative_path(path)
        if len(rows) >= args.limit:
            break
        is_test = relative.startswith("tests/") and path.name.startswith("test_")
        if args.mode == "tests" and public_files is not None and relative not in public_files:
            continue
        if args.mode == "tree":
            rows.append(relative)
            continue
        if path.suffix != ".py" or (args.mode == "tests" and not is_test):
            continue
        try:
            size = path.stat().st_size
            if size > min(MAX_FILE_BYTES, remaining):
                continue
            remaining -= size
            text = _read_text(workspace, relative)
            tree = ast.parse(text)
        except (ValueError, OSError, SyntaxError):
            continue
        file_count += 1
        symbols = [n for n in ast.walk(tree) if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))]
        if args.mode == "symbols":
            rows.extend(f"{relative}:{n.lineno}-{n.end_lineno} {n.name}" for n in symbols if not args.symbol or args.symbol in n.name)
        elif args.mode == "tests":
            names = [f"{n.name}:{n.lineno}" for n in symbols if n.name.startswith("test_")]
            rows.append(f"{relative}  {', '.join(names[:16])}")
        else:
            imports = [ast.unparse(n)[:200] for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
            declarations = [f"{n.name}:{n.lineno}" for n in tree.body if isinstance(
                n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            )]
            if args.mode == "dependencies":
                rows.append(f"{relative}  {' | '.join(imports[:12]) or '(no top-level imports)'}")
            else:
                rows.append(f"{relative}  defs={', '.join(declarations[:12])}  imports={' | '.join(imports[:4])}")
    shown = rows[:args.limit]
    return ToolResult(call_id=call_id, status="ok", output="\n".join(shown) or "No matching files or Python symbols.",
        details={"source_observation": {"kind": args.mode, "path": args.path, "shown": len(shown), "parsed": file_count}})


def stage_allowance(history: ConversationHistory, call: ToolCall, *, total: int, commands: int, tests: int) -> str | None:
    admitted = {}
    results = []
    for event in reversed(history):
        if event.type == "user_message":
            break
        if event.type == "assistant_message":
            admitted.update((item.call_id, item.name) for item in event.payload.tool_calls)
        if event.type == "tool_result":
            results.append(event.payload.call_id)
    if len(results) >= total:
        return f"The current stage has used all {total} individual tool results."
    seen = [admitted[i] for i in results if i in admitted]
    if call.name == "run_tests" and seen.count("run_tests") >= tests:
        return f"The current stage has used all {tests} structured test attempts."
    if call.name in ("run_tests", "run_command") and sum(seen.count(x) for x in ("run_tests", "run_command")) >= commands:
        return f"The current stage has used all {commands} command attempts."
    return None


def register_horizon_tools(registry: ToolRegistry, runner: TestRunner, history: Callable[[], ConversationHistory],
                           *, controlled: bool = False) -> None:
    def plan(args, workspace, call_id):
        for name in args.files:
            workspace.resolve_path(name, expect="write")
        if stage_progress(history())["plan"]:
            return ToolResult(call_id=call_id, status="error", output="A plan is already recorded for this turn. Use stage_status.",
                              details={"error_code": "stage_plan_exists"})
        return ToolResult(call_id=call_id, status="ok", output="Current-stage plan: " + args.model_dump_json(),
                          details={"stage_plan": args.model_dump(mode="json")})

    def controlled_plan(args, workspace, call_id):
        from ..execution.stage import current_stage, stage_state
        events = current_stage(history())
        current = stage_state(events)
        changes = args.model_dump(exclude_none=True, mode="json")
        if "required_public_tests" in changes:
            targets = changes.pop("required_public_tests")
            if "test_targets" in changes and changes["test_targets"] != targets:
                return ToolResult(call_id=call_id, status="error", output="Use required_public_tests or the identical legacy test_targets.")
            changes["test_targets"] = targets
        if not current["plan_seq"] and not {"affected_files","implementation_steps","test_targets"} <= changes.keys():
            return ToolResult(call_id=call_id, status="error", output="Include affected_files, implementation_steps and required_public_tests (legacy: test_targets) in the initial plan.")
        updated_after_plan = (current["last_evidence"] > current["plan_seq"]
                              or any(seq > current["plan_seq"] for _, seq in current["feedback"])
                              or any(e.seq > current["plan_seq"] and e.type == "tool_result"
                                     and e.payload.details.get("rejection_code") for e in events))
        if current["plan_seq"] and not updated_after_plan:
            return ToolResult(call_id=call_id, status="error", output="Keep the existing plan until a new observation or diagnostic.")
        for name in changes.get("affected_files",[]):
            workspace.resolve_path(name, expect="write")
        if runner.allowed_files is not None:
            for target in [*changes.get("test_targets", []), *changes.get("optional_diagnostic_tests", [])]:
                try:
                    # Use the same public-file and node checks as the eventual approval preview.
                    path, sep, _ = target.partition("::")
                    selection = RunTestsArgs(node_ids=[target]) if sep else RunTestsArgs(targets=[path])
                    runner.prepare(selection, workspace)
                except (OSError, ValueError):
                    return ToolResult(call_id=call_id, status="error",
                                      output="Choose an available public selector for the plan. Allowed files: "
                                             + json.dumps(registry.public_test_targets(workspace)))
        changes = {k:v for k,v in changes.items() if current["plan"].get(k) != v}
        if not changes:
            return ToolResult(call_id=call_id, status="error", output="No changed planning fields.")
        if not current["plan_seq"]:
            changes = {**current["plan"], **changes}
            if not changes["acceptance_criteria"]:
                changes["acceptance_criteria"] = list(changes["requirements"])
        if "test_targets" in changes:
            contract = events[0].payload.stage_contract if events else None
            changes["required_public_tests"] = list(dict.fromkeys([
                *(contract.required_tests if contract else ()), *changes["test_targets"],
            ]))
        return ToolResult(call_id=call_id, status="ok", output="Recorded stage plan fields: " + ", ".join(changes),
                          details={"stage_plan_patch":changes})

    def status(args, workspace, call_id):
        if controlled:
            from ..execution.stage import stage_state
            evidence = stage_state(history())
            evidence["source_facts"] = evidence["source_facts"][-8:]
            return ToolResult(call_id=call_id,status="ok",output=json.dumps(evidence,ensure_ascii=False))
        return ToolResult(call_id=call_id, status="ok", output=json.dumps(stage_progress(history()), ensure_ascii=False))

    def configured_only(args, workspace, call_id):
        raise RuntimeError("Structured tests require recorded confirmation.")

    def inspect(args, workspace, call_id):
        result = _inspect(args, workspace, call_id, public_files=runner.allowed_files)
        if args.mode == "tests" and runner.allowed_files is not None:
            public = registry.public_test_targets(workspace)
            return result.model_copy(update={
                "output": result.output + "\nAllowed run_tests files (preview): " + json.dumps(public),
                "details": {**result.details, "allowed_targets": public},
            })
        return result

    registry.configure_test_runner(runner)
    registry.track_source_observations(history)
    registry.register(ToolDefinition("run_tests", "Run visible Pytest files or exact node IDs with fixed flags and recorded approval.",
                                     RunTestsArgs, configured_only))
    registry.register(ToolDefinition("inspect_project", "Map project files, Python symbols and imports or list visible test nodes.",
                                     ProjectInspectArgs, inspect))
    if controlled:
        registry.register(ToolDefinition("stage_plan", "Record the current-stage plan; after new evidence send only changed fields.",
                                         ControlledPlanArgs, controlled_plan))
    else:
        registry.register(ToolDefinition("stage_plan", "Record one current-stage plan with files, dependencies, steps, tests and risks.",
                                         StagePlanArgs, plan))
    registry.register(ToolDefinition("stage_status", "Show the plan, sourced observations, changes and last validation in this turn.",
                                     StageStatusArgs, status))
