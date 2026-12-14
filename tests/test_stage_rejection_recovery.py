"""A denied execution stays visible to the next model request and never satisfies handoff."""
import json
from pathlib import Path
import sys

from minicodeagent.agent import AgentLoop
from minicodeagent.config import LoopLimits
from minicodeagent.context.builder import ContextBuilder
from minicodeagent.execution.stage import execute as execute_stage_tool, handoff_evidence, stage_state
from minicodeagent.tools.builtin import register_builtin_tools
from minicodeagent.tools.horizon import register_horizon_tools
from minicodeagent.tools.registry import ToolRegistry
from minicodeagent.tools.runtime import RuntimeTools
from minicodeagent.tools.testing import TestRunner as PublicRunner
from test_stage_controller import Script, call, edit, setup
from test_stage_handoff import contract


PUBLIC = "tests/test_app.py"
DIAGNOSTIC = "tests/test_extra.py"
CUSTOM = "tests/test_new.py"


def stage(handle, script, rule, allowed):
    registry = ToolRegistry(RuntimeTools(lambda request: request.action != "run_command"))
    register_builtin_tools(registry, confirm_command=lambda *_: False)
    register_horizon_tools(registry, PublicRunner(Path(sys.executable), frozenset(allowed)),
                           lambda: handle.writer.history, controlled=True)
    return AgentLoop(script, registry, handle.workspace, handle.writer, ContextBuilder(),
                     LoopLimits(max_tool_batches=15, max_provider_calls=19),
                     task_mode="edit", stage_controller=True, stage_contract=rule)


def plan(required, optional=()):
    return call("stage_plan", affected_files=["app.py"], expected_artifacts=["app.py"],
                implementation_steps=["Correct the public answer"], required_public_tests=list(required),
                optional_diagnostic_tests=list(optional))


def test_public_plan_discovery_diagnostics_and_handoff(tmp_path):
    project, service = setup(tmp_path)
    for path in (DIAGNOSTIC, CUSTOM):
        (project / path).write_text("def test_ok(): assert True\n", encoding="utf8")
    rule = contract(project)
    script = Script([
        [call("inspect_project", mode="tests")],
        [plan([PUBLIC], [CUSTOM])],
        [plan([PUBLIC], [DIAGNOSTIC]), edit(3)],
        [call("run_tests", targets=[DIAGNOSTIC])],
        [call("run_tests", targets=[PUBLIC])],
    ])
    with service.create(project) as h:
        outcome = stage(h, script, rule, [PUBLIC, DIAGNOSTIC]).run_turn("Fix and verify the public answer")
        history = h.writer.history
        assert outcome.reason == "stage_handoff_ready"
        results = [e for e in history if e.type == "tool_result"]
        assert set(results[0].payload.details["allowed_targets"]) == {PUBLIC, DIAGNOSTIC}
        assert CUSTOM not in results[0].payload.output
        assert results[1].payload.status == "error"
        assert "stage_plan_patch" not in results[1].payload.details
        patch = results[2].payload.details["stage_plan_patch"]
        assert patch["required_public_tests"] == [PUBLIC]
        assert patch["optional_diagnostic_tests"] == [DIAGNOSTIC]
        checks = [e for e in results if e.payload.details.get("exit_code") == 0]
        assert len(checks) == 2
        diagnostic_end = history.index(checks[0]) + 1
        assert handoff_evidence(history[:diagnostic_end], h.workspace, rule) is None
        assert history[-1].payload.handoff.validation_seqs[-1] == checks[1].seq
        session_id = h.session_id
    with service.resume(session_id) as h:
        assert stage_state(h.writer.history)["plan"]["required_public_tests"] == [PUBLIC]


def test_failed_strategies_survive_replay_then_allow_fresh_approval(tmp_path):
    project, service = setup(tmp_path)
    (project / CUSTOM).write_text("def test_ok(): assert True\n", encoding="utf8")
    script = Script([
        [plan([PUBLIC]), edit(3)],
        [call("run_tests", targets=[CUSTOM], summary_only=True)],
        [call("run_tests", summary_only=True, targets=[CUSTOM])],
        [call("run_command", argv=[sys.executable, "-V"])],
        [call("run_command", argv=[sys.executable, "--version"])],
        [call("stage_plan", risks=["Use the public test selector from the rejection"])],
        [call("run_tests", targets=[PUBLIC])],
    ])
    with service.create(project) as h:
        outcome = stage(h, script, contract(project), [PUBLIC]).run_turn("Fix and verify the public answer")
        assert outcome.reason == "stage_handoff_ready"
        history = h.writer.history
        denied = [e for e in history if e.type == "tool_result" and e.payload.details.get("rejection_code")]
        assert len(denied) == 4
        for event in denied:
            d = event.payload.details
            assert d["allowed_targets"] == [PUBLIC] and d["execution_outcome"] == "not_started"
            assert "stage_test_targets" not in d and "exit_code" not in d
            assert any(m.role == "tool" and PUBLIC in m.content and d["rejection_code"] in m.content
                       for req in script.sent for m in req.messages)
        assert denied[0].payload.details["rejection_fingerprint"] == denied[1].payload.details["rejection_fingerprint"]
        assert denied[1].payload.details["rejection_stall"]["same_request_seqs"] == [denied[0].seq]
        command = denied[-1].payload.details
        assert command["rejection_code"] == "command_denied"
        assert command["rejection_stall"]["same_request_seqs"] == []
        assert command["rejection_stall"]["prior_denied_command_seqs"] == [denied[-2].seq]
        approvals = [e.payload for e in history if e.type == "tool_approval_decided"]
        assert [a.approved for a in approvals if a.action == "run_command"] == [False, False]
        assert [a.approved for a in approvals if a.action == "run_tests"] == [True]
        actual = [e for e in history if e.type == "tool_result" and "stage_test_targets" in e.payload.details]
        assert len(actual) == 1 and actual[0].payload.details["exit_code"] == 0
        assert history[-1].payload.handoff.validation_seqs == (actual[0].seq,)
        assert stage_state(history)["test_requests"] == 3
        session_id = h.session_id
    with service.resume(session_id) as h:
        replayed = [e for e in h.writer.history if e.type == "tool_result" and e.payload.details.get("rejection_code")]
        assert replayed == denied


def test_frozen_mandatory_targets_survive_omission_from_plan(tmp_path):
    project, service = setup(tmp_path)
    (project / DIAGNOSTIC).write_text("def test_ok(): assert True\n", encoding="utf8")
    script = Script([[plan([DIAGNOSTIC]), edit(3)], [call("run_tests", targets=[DIAGNOSTIC])]])
    with service.create(project) as h:
        outcome = stage(h, script, contract(project), [PUBLIC, DIAGNOSTIC]).run_turn("Fix and verify")
        assert outcome.status == "limited" and h.writer.history[-1].payload.handoff is None
        state = stage_state(h.writer.history)
        assert state["plan"]["required_public_tests"] == [PUBLIC, DIAGNOSTIC]
        patch = next(e.payload.details["stage_plan_patch"] for e in h.writer.history if e.type == "tool_result"
                     and "stage_plan_patch" in e.payload.details)
        assert patch["required_public_tests"] == [PUBLIC, DIAGNOSTIC]


def test_plan_accepts_valid_diagnostic_beyond_preview_without_requiring_its_execution(tmp_path):
    project, service = setup(tmp_path)
    files = [f"tests/test_z{i:02}.py" for i in range(17)]
    for path in files:
        (project / path).write_text("def test_ok(): assert True\n", encoding="utf8")
    script = Script([[call("inspect_project", mode="tests")], [plan([PUBLIC], [files[-1]]), edit(3)],
                     [call("run_tests", targets=[PUBLIC])]])
    with service.create(project) as h:
        outcome = stage(h, script, contract(project), [PUBLIC, *files]).run_turn("Fix and verify")
        assert outcome.reason == "stage_handoff_ready"
        results = [e.payload for e in h.writer.history if e.type == "tool_result"]
        preview = results[0].details["allowed_targets"]
        assert len(preview) == 16 and files[-1] not in preview
        assert results[1].details["stage_plan_patch"]["optional_diagnostic_tests"] == [files[-1]]
        assert stage_state(h.writer.history)["test_requests"] == 1


def test_failed_node_hint_is_diagnostic_only_and_binds_the_tested_revision(tmp_path):
    project, service = setup(tmp_path)
    rule = contract(project)
    script = Script([
        [plan([PUBLIC]), edit(1)],
        [call("run_tests", targets=["tests"])],
        [call("run_tests", targets=[PUBLIC])],
        [edit(3)],
        [call("run_tests", node_ids=[CUSTOM + "::test_debug"])],
        [call("run_tests", targets=[PUBLIC], timeout=31)],
        [call("run_tests", targets=[PUBLIC])],
    ])
    with service.create(project) as h:
        outcome = stage(h, script, rule, [PUBLIC]).run_turn("Fix and verify the public answer")
        history = h.writer.history
        results = [e for e in history if e.type == "tool_result"]
        before, red, after, unrelated, green = [
            e for e in results if "rejection_code" in e.payload.details or "stage_test_targets" in e.payload.details
        ]
        for event in (before, unrelated):
            assert "previous_public_failure" not in event.payload.details
            assert "previous_public_failure" not in event.payload.output
        assert unrelated.payload.details["rejection_code"] == "invalid_test_timeout"
        assert red.payload.details["exit_code"] == 1
        assert red.payload.details["approval_revision"] != green.payload.details["approval_revision"]
        expected = {"node_id": PUBLIC + "::test_public", "result_seq": red.seq,
                    "tested_revision": red.payload.details["approval_revision"]}
        assert after.payload.details["previous_public_failure"] == expected
        model_message = next(m.content for req in script.sent for m in req.messages
                             if m.role == "tool" and "previous_public_failure" in m.content)
        assert json.loads(model_message.split("\nRecovery: ", 1)[1])["previous_public_failure"] == expected
        assert after.payload.details["execution_outcome"] == "not_started"
        assert "stage_test_targets" not in after.payload.details and "exit_code" not in after.payload.details
        approvals = [e for e in history if e.type == "tool_approval_decided" and e.payload.action == "run_tests"]
        assert [e.payload.approved for e in approvals] == [True, True]
        assert handoff_evidence(history[:history.index(after) + 1], h.workspace, rule) is None
        assert outcome.reason == "stage_handoff_ready" and green.payload.details["exit_code"] == 0
        assert history[-1].payload.handoff.validation_seqs == (green.seq,)


def test_failed_node_must_still_be_in_the_active_runner_policy(tmp_path):
    project, service = setup(tmp_path)
    (project / DIAGNOSTIC).write_text("def test_diagnostic(): assert False\n", encoding="utf8")
    script = Script([[plan([PUBLIC]), edit(1)], [call("run_tests", targets=[DIAGNOSTIC, PUBLIC])]])
    with service.create(project) as h:
        stage(h, script, contract(project), [DIAGNOSTIC, PUBLIC]).run_turn("Fix and verify")
        red = next(e for e in h.writer.history if e.type == "tool_result" and e.payload.details.get("exit_code") == 1)
        failures = red.payload.details["test_diagnostic"]["failures"]
        assert [entry["file"] for entry in failures] == [DIAGNOSTIC, PUBLIC]

        def unexpected_approval(*args):
            raise AssertionError("Invalid selections must stop before approval")

        for allowed in ([], [PUBLIC]):
            registry = ToolRegistry(RuntimeTools(unexpected_approval))
            register_horizon_tools(registry, PublicRunner(Path(sys.executable), frozenset(allowed)),
                                   lambda: h.writer.history, controlled=True)
            result = execute_stage_tool(registry, h.workspace, h.writer, call("run_tests", targets=[CUSTOM]),
                                        receipt=unexpected_approval)
            assert result.details["execution_outcome"] == "not_started"
            if allowed:
                assert result.details["previous_public_failure"]["node_id"] == PUBLIC + "::test_public"
            else:
                assert "previous_public_failure" not in result.details
            assert DIAGNOSTIC not in result.output

            for invalid in ({"node_ids": PUBLIC}, {"targets": [PUBLIC] * 9}, {"node_ids": ["x" * 421]}):
                malformed = registry.execute(call("run_tests", **invalid), h.workspace, receipt=unexpected_approval)
                assert malformed.details["rejection_code"] == "invalid_arguments"
                recovery = json.loads(malformed.output.split("\nRecovery: ", 1)[1])
                assert recovery.get("previous_public_failure") == result.details.get("previous_public_failure")

            if allowed:
                original = (project / PUBLIC).read_bytes()
                (project / PUBLIC).write_bytes(original + b"\n# Public test file has a different revision.\n")
                changed = registry.execute(call("run_tests", targets=[CUSTOM]), h.workspace, receipt=unexpected_approval)
                assert "previous_public_failure" not in changed.details
