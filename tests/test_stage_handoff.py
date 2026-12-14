"""Native tool transactions at the V2.5 handoff boundary."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

import pytest
from minicodeagent.agent import AgentLoop
from minicodeagent.config import LoopLimits
from minicodeagent.context.builder import ContextBuilder
from minicodeagent.context.events import StageContract
from minicodeagent.execution.stage import checked_grade, handoff_evidence, record_grade
from minicodeagent.tools.builtin import register_builtin_tools
from minicodeagent.tools.horizon import register_horizon_tools
from minicodeagent.tools.registry import ToolRegistry
from minicodeagent.tools.runtime import RuntimeTools
from minicodeagent.tools.testing import TestRunner as VisibleRunner
from test_stage_controller import call, edit, plan, Script, setup


def agent(h, script, contract, grader=None):
    reg = ToolRegistry(RuntimeTools(lambda _: True))
    register_builtin_tools(reg, confirm_command=lambda *_: False)
    register_horizon_tools(reg, VisibleRunner(Path(sys.executable)), lambda: h.writer.history, controlled=True)
    return AgentLoop(script, reg, h.workspace, h.writer, ContextBuilder(), LoopLimits(max_tool_batches=15,max_provider_calls=19),
                     task_mode="edit", stage_controller=True, stage_contract=contract, stage_grader=grader)


def contract(project):
    test = "tests/test_app.py"
    return StageContract(required_tests=(test,),protected_files={test:sha256((project/test).read_bytes()).hexdigest()})


def check():
    return call("run_tests", targets=["tests/test_app.py"])


@pytest.mark.parametrize(("artifacts", "eligible"), [
    (None, True),
    (["app.py"], True),
    (["app.py", "helper.py"], False),
])
def test_investigation_scope_and_explicit_deliverables(tmp_path, artifacts, eligible):
    project, service = setup(tmp_path)
    helper = project / "helper.py"
    helper.write_text("scale = 1\n", encoding="utf8")
    args = dict(affected_files=["app.py", "helper.py"], implementation_steps=["Fix answer"],
                test_targets=["tests/test_app.py"])
    if artifacts is not None:
        args["expected_artifacts"] = artifacts
    script = Script([[call("stage_plan", **args), call("read_file", path="helper.py")],
                     [edit(3)], [check()]])
    with service.create(project) as h:
        outcome = agent(h, script, contract(project)).run_turn("Fix answer using the public module contract")
        history = h.writer.history
        patch = next(e.payload.details["stage_plan_patch"] for e in history if e.type == "tool_result"
                     and "stage_plan_patch" in e.payload.details)
        assert patch["expected_artifacts"] == (artifacts or [])
        assert any(e.type == "tool_result" and e.payload.details.get("exit_code") == 0 for e in history)
        proof = history[-1].payload.handoff
        if eligible:
            assert outcome.reason == "stage_handoff_ready" and set(proof.changed_files) == {"app.py"}
        else:
            assert outcome.status == "limited" and proof is None
        assert helper.read_text(encoding="utf8") == "scale = 1\n"


def test_green_preempts_next_dispatch_and_same_batch_mutation(tmp_path):
    project, service = setup(tmp_path)
    script = Script([[plan(),edit(3)],[check(),edit(9)],[edit(8)]])
    rule = contract(project)
    with service.create(project) as h:
        outcome = agent(h,script,rule).run_turn("Deliver app.answer and run its public tests")
        assert outcome.reason == "stage_handoff_ready" and len(script.sent)==2
        assert project.joinpath("app.py").read_text().strip()=="answer = 3"
        history=h.writer.history
        assert history[-2].payload.details["execution_outcome"]=="not_started"
        assert history[-1].payload.handoff == handoff_evidence(history[:-1],h.workspace,rule)
        final=history[-1]
        project.joinpath("app.py").write_text("answer = 5")
        assert handoff_evidence(history[:-1],h.workspace,rule) is None
    with service.resume(final.session_id) as h:
        assert h.writer.history[-1]==final


def test_unrelated_green_and_natural_stop_cannot_bypass_gate(tmp_path):
    project,service=setup(tmp_path)
    (project/"tests/test_other.py").write_text("def test_other(): assert True")
    script=Script([[plan(),edit(2)],[call("run_tests",targets=["tests/test_other.py"])]])
    with service.create(project) as h:
        assert agent(h,script,contract(project)).run_turn("Implement public answer").status == "limited"
        assert h.writer.history[-1].payload.handoff is None


def test_independent_failure_allows_revision_bound_repair(tmp_path):
    project,service = setup(tmp_path)
    # Two implementations satisfy the visible suite, only the second satisfies this private fixture.
    (project/"tests/test_app.py").write_text("import runpy\ndef test_public(): assert runpy.run_path('app.py')['answer'] > 0\n")
    calls=[]
    def grader(proof):
        folder = tmp_path / proof.workspace_revision
        shutil.copytree(project,folder/"candidate")
        passed = (folder/"candidate/app.py").read_text().strip()=="answer = 3"
        path = folder/"grade.json"
        path.write_text(json.dumps(dict(tests=1,failures=int(not passed),exit_code=int(not passed),
                                        status="passed" if passed else "business_failed")))
        calls.append(path)
        return path
    script=Script([[plan(),edit(1)],[check()],[edit(3)],[check()],[edit(9)]])
    with service.create(project) as h:
        assert agent(h,script,contract(project),grader).run_turn("Implement answer").reason == "stage_handoff_ready"
        assert len(calls)==2 and len(script.sent)==4
        assert any("Independent acceptance failed" in r.messages[0].content for r in script.sent)
        assert record_grade(h.writer,calls[-1],h.workspace).payload.status=="passed"
        with pytest.raises(ValueError):
            checked_grade(calls[0],h.workspace)


def test_repair_requires_new_validation_and_protected_bytes(tmp_path):
    project,service=setup(tmp_path)
    rule=contract(project)
    script=Script([[plan(),edit(1)], [check()], [edit(3)], [check()]])
    with service.create(project) as h:
        assert agent(h,script,rule).run_turn("Repair and recheck public answer").reason=="stage_handoff_ready"
        history=h.writer.history
        red=next(e for e in history if e.type=="tool_result" and e.payload.details.get("exit_code")==1)
        proof=history[-1].payload.handoff
        assert min(proof.validation_seqs)>red.seq
        assert handoff_evidence(history[:red.seq],h.workspace,rule) is None
        (project/"tests/test_app.py").write_text("def test_public(): assert True")
        assert handoff_evidence(history[:-1],h.workspace,rule) is None


def test_missing_visible_node_never_completes_file(tmp_path):
    project,service=setup(tmp_path)
    target="tests/test_app.py"
    with (project/target).open("a") as stream:
        stream.write("\ndef test_second(): assert True\n")
    nodes=(target+"::test_public",target+"::test_second")
    rule=contract(project).model_copy(update={"complete_test_files":{target:nodes}})
    script=Script([[plan(),edit(3)],[call("run_tests",node_ids=[nodes[0]])]])
    with service.create(project) as h:
        assert agent(h,script,rule).run_turn("Deliver and verify").status=="limited"


def test_concise_verification_binds_actual_argv_and_revision(tmp_path):
    project,service=setup(tmp_path)
    f=project/"tests/test_app.py"
    f.write_text(f.read_text()+"    print('domain-record' * 3000)\n")
    script=Script([[plan(),edit(3)],[check()],[call("run_tests",targets=["tests/test_app.py"],summary_only=True)]])
    with service.create(project) as h:
        assert agent(h,script,contract(project)).run_turn("Implement and verify").reason=="stage_handoff_ready"
        results=[e.payload.details for e in h.writer.history if e.type=="tool_result" and "stage_test_targets" in e.payload.details]
        assert results[0]["stdout_truncated"] and not results[0]["execution_evidence"]["verified"]
        assert results[1]["execution_evidence"]["verified"] and "--capture=sys" in results[1]["approved_argv"]
        approvals=[e.payload for e in h.writer.history if e.type=="tool_approval_decided" and e.payload.action=="run_tests"]
        assert approvals[0].fingerprint != approvals[1].fingerprint
        assert approvals[0].workspace_revision == approvals[1].workspace_revision
