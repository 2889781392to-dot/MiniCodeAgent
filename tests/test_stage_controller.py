"""Stage control through the normal AgentLoop, a leased Session and local Pytest."""
import json
from pathlib import Path
import shutil
import sys
from uuid import uuid4

import pytest

from minicodeagent.agent import AgentLoop
from minicodeagent.config import LoopLimits
from minicodeagent.context.builder import ContextBuilder
from minicodeagent.context.store import JsonlEventStore
from minicodeagent.execution.stage import PLAN_FIELDS, record_grade, signature, stage_state
from minicodeagent.protocol import ModelReply, ToolCall
from minicodeagent.session.service import SessionService
from minicodeagent.tools.builtin import register_builtin_tools
from minicodeagent.tools.horizon import register_horizon_tools
from minicodeagent.tools.registry import ToolRegistry
from minicodeagent.tools.runtime import RuntimeTools
from minicodeagent.tools.testing import TestRunner as PytestRunner


def call(name, **args):
    return ToolCall(name=name,arguments_raw=json.dumps(args),provider_call_id=str(uuid4()))


class Script:
    def __init__(self, actions):
        self.actions = iter(actions)
        self.sent = []

    def complete(self, request):
        self.sent.append(request)
        action = next(self.actions, None)
        if action is None:
            return ModelReply(content="Ready for acceptance.",finish_reason="stop")
        return ModelReply(tool_calls=tuple(action),finish_reason="tool_calls")


def setup(tmp):
    project = tmp / "project"
    project.mkdir()
    (project/"app.py").write_text("answer = 0\n",encoding="utf8")
    (project/"tests").mkdir()
    (project/"tests/test_app.py").write_text("import runpy\ndef test_public():\n    assert runpy.run_path(\"app.py\")[\"answer\"] == 3\n",encoding="utf8")
    return project, SessionService(JsonlEventStore(tmp/"store"))


def run(h, script):
    reg = ToolRegistry(RuntimeTools(lambda request: True))
    register_builtin_tools(reg,confirm_command=lambda *_:False)
    register_horizon_tools(reg, PytestRunner(Path(sys.executable)), lambda: h.writer.history, controlled=True)
    agent = AgentLoop(script,reg,h.workspace,h.writer,ContextBuilder(),LoopLimits(max_tool_batches=15,max_provider_calls=19),
                      task_mode="edit",stage_controller=True)
    return agent.run_turn("Expose an integer answer from app.py. Verify its public contract.")


def plan():
    return call("stage_plan",affected_files=["app.py"],implementation_steps=["Implement the return contract"],
                test_targets=["tests/test_app.py"])


def edit(n):
    return call("write_file",path="app.py",content=f"answer = {n}\n")


def test_native_stage_repair_grade_and_replay(tmp_path):
    project, service = setup(tmp_path)
    check = lambda: call("run_tests",targets=["tests/test_app.py"])
    script = Script([[plan(),edit(1)], [check()], [call("stage_plan",risks=["Observed failed contract"]),edit(3)],
                     [check()]])
    with service.create(project) as h:
        assert run(h,script).status=="completed"
        state = stage_state(h.writer.history)
        assert state["state"]=="verifying" and set(state["plan"])==set(PLAN_FIELDS)
        opening = next(e for e in h.writer.history if e.type == "user_message")
        first_request = next(e for e in h.writer.history if e.type == "model_request_started")
        assert opening.seq < first_request.seq < state["plan_seq"]
        assert opening.payload.stage_plan_seed.goal == opening.payload.content
        assert set(opening.payload.stage_plan_seed.model_dump()) == set(PLAN_FIELDS)
        assert state["repair_attempts"]==1 and state["effective_edits"]==2
        plans=[x for x in h.writer.history if x.type=="tool_result" and "stage_plan_patch" in x.payload.details]
        assert set(plans[1].payload.details["stage_plan_patch"])=={"risks"}
        assert any("fix the cause" in req.messages[0].content for req in script.sent)
        assert any("finish this turn" in req.messages[0].content for req in script.sent)
        sid=h.session_id
    # Simulate a trusted caller that already holds independent verifier output.
    folder=tmp_path/"private-grade"
    shutil.copytree(project,folder/"candidate")
    receipt=folder/"grade.json"
    receipt.write_text(json.dumps(dict(status="passed",tests=1,failures=0,exit_code=0)))
    with service.resume(sid) as h:
        record_grade(h.writer,receipt,h.workspace)
        assert stage_state(h.state.history)["state"]=="completed"
        before=h.state.last_seq
        assert record_grade(h.writer,receipt,h.workspace).seq==before
    with service.resume(sid) as h:
        assert stage_state(h.state.history)["repair_attempts"]==1
        assert h.state.last_seq==before
        (project/"app.py").write_text("answer = 88\n")
        with pytest.raises(ValueError,match="differs"):
            record_grade(h.writer,receipt,h.workspace)


def test_stagnation_and_distinct_discovery(tmp_path):
    project, service = setup(tmp_path)
    for i in range(4):
        (project/f"x{i}.py").write_text(f"value = {i}\n")
    read = lambda i: [call("read_file",path=f"x{i}.py")]
    script=Script([read(i) for i in (0,1,2,3,3,3)]+[[plan(),edit(3)], [call("run_tests",targets=["tests/test_app.py"])]])
    with service.create(project) as h:
        assert run(h,script).status=="completed"
        state=stage_state(h.writer.history)
        notes=[r for r,_ in state["feedback"]]
        assert notes.count("exploration_without_edit")==1 and notes.count("stalled_batches")==1
        assert [f["path"] for f in state["source_facts"]]==["x0.py","x1.py","x2.py","x3.py","x3.py","x3.py"]
        assert all(f["content_sha256"] and f["workspace_revision"] and f["observed_at"] for f in state["source_facts"])
        assert any("Same file revision" in m.content for req in script.sent for m in req.messages if m.role=="tool")


def test_two_failed_repairs_preserve_failure_and_budget(tmp_path):
    project, service = setup(tmp_path)
    check=lambda: [call("run_tests",targets=["tests/test_app.py"])]
    script=Script([[plan(),edit(1)],check(),[edit(2)],check(),[edit(4)],check(),[edit(3)]])
    with service.create(project) as h:
        assert run(h,script).status=="limited"
        state=stage_state(h.writer.history)
        assert state["repair_attempts"]==2 and state["state"]=="blocked"
        assert (project/"app.py").read_text()=="answer = 4\n"
        assert any(e.type=="tool_result" and e.payload.details.get("error_code")=="stage_repair_limit" for e in h.writer.history)


def test_cosmetic_unplanned_and_reverted_changes_do_not_pass(tmp_path):
    project, service = setup(tmp_path)
    script=Script([[edit(1)],[plan(),edit(2)],[edit(0),call("write_file",path="extra.py",content="x=2")],
                   [call("write_file",path="app.py",content="# explanation\nanswer=0\n")]])
    with service.create(project) as h:
        assert run(h,script).status=="limited"
        state=stage_state(h.writer.history)
        assert not state["effective_files"]
        assert any(e.type=="tool_result" and e.payload.details.get("error_code")=="stage_plan_required" for e in h.writer.history)
    assert signature(Path("config.toml"),b"x = 1\n# note")==signature(Path("config.toml"),b"x = 1\n")
    assert state["effective_edits"] == 1


def test_invalid_revision_cannot_handoff_after_unrelated_green(tmp_path):
    project, service = setup(tmp_path)
    (project / "tests/test_other.py").write_text("def test_ok():\n    assert True\n")
    invalid = call("write_file", path="app.py", content="def broken syntax\n")
    script = Script([[plan(), invalid], [call("run_tests", targets=["tests/test_other.py"])]])
    with service.create(project) as h:
        assert run(h, script).status == "limited"
        state = stage_state(h.writer.history)
        assert state["effective_files"] == {} and state["effective_edits"] == 0
        assert not state["verified"]
        assert any(e.type == "tool_result" and e.payload.details.get("exit_code") == 0 for e in h.writer.history)


@pytest.mark.parametrize("new_file", [False, True])
def test_revisiting_valid_changed_revision_can_handoff_without_new_progress(tmp_path, new_file):
    project, service = setup(tmp_path)
    if new_file:
        (project / "app.py").unlink()
    invalid = call("write_file", path="app.py", content="def broken syntax\n")
    script = Script([[plan(), edit(3)], [invalid], [edit(3)], [call("run_tests", targets=["tests/test_app.py"])]])
    with service.create(project) as h:
        assert run(h, script).status == "completed"
        state = stage_state(h.writer.history)
        assert set(state["effective_files"]) == {"app.py"}
        assert state["effective_edits"] == 1 and state["verified"]
