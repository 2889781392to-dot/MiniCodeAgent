"""Tests for optional long-horizon tools, approvals and event-backed progress."""

from datetime import datetime, timezone
from pathlib import Path
import json
import sys

import pytest
from uuid import uuid4

from minicodeagent.context.compression import l2
from minicodeagent.context.events import SessionEvent, ToolResultPayload, UserMessagePayload
from minicodeagent.protocol import ToolCall
from minicodeagent.tools.builtin import register_builtin_tools
from minicodeagent.tools.horizon import register_horizon_tools, stage_progress
from minicodeagent.tools.runtime import RuntimeTools
from minicodeagent.tools.registry import ToolRegistry
from minicodeagent.tools.testing import TestRunner as PytestRunner
from minicodeagent.workspace import Workspace


def make_call(name, **kw):
    return ToolCall(call_id=uuid4(), provider_call_id=uuid4().hex, name=name, arguments_raw=json.dumps(kw))


def setup(tmp, approve, history=lambda: ()):
    tests = tmp / "tests"
    tests.mkdir()
    target = tests / "test_phase.py"
    target.write_text("def test_contract():\n    assert 2 + 2 == 4\n", encoding="utf8")
    registry = ToolRegistry(RuntimeTools(approve))
    register_builtin_tools(registry, confirm_command=lambda *_: False)
    register_horizon_tools(registry, PytestRunner(Path(sys.executable), frozenset({"tests/test_phase.py"})), history)
    return registry, Workspace(tmp), target


def test_structured_test_uses_recorded_fixed_argv_and_real_pytest(tmp_path):
    records = []
    reg, workspace, target = setup(tmp_path, lambda _: True)
    call = make_call("run_tests", node_ids=["tests/test_phase.py::test_contract"], timeout=10)
    result = reg.execute(call, workspace, receipt=lambda *items: records.append(items))
    request, approved = records[0]
    assert approved and request.action == "run_tests" and request.target == workspace.root and request.before
    assert request.argv[-2] == "tests/test_phase.py::test_contract" and request.timeout_seconds == 10
    assert result.status == "ok", result.output
    assert result.details["exit_code"] == 0 and result.details["execution_evidence"]["verified"]
    assert result.details["test_input_sha256"]["tests/test_phase.py"]
    assert result.details["test_diagnostic"]["nodes"] == 1


def test_structured_test_denies_other_argv_directory_and_file_replacement(tmp_path):
    started = []
    def approve(request):
        started.append(request)
        (tmp_path / "tests/test_phase.py").write_text("raise RuntimeError('not allowed')", encoding="utf8")
        return True
    reg, workspace, _ = setup(tmp_path, approve)
    for args, code in (
        ({"targets": ["tests"]}, "test_target_not_allowed"),
        ({"targets": ["-p evil"]}, "test_target_not_allowed"),
        ({"targets": ["tests/test_phase.py::test_contract()"]}, "invalid_test_node"),
        ({"targets": ["tests/../test_phase.py"]}, "test_target_not_allowed"),
        ({"targets": ["tests/test_hidden.py"]}, "test_target_not_allowed"),
        ({"targets": ["tests/test_phase.py"], "timeout": 41}, "invalid_arguments"),
    ):
        result = reg.execute(make_call("run_tests", **args), workspace, receipt=lambda *_: None)
        assert result.details["error_code"] == code
    assert not started
    result = reg.execute(make_call("run_tests", targets=["tests/test_phase.py"]), workspace, receipt=lambda *_: None)
    assert len(started) == 1
    assert result.details["error_code"] == "approval_stale"
    assert result.details["execution_outcome"] == "not_started"


def test_failure_diagnostic_reports_actual_assertion(tmp_path):
    reg, workspace, target = setup(tmp_path, lambda _: True)
    target.write_text("def test_contract():\n    assert False, 'contract message'\n", encoding="utf8")
    result = reg.execute(make_call("run_tests", targets=["tests/test_phase.py"]), workspace, receipt=lambda *_: None)
    assert result.details["exit_code"] == 1 and "contract message" in result.output
    diagnostic = result.details["test_diagnostic"]
    assert len(diagnostic["failures"]) == 1
    assert "test_contract" in diagnostic["failures"][0]["node"]
    assert not result.details["execution_evidence"]["verified"]


def test_stage_plan_and_progress_derive_from_real_tool_results(tmp_path):
    sid = uuid4()
    turn = uuid4()
    events = []
    def add(kind, payload):
        events.append(SessionEvent(session_id=sid, seq=len(events)+1, event_id=uuid4(), ts=datetime.now(timezone.utc),
                                   type=kind, payload=payload))
    def record(result):
        add("tool_result", ToolResultPayload(turn_id=turn, **result.model_dump()))
    reg, workspace, _ = setup(tmp_path, lambda _: True, lambda: tuple(events))
    add("user_message", UserMessagePayload(turn_id=turn, content="Change the current phase"))
    plan = make_call("stage_plan", goal="Implement phase", steps=["Update contract"], files=["feature.py"],
                     tests=["tests/test_phase.py"], expected="Tests pass")
    first = reg.execute(plan, workspace)
    record(first)
    assert stage_progress(tuple(events))["state"] == "planned"
    assert reg.execute(plan, workspace).details["error_code"] == "stage_plan_exists"
    record(reg.execute(make_call("write_file", path="feature.py", content="answer = 4"), workspace,
                       receipt=lambda *_: None))
    assert stage_progress(tuple(events))["state"] == "implemented"
    record(reg.execute(make_call("run_tests", targets=["tests/test_phase.py"]), workspace, receipt=lambda *_: None))
    assert stage_progress(tuple(events))["state"] == "verified"
    status = reg.execute(make_call("stage_status"), workspace)
    assert json.loads(status.output)["plan"]["seq"] == 2
    add("user_message", UserMessagePayload(turn_id=uuid4(), content="Next phase"))
    assert stage_progress(tuple(events))["state"] == "pending"


def test_project_map_and_range_provenance(tmp_path):
    reg, workspace, target = setup(tmp_path, lambda _: True)
    result = reg.execute(make_call("inspect_project", mode="tests"), workspace)
    assert "tests/test_phase.py" in result.output and "test_contract:1" in result.output
    read = make_call("read_file", path="tests/test_phase.py", start_line=2, line_count=1)
    first = reg.execute(read, workspace).details["source_observation"]
    assert first["start"] == first["end"] == 2
    assert first == reg.execute(read, workspace).details["source_observation"]
    target.write_text("def test_contract():\n    assert True\n", encoding="utf8")
    second = reg.execute(read, workspace).details["source_observation"]
    assert first["revision"] != second["revision"] and first["shown_sha256"] != second["shown_sha256"]


def test_test_runner_refuses_an_in_scope_alias(tmp_path):
    _, workspace, target = setup(tmp_path, lambda _: True)
    alias = target.with_name("test_alias.py")
    try:
        alias.symlink_to(target)
    except OSError as error:
        pytest.skip(f"Cannot create test symlink: {error}")
    reg = ToolRegistry(RuntimeTools(lambda _: pytest.fail("alias reached approval")))
    register_horizon_tools(reg, PytestRunner(Path(sys.executable)), lambda: ())
    result = reg.execute(make_call("run_tests", targets=["tests/test_alias.py"]), workspace, receipt=lambda *_: None)
    assert result.details["error_code"] == "test_input_unavailable"


def test_fixed_test_environment_does_not_load_candidate_configuration(tmp_path, monkeypatch):
    reg, workspace, _ = setup(tmp_path, lambda _: True)
    (tmp_path / "tests/conftest.py").write_text("raise RuntimeError('do not load')\n", encoding="utf8")
    (tmp_path / "pytest.ini").write_text("[pytest]\naddopts = -p nonexistent_config_plugin\n", encoding="utf8")
    monkeypatch.setenv("PYTEST_ADDOPTS", "-p nonexistent_env_plugin")
    result = reg.execute(make_call("run_tests", targets=["tests/test_phase.py"], max_output_chars=512),
                         workspace, receipt=lambda *_: None)
    assert result.status == "ok", result.output
    assert result.details["test_diagnostic"]["nodes"] == 1 and len(result.output) <= 512


def test_structured_pytest_log_uses_native_l2_excerpts(tmp_path):
    reg, workspace, target = setup(tmp_path, lambda _: True)
    target.write_text(
        "def test_contract():\n"
        "    for i in range(60):\n"
        "        print('fixture item progress marker for the stdout stream', i)\n"
        "    assert 2 == 3, 'expected contract result'\n",
        encoding="utf8",
    )
    call = make_call("run_tests", targets=["tests/test_phase.py"])
    result = reg.execute(call, workspace, receipt=lambda *_: None)
    assert result.details["exit_code"] == 1 and not result.details["stdout_truncated"]
    preview = l2.extract_tool_result(29, call, result)
    assert preview and len(preview) < len(result.output)
    assert "FAILED tests/test_phase.py::test_contract" in preview
    assert l2.is_tool_result_excerpt(29, call, result, preview)
