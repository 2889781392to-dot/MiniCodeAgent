"""Approval and feedback for stage-local, explicitly selected visible tests."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

import pytest

from minicodeagent.protocol import ToolCall
from minicodeagent.tools.horizon import register_horizon_tools
from minicodeagent.tools.registry import ToolRegistry
from minicodeagent.tools.runtime import RuntimeTools
from minicodeagent.tools.testing import TestRunner as Runner
from minicodeagent.workspace import Workspace


def fixture(tmp_path, approve):
    tests = tmp_path / "tests"
    tests.mkdir()
    (tmp_path / "app.py").write_text("ready = False\n", encoding="utf8")
    test = tests / "test_live.py"
    test.write_text("def test_public():\n    assert False, 'public contract failed'\n", encoding="utf8")
    runtime = RuntimeTools(approve, permission_policy_id="fixture-v1")
    reg = ToolRegistry(runtime)
    runner = Runner(Path(sys.executable), frozenset({"tests/test_live.py"}))
    register_horizon_tools(reg, runner, lambda: ())
    return runtime, reg, test


def invoke(registry, root, **args):
    call = ToolCall(call_id=uuid4(), provider_call_id=uuid4().hex, name="run_tests", arguments_raw=json.dumps(args))
    return registry.execute(call, Workspace(root), receipt=lambda *_: None)


@pytest.mark.parametrize("field", ["targets", "node_ids"])
def test_failure_and_preview_for_explicit_node_in_either_field(tmp_path, field):
    observations = []
    _, reg, test = fixture(tmp_path, lambda req: observations.append(req) or True)
    node = "tests/test_live.py::test_public"
    result = invoke(reg, tmp_path, **{field: [node]}, max_output_chars=512)
    assert result.details["exit_code"] == 1 and result.details["duration_seconds"] > 0
    assert result.details["test_diagnostic"]["failures"][0]["node_id"] == node
    assert len(result.output) <= 512 and node in result.output and "Test diagnosis" in result.output
    request, = observations
    assert request.argv[-2] == node and request.max_output_chars == 512
    assert request.test_files == (("tests/test_live.py", sha256(test.read_bytes()).hexdigest()),)
    assert request.test_policy == result.details["permission_policy_sha256"]
    assert request.workspace_revision == result.details["execution_evidence"]["revision"]
    assert request.fingerprint == result.details["approval_sha256"]


@pytest.mark.parametrize("change", ["workspace", "policy", "command_limit"])
def test_fresh_approval_required_after_change(tmp_path, change):
    def approve(request):
        if change == "workspace":
            (tmp_path / "app.py").write_text("ready = True\n", encoding="utf8")
        elif change == "policy":
            runtime.permission_policy_id = "fixture-v2"
        else:
            runtime.command_limit = 1
        return True
    runtime, reg, _ = fixture(tmp_path, approve)
    result = invoke(reg, tmp_path, targets=["tests/test_live.py"])
    assert result.details["error_code"] == result.details["rejection_code"] == "approval_stale"
    assert result.details["execution_outcome"] == "not_started"
    assert result.details["allowed_targets"] == ["tests/test_live.py"]
    assert "fresh" in result.details["next_action_hint"]


def test_fixed_env_drops_undeclared_application_variables(tmp_path, monkeypatch):
    _, reg, test = fixture(tmp_path, lambda _: True)
    test.write_text("import os\ndef test_env():\n    assert 'MCA_FIXTURE_SENTINEL' not in os.environ\n",encoding="utf8")
    monkeypatch.setenv("MCA_FIXTURE_SENTINEL", "example")
    result = invoke(reg,tmp_path,targets=["tests/test_live.py"])
    assert result.details["exit_code"] == 0, result.output


@pytest.mark.parametrize("args", [
    {"targets":["tests/test_live.py"], "env":{"PYTEST_ADDOPTS":"--help"}},
    {"targets":["tests/test_live.py"], "plugins":["example"]},
    {"targets":["tests/test_live.py"], "args":["-c", "project.ini"]},
    {"targets":["tests/test_live.py::test_public;echo"]},
    {"node_ids":["tests/test_live.py::test_public"],"targets":["tests/test_live.py::test_public"]},
])
def test_unsupported_fields_or_selectors_never_reach_approval(tmp_path,args):
    _,reg,_=fixture(tmp_path,lambda _:pytest.fail("invalid selection reached approval"))
    assert invoke(reg,tmp_path,**args).status == "error"



@pytest.mark.parametrize(("args", "code", "schema_error"), [
    ({"targets": ["tests/test_extra.py"]}, "test_target_not_allowed", False),
    ({"node_ids": ["tests/test_live.py::test_public()"]}, "invalid_test_node", True),
    ({"node_ids": ["tests/test_live.py"], "targets": ["tests/test_extra.py::test_extra"]},
     "test_target_not_allowed", False),
    ({"targets": ["tests/test_live.py::test_public"], "node_ids": ["tests/test_live.py"]},
     "selector_field_mismatch", True),
    ({"targets": ["../tests/test_live.py"]}, "test_path_scope", False),
    ({"targets": ["-x"]}, "unsupported_test_option", True),
    ({"targets": ["tests/test_live.py"], "args": ["-k", "smoke"]}, "unsupported_test_option", True),
    ({"targets": ["tests/test_live.py"], "timeout": 31}, "invalid_test_timeout", True),
    ({"targets": [], "node_ids": []}, "empty_selection", True),
])
def test_model_gets_structured_public_recovery_without_test_execution(tmp_path, args, code, schema_error):
    _, registry, _ = fixture(tmp_path, lambda _: pytest.fail("invalid selector reached approval"))
    # A model-created diagnostic is present, but only the trusted profile can authorize it.
    (tmp_path / "tests/test_extra.py").write_text("raise AssertionError('unapproved')\n", encoding="utf8")
    result = invoke(registry, tmp_path, **args)
    assert result.status == "error" and result.details["execution_outcome"] == "not_started"
    assert "execution_evidence" not in result.details and "exit_code" not in result.details
    payload = json.loads(result.output.split("\nRecovery: ", 1)[1])
    for key, value in payload.items():
        assert result.details[key] == value
    assert payload["rejection_code"] == code and payload["schema_error"] == schema_error
    assert payload["allowed_targets"] == ["tests/test_live.py"] and payload["next_action_hint"]


def test_preview_omits_missing_and_private_paths(tmp_path):
    _, _, target = fixture(tmp_path, lambda _: True)
    private = "grader/test_private.py"
    missing = "tests/test_removed.py"
    # Invalid policy paths can never become preview suggestions.
    runner = Runner(Path(sys.executable), frozenset({"tests/test_live.py", missing, private, "../outside"}))
    registry = ToolRegistry(RuntimeTools(lambda _: pytest.fail("missing target reached approval")))
    register_horizon_tools(registry, runner, lambda: ())
    result = invoke(registry, tmp_path, targets=[missing])
    assert result.details["rejection_code"] == "test_file_missing"
    assert result.details["allowed_targets"] == [target.relative_to(tmp_path).as_posix()]
    assert private not in result.output and "../outside" not in result.output


def test_retry_can_run_distinct_public_file_and_node_together(tmp_path):
    approvals = []
    _, registry, target = fixture(tmp_path, lambda req: approvals.append(req) or True)
    target.write_text("def test_public():\n    assert True\n", encoding="utf8")
    invalid = invoke(registry, tmp_path, node_ids=["tests/test_live.py"])
    assert invalid.details["execution_outcome"] == "not_started" and not approvals
    # Different validated selectors can use both arrays, retaining the previous tool contract.
    result = invoke(registry, tmp_path, targets=invalid.details["allowed_targets"],
                    node_ids=["tests/test_live.py::test_public"])
    assert result.status == "ok", result.output
    assert len(approvals) == 1 and result.details["execution_evidence"]["verified"]


def test_denied_preview_carries_legal_targets_and_no_execution(tmp_path):
    attempts = []
    _, registry, _ = fixture(tmp_path, lambda req: attempts.append(req) and False)
    denied = invoke(registry, tmp_path, targets=["tests/test_live.py"])
    assert len(attempts) == 1
    assert denied.details["rejection_code"] == "command_denied"
    assert denied.details["allowed_targets"] == ["tests/test_live.py"]
    assert denied.details["execution_outcome"] == "not_started" and "exit_code" not in denied.details


def test_external_symlink_rejected_even_if_listed_in_profile(tmp_path):
    candidate = tmp_path / "workspace"
    (candidate / "tests").mkdir(parents=True)
    outside = tmp_path / "private"
    outside.mkdir()
    (outside / "test_target.py").write_text("raise AssertionError('unapproved')\n", encoding="utf8")
    try:
        (candidate / "tests/linked").symlink_to(outside, target_is_directory=True)
    except OSError as error:
        pytest.skip(f"Cannot create directory symlink on this host: {error}")
    path = "tests/linked/test_target.py"
    registry = ToolRegistry(RuntimeTools(lambda _: pytest.fail("alias reached approval")))
    register_horizon_tools(registry, Runner(Path(sys.executable), frozenset({path})), lambda: ())
    rejected = invoke(registry, candidate, targets=[path])
    assert rejected.details["rejection_code"] == "test_path_alias"
    assert rejected.details["allowed_targets"] == [] and str(outside) not in rejected.output


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="Host lacks POSIX FIFO support")
def test_named_pipe_is_never_opened_as_a_test_input(tmp_path):
    (tmp_path / "tests").mkdir()
    path = "tests/test_pipe.py"
    os.mkfifo(tmp_path / path)
    registry = ToolRegistry(RuntimeTools(lambda _: pytest.fail("special file reached approval")))
    register_horizon_tools(registry, Runner(Path(sys.executable), frozenset({path})), lambda: ())
    result = invoke(registry, tmp_path, targets=[path])
    assert result.details["rejection_code"] == "test_input_unavailable"
    assert result.details["allowed_targets"] == []
