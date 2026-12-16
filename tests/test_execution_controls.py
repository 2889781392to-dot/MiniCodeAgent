"""Exercise the real CLI, request history and local actions with a finite model script."""

import json
import os
import sys
import time

import pytest

from minicodeagent import cli
from minicodeagent.context.events import CompletionGateFeedbackPayload
from minicodeagent.context.store import JsonlEventStore
from minicodeagent.context.writer import EventWriteError, SessionEventWriter
from minicodeagent.protocol import ModelReply, ToolCall


def tools(name, **args):
    return ModelReply(finish_reason="tool_calls", tool_calls=(
        ToolCall(name=name, provider_call_id="call-" + name, arguments_raw=json.dumps(args)),
    ))


def stop():
    return ModelReply(finish_reason="stop", content="Finished.")


def session(tmp_path, monkeypatch, script):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    data = tmp_path / "data"
    with cli.SessionService(JsonlEventStore(data)).create(workspace) as handle:
        session_id = handle.session_id
    captured = []
    planned = iter(script)

    class Client:
        def __init__(self, _settings):
            pass

        def complete(self, request):
            captured.append(request)
            return next(planned)

        def close(self):
            pass

    monkeypatch.setenv("MINICODEAGENT_API_KEY", "offline-test")
    monkeypatch.setenv("MINICODEAGENT_MODEL", "offline-test")
    monkeypatch.setattr(cli, "LLMClient", Client)
    monkeypatch.setattr(cli, "_run_environment_prompt", lambda *_: lambda: "")
    auditor = lambda: list(JsonlEventStore(data).iter_events(session_id))
    return workspace, ["resume", str(session_id), "--data-root", str(data)], captured, auditor


def test_gate_replans_with_real_file_and_pytest_receipt(tmp_path, monkeypatch):
    pytest_call = tools("run_command", argv=[sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"])
    workspace, resume, calls, history = session(tmp_path, monkeypatch, [
        stop(), tools("write_file", path="answer.py", content="value = 42\n"), pytest_call, stop(),
    ])
    (workspace / "test_answer.py").write_text("from answer import value\n\ndef test_result():\n    assert value == 42\n")
    approvals = []

    def approve(request):
        approvals.append(request)
        return True

    assert cli.main([*resume, "--message", "Implement the answer module."], approve_action=approve) == 0
    assert len(calls) == 4 and "No effective workspace change" in calls[1].messages[0].content
    assert "value = 42" in approvals[0].diff
    assert approvals[1].argv[-1].startswith("--junitxml=")
    events = [event.payload for event in history()]
    assert sum(isinstance(item, CompletionGateFeedbackPayload) for item in events) == 1
    assert history()[-1].payload.reason == "model_stop"
    assert any(
        getattr(item, "details", {}).get("execution_evidence", {}).get("tests_passed") == 1
        for item in events
    )
    assert [e.payload.trigger for e in history() if e.type == "model_request_started"] == [
        "initial", "gate_followup", "after_tools", "after_tools",
    ]


def test_overlapping_reads_prompt_an_approved_recheck(tmp_path, monkeypatch):
    check = tools("run_command", argv=[sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"])
    reads = [tools("read_file", path="answer.py", start_line=a, line_count=b)
             for a, b in [(1, 3), (4, 3), (3, 3), (1, 5)]]
    workspace, resume, requests, history = session(tmp_path, monkeypatch, [
        tools("write_file", path="test_answer.py", content="from answer import value\ndef test_value(): assert value == 42\n"),
        *reads, check, stop(),
    ])
    (workspace / "answer.py").write_text("value = 42\n" + "# line\n" * 5)
    approvals = []
    assert cli.main([*resume, "--message", "Add and run a regression test."],
                    approve_action=lambda r: approvals.append(r) or True) == 0
    reminders = [e for e in history() if e.type == "tool_result" and e.payload.details.get("test_reminder")]
    assert len(reminders) == 1 and "5: # line" in reminders[0].payload.output
    assert "Request the relevant test" in requests[5].messages[-1].content
    assert not any("Request the relevant test" in m.content for m in requests[4].messages)
    assert len(approvals) == 2 and approvals[1].argv
    assert any(e.type == "tool_result" and e.payload.details.get("execution_evidence", {}).get("verified")
               for e in history())


def test_read_reminder_requires_covered_lines_in_the_same_revision_and_turn(tmp_path, monkeypatch):
    from uuid import uuid4
    from minicodeagent.execution.trajectory import suggest_test

    read = lambda start: tools("read_file", path="answer.py", start_line=start, line_count=2)
    workspace, resume, _, history = session(tmp_path, monkeypatch, [
        tools("write_file", path="sample_test.go", content="package sample\n"),
        read(1), read(4), read(2), read(1), read(4), read(1), stop(),
    ])
    (workspace / "answer.py").write_text("# line\n" * 5)
    cli.main([*resume, "--message", "Update this module."], approve_action=lambda _: True)
    events = history()
    write, *reads = [e for e in events if e.type == "tool_result"]
    turn = write.payload.turn_id
    assert [bool(e.payload.details.get("test_reminder")) for e in reads] == [
        False, False, False, False, True, False,
    ]
    prefix = tuple(events[:reads[3].seq - 1])
    page = reads[3].payload
    assert not suggest_test(prefix, turn, page, 0)
    assert not suggest_test(prefix, turn, page, 3)
    assert suggest_test(prefix, turn, page, 1)
    assert not suggest_test(prefix, uuid4(), page, 1)
    assert not suggest_test(tuple(e for e in prefix if e.seq != write.seq), turn, page, 1)
    assert not suggest_test(prefix, turn, reads[0].payload.model_copy(update={"status": "error"}), 1)
    other = {**page.details["source_observation"], "revision": "b" * 64}
    for extra in ({"output_truncated": True}, {"source_observation": other}):
        changed = page.model_copy(update={"details": {**page.details, **extra}})
        assert not suggest_test(prefix, turn, changed, 1)


def test_show_separates_local_test_edits_from_verification(tmp_path, monkeypatch, capsys):
    workspace, resume, _, history = session(tmp_path, monkeypatch, [
        tools("write_file", path="test_example.py", content="def test_answer(): assert 1\n"),
        tools("edit_file", path="test_example.py", old_text="assert 1", new_text="assert 2"),
        tools("edit_file", path="existing_test.py", old_text="False", new_text="True"),
        tools("write_file", path="untouched_test.go", content="package example"),
        tools("write_file", path="answer.py", content="value = 42\n"),
        tools("run_command", argv=[sys.executable, "-m", "pytest", "-q"]),
        stop(),
    ])
    (workspace / "existing_test.py").write_text("def test_old(): assert False\n")
    assert cli.main([*resume, "--message", "Update tests and implementation."],
                    approve_action=lambda req: req.target.name != "untouched_test.go") == 0
    capsys.readouterr()
    assert cli.main(["show", *resume[1:]]) == 0
    last = json.loads(capsys.readouterr().out)["last_turn"]
    assert last["local_test_edits"] == {"test_example.py": "created", "existing_test.py": "modified"}
    assert last["verified_revision"] and not last["unresolved_validation"]
    assert cli.local_test_edits(history(), cli.UUID(int=0)) == {}


def test_guard_rejects_third_identical_failed_edit_and_model_uses_result(tmp_path, monkeypatch):
    change = dict(path="answer.py", old_text="missing", new_text="new")
    workspace, resume, calls, history = session(tmp_path, monkeypatch, [
        tools("edit_file", **change),
        tools("edit_file", **dict(reversed(list(change.items())))),
        tools("edit_file", **change),
        tools("edit_file", path="answer.py", old_text="old", new_text="updated"),
        stop(),
    ])
    target = workspace / "answer.py"
    target.write_bytes(b"old\n")
    assert cli.main([*resume, "--message", "Update answer."], approve_action=lambda _: True) == 0
    assert target.read_bytes() == b"updated\n"
    assert "The same modification stalled" in calls[3].messages[-1].content
    rejected = [e.payload for e in history() if e.type == "tool_result" and e.payload.details.get("error_code") == "repeated_strategy"]
    assert len(rejected) == 1 and rejected[0].details["execution_outcome"] == "not_started"


@pytest.mark.parametrize("failure", ["changed_before_write", "write_receipt_error", "denied"])
def test_approval_is_bound_and_fail_closed(tmp_path, monkeypatch, failure):
    workspace, resume, calls, history = session(tmp_path, monkeypatch, [
        tools("write_file", path="answer.py", content="approved"), stop(),
    ])
    target = workspace / "answer.py"
    target.write_text("initial")
    append = SessionEventWriter.append

    def append_event(writer, kind, payload):
        if failure == "write_receipt_error" and kind == "tool_approval_decided":
            raise EventWriteError("Injected durable write failure.")
        return append(writer, kind, payload)

    def approve(request):
        assert "approved" in request.diff
        if failure == "changed_before_write":
            target.write_text("external")
        return failure != "denied"

    monkeypatch.setattr(SessionEventWriter, "append", append_event)
    result = cli.main([*resume, "--task-mode", "inspect", "--message", "Check the file."], approve_action=approve)
    assert target.read_text() == ("external" if failure == "changed_before_write" else "initial")
    if failure == "write_receipt_error":
        assert result == 1 and len(calls) == 1
    else:
        assert result == 0 and len(calls) == 2
        assert any(e.type == "tool_approval_decided" for e in history())
        assert next(e for e in history() if e.type == "tool_result").payload.details["execution_outcome"] == "not_started"


def test_spoofed_success_does_not_verify_mutation(tmp_path, monkeypatch):
    workspace, resume, calls, history = session(tmp_path, monkeypatch, [
        tools("write_file", path="answer.py", content="value = 1\n"),
        tools("run_command", argv=[sys.executable, "-c", 'print("1 passed")']),
        stop(), stop(),
    ])
    (workspace / "test_answer.py").write_text("def test_real():\n    assert False\n")
    result = cli.main([*resume, "--message", "Fix and verify."], approve_action=lambda _: True)
    assert result == 1 and "No effective verification" in calls[-1].messages[0].content
    assert history()[-1].payload.reason == "completion_unverified"


def test_unrelated_green_cannot_clear_failed_node_on_final_revision(tmp_path, monkeypatch):
    argv = [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    workspace, resume, calls, history = session(tmp_path, monkeypatch, [
        tools("write_file", path="answer.py", content="value = 1\n"),
        tools("run_command", argv=argv),
        tools("edit_file", path="answer.py", old_text="1", new_text="42"),
        tools("run_command", argv=argv + ["test_answer.py::test_other"]),
        stop(), tools("run_command", argv=argv), stop(),
    ])
    (workspace / "test_answer.py").write_text(
        "from answer import value\ndef test_result(): assert value == 42\ndef test_other(): assert value > 0\n")
    assert cli.main([*resume, "--message", "Fix and verify."], approve_action=lambda _: True) == 0
    assert len(calls) == 7
    assert [e.payload.reason for e in history() if e.type == "completion_gate_feedback"] == ["validation_failed"]
    assert history()[-1].payload.reason == "model_stop"


def test_fixture_error_needs_the_same_test_to_run_again(tmp_path, monkeypatch):
    argv = [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    workspace, resume, _, history = session(tmp_path, monkeypatch, [
        tools("write_file", path="answer.py", content="value = 1\n"),
        tools("run_command", argv=argv),
        tools("edit_file", path="answer.py", old_text="1", new_text="42"),
        tools("run_command", argv=argv + ["test_answer.py::test_other"]),
        stop(), tools("run_command", argv=argv + ["test_answer.py::test_result"]), stop(),
    ])
    (workspace / "test_answer.py").write_text(
        "import pytest\nfrom answer import value\n@pytest.fixture\n"
        "def checked():\n    assert value == 42\n    return value\n"
        "def test_result(checked): assert checked == 42\ndef test_other(): assert True\n")
    assert cli.main([*resume, "--message", "Verify both cases."], approve_action=lambda _: True) == 0
    assert [e.payload.reason for e in history() if e.type == "completion_gate_feedback"] == ["validation_failed"]
    assert history()[-1].payload.reason == "model_stop"


def test_pytest_recheck_uses_node_identity_and_excludes_skips(tmp_path):
    from minicodeagent.execution.evidence import pytest_checks

    receipt = tmp_path / "cases.xml"
    def check(name, body="", cwd="."):
        receipt.write_text(f'<testsuite><testcase classname="test_total" name="{name}">{body}</testcase></testsuite>')
        return pytest_checks(receipt, cwd)

    _, _, failed = check("test_total[odd]", "<failure/>")
    assert len(failed) == 1
    assert check("test_total[odd]") == (1, failed, [])
    assert check("test_total[odd]", "<skipped/>") == (0, [], [])
    assert check("test_total[even]")[1] != failed
    assert check("test_total[odd]", cwd="sub")[1] != failed


def test_green_receipt_expires_on_the_next_edit(tmp_path, monkeypatch):
    argv = [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    workspace, resume, calls, history = session(tmp_path, monkeypatch, [
        tools("write_file", path="answer.py", content="value = 42\n"), tools("run_command", argv=argv),
        tools("edit_file", path="answer.py", old_text="42", new_text="43"),
        stop(), tools("edit_file", path="answer.py", old_text="43", new_text="42"), tools("run_command", argv=argv), stop(),
    ])
    (workspace / "test_answer.py").write_text("from answer import value\n\ndef test_result():\n    assert value == 42\n")
    assert cli.main([*resume, "--message", "Implement and verify the answer."], approve_action=lambda _: True) == 0
    assert "No effective verification" in calls[4].messages[0].content
    receipts = [item.payload.details.get("execution_evidence", {}) for item in history() if item.type == "tool_result"]
    assert sum(receipt.get("verified") is True for receipt in receipts) == 2
    assert history()[-1].payload.reason == "model_stop"


def test_guard_rebuilds_the_same_session_across_cli_reopen(tmp_path, monkeypatch):
    change = tools("edit_file", path="answer.py", old_text="missing", new_text="new")
    workspace, resume, calls, history = session(tmp_path, monkeypatch, [
        change, tools("edit_file", path="./answer.py", old_text="missing", new_text="new"), stop(),
        tools("edit_file", path="answer.py", old_text="missing", new_text="new"),
        tools("edit_file", path="answer.py", old_text="old", new_text="updated"), stop(),
    ])
    (workspace / "answer.py").write_bytes(b"old")
    assert cli.main([*resume, "--task-mode", "inspect", "--message", "Inspect earlier problem."]) == 0
    assert cli.main([*resume, "--message", "Try a different edit."], approve_action=lambda _: True) == 0
    assert "The same modification stalled" in calls[4].messages[-1].content
    assert (workspace / "answer.py").read_bytes() == b"updated"
    assert sum(event.type == "turn_finished" for event in history()) == 2


def test_a_reverted_patch_is_not_a_delivered_change(tmp_path, monkeypatch):
    workspace, resume, calls, _ = session(tmp_path, monkeypatch, [
        tools("write_file", path="answer.py", content="changed"),
        tools("write_file", path="answer.py", content="original"),
        stop(), stop(),
    ])
    (workspace / "answer.py").write_text("original")
    assert cli.main([*resume, "--message", "Make the requested edit."], approve_action=lambda _: True) == 1
    assert "No effective workspace change" in calls[-1].messages[0].content


def test_saved_gate_resumes_without_replaying_the_saved_stop(tmp_path, monkeypatch):
    workspace, resume, calls, history = session(tmp_path, monkeypatch, [
        stop(), tools("write_file", path="answer.py", content="42"), stop(),
    ])
    append = SessionEventWriter.append

    def append_event(writer, kind, payload):
        if kind == "model_request_started" and payload.trigger == "gate_followup":
            raise EventWriteError("Injected failure after the gate was saved.")
        return append(writer, kind, payload)

    with monkeypatch.context() as offline:
        offline.setattr(SessionEventWriter, "append", append_event)
        assert cli.main([*resume, "--message", "Create the requested file."], approve_action=lambda _: True) == 1
    assert history()[-1].type == "completion_gate_feedback"
    assert len(calls) == 1 and not (workspace / "answer.py").exists()
    assert cli.main([*resume, "--continue"], approve_action=lambda _: True) == 0
    assert (workspace / "answer.py").read_text() == "42"
    assert len(calls) == 3
    assert "No effective workspace change" in calls[1].messages[0].content
    assert [event.payload.attempt for event in history() if event.type == "model_request_started"] == [1, 2, 3]


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups")
def test_native_timeout_stops_non_detached_grandchild(tmp_path):
    from uuid import uuid4
    from minicodeagent.tools.process import execute_command

    marker = tmp_path / "escaped"
    child = "import pathlib,sys,time; time.sleep(2); pathlib.Path(sys.argv[1]).touch()"
    parent = (
        "import pathlib,subprocess,sys,time; "
        "subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2]]); "
        "pathlib.Path('started').touch(); time.sleep(10)"
    )
    outcome = execute_command(
        (sys.executable, "-c", parent, child, str(marker)), tmp_path, 0.8, uuid4(), lambda *_: True,
    )
    assert (tmp_path / "started").is_file() and outcome.status == "timeout"
    time.sleep(1.4)
    assert not marker.exists()
