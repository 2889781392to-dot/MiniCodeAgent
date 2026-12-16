"""Exercise trace export with the real event store and no model credentials."""
import json
from uuid import uuid4


from minicodeagent import cli
from minicodeagent.context.events import ModelRequestStartedPayload, UserMessagePayload
from minicodeagent.context.store import JsonlEventStore
from minicodeagent.session.service import SessionService
from test_execution_controls import session, stop, tools


def payload(file):
    page = file.read_text(encoding="utf-8")
    return json.loads(page.split('<script id="trace" type="application/json">')[1].split("</script>")[0])


def test_offline_trace_demo_and_exclusive_creation(tmp_path, monkeypatch):
    monkeypatch.delenv("MINICODEAGENT_API_KEY", raising=False)
    out = tmp_path / "go.html"
    args = ["trace", "--demo", "-o", str(out)]
    assert cli.main(args) == 0
    demo = payload(out)
    assert demo["verifier"] == "Passed" and demo["status"] == "limited"
    assert len(demo["rows"]) == 98
    assert demo["rows"][83]["facts"]["Approval"] == 83
    assert sum(r["facts"].get("Input", 0) for r in demo["rows"]) == 142510
    assert demo["rows"][87]["facts"]["Exit code"] == 0
    original = out.read_bytes()
    assert cli.main(args) == 2 and out.read_bytes() == original
    assert cli.main(args[:-1] + [str(tmp_path / "session.jsonl")]) == 2


def test_trace_redacts_open_session_and_does_not_settle_request(tmp_path, monkeypatch):
    project = tmp_path / "private-project"
    project.mkdir()
    store = JsonlEventStore(tmp_path)
    secret = "</script><script>alert('sensitive')</script>"
    with SessionService(store).create(project, secret) as handle:
        turn = uuid4()
        handle.writer.append("user_message", UserMessagePayload(turn_id=turn, content=secret))
        handle.writer.append("model_request_started", ModelRequestStartedPayload(
            turn_id=turn, request_id=uuid4(), attempt=1, trigger="initial"))
    log = tmp_path / "sessions" / f"{handle.session_id}.jsonl"
    before = log.read_bytes()
    monkeypatch.delenv("MINICODEAGENT_API_KEY", raising=False)
    out = tmp_path / "session.html"
    args = ["trace", "--session", str(handle.session_id), "--data-root", str(tmp_path), "-o", str(out)]
    assert cli.main(args) == 0
    assert log.read_bytes() == before
    html = out.read_text(encoding="utf-8")
    assert all(value not in html for value in ("sensitive", "private-project", str(turn), str(handle.session_id)))
    data = payload(out)
    assert data["status"] == "open" and data["rows"][-1]["status"] == "registered"
    assert "Input" not in data["rows"][-1]["facts"]
    with log.open("ab") as stream:
        stream.write(b"invalid\n")
    missing = tmp_path / "invalid.html"
    assert cli.main(args[:-1] + [str(missing)]) == 2 and not missing.exists()


def test_trace_edit_receipt_redacts_content(tmp_path, monkeypatch):
    _, resume, _, _ = session(tmp_path, monkeypatch, [
        tools("write_file", path="private-name.py", content="secret_marker"), stop(),
    ])
    cli.main([*resume, "--message", "sensitive task"], approve_action=lambda _: True)
    out = tmp_path / "edited.html"
    assert cli.main(["trace", "--session", *resume[1:], "-o", str(out)]) == 0
    data = payload(out)
    assert data["changed"]
    assert data["verification"] == "No current receipt"
    edit, = [r for r in data["rows"] if r["kind"] == "Edit"]
    assert edit["facts"]["Change"] == "Created"
    assert not any(x in str(data) for x in ("private-name", "secret_marker", "sensitive task"))
