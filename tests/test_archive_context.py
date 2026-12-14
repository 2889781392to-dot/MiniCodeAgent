"""Policy 2 on the persistent CLI, actual SDK payload, restore and immutable archive."""

import json
import re
from uuid import uuid4

import pytest
from pydantic import ValidationError

from minicodeagent import cli
from minicodeagent.config import Settings
from minicodeagent.context.archive import RetrieveArchiveArgs, SessionArchive
from minicodeagent.context.budget import BudgetPolicy, SystemPromptParts, TokenEstimator
from minicodeagent.context.builder import ContextBuilder
from minicodeagent.context.compression import lifecycle
from minicodeagent.context.events import HistoryError, TextReplacement, inspect_projection_history
from minicodeagent.context.manager import ContextWindowManager
from minicodeagent.context.replay import SessionReplay
from minicodeagent.context.store import JsonlEventStore
from minicodeagent.llm import LLMClient
from minicodeagent.session.service import SessionService
from test_l2_persistence import tool_history
from test_l3_cli import archive_session
from test_llm import FakeSDK, sdk_reply, sdk_call, settings
from test_session_resume_fork import run_session_process


def calls(*entries):
    return sdk_reply(calls=tuple(sdk_call(name, json.dumps(args), f"call-{n}")
                                 for n, (name, args) in enumerate(entries)), finish="tool_calls")


def test_session_cli_archives_before_dispatch_retrieves_and_resumes(tmp_path, monkeypatch):
    configured = settings(thinking=True)
    monkeypatch.setattr(Settings, "from_env", lambda _: configured)
    monkeypatch.setattr(cli, "_run_environment_prompt", lambda *_: lambda: "Python is available.")
    project = tmp_path / "project"
    project.mkdir()
    old = "".join(f"key_{i:03} = '{i * 47:012}' # billing migration rule for legacy balances\n" for i in range(175))
    (project / "tables.py").write_text(old, encoding="utf-8")
    (project / "remaining.py").write_text("unique_current_rate = 81\n", encoding="utf-8")
    store = JsonlEventStore(tmp_path / "data")
    with SessionService(store).create(project) as handle:
        sid = handle.session_id
    base = ["resume", str(sid), "--data-root", str(store.root), "--task-mode", "inspect", "--archive-context"]
    seed = FakeSDK(calls(("read_file", {"path": "tables.py", "line_count": 200})),
                   calls(("write_file", {"path": "tables.py", "content": "active = 15\n"})),
                   calls(("read_file", {"path": "remaining.py"})), sdk_reply("Recorded the migrated table."))
    monkeypatch.setattr(cli, "LLMClient", lambda conf: LLMClient(conf, sdk_client=seed))
    assert cli.main([*base, "--compact-context", "30000", "200", "--message", "Review the rate migration."],
                    approve_action=lambda *_: True) == 0
    assert not list((store.root / "archives").rglob("*.json"))
    original = tuple(store.iter_events(sid))
    journal = store.root / "sessions" / f"{sid}.jsonl"
    prefix = journal.read_bytes()
    with monkeypatch.context() as fail:
        def cannot_save(self, history, payload):
            raise OSError("injected storage failure")
        fail.setattr(SessionArchive, "persist", cannot_save)
        no_dispatch = FakeSDK()
        fail.setattr(cli, "LLMClient", lambda conf: LLMClient(conf, sdk_client=no_dispatch))
        assert cli.main([*base, "--compact-context", "3900", "200", "--message", "Inspect the archived table."]) != 0
        assert no_dispatch.requests == []
        assert not any(e.type in {"compaction_committed", "model_request_started"}
                       for e in tuple(store.iter_events(sid))[len(original):])
    class Recall(FakeSDK):
        def create(self, **wire):
            self.requests.append(wire)
            assert wire.get("tools")
            messages = wire["messages"]
            assert set(m["tool_call_id"] for m in messages if m["role"] == "tool") == {
                call["id"] for m in messages for call in m.get("tool_calls", [])
            }
            if len(self.requests) == 1:
                markers = [m["content"] for m in messages if m["role"] == "tool" and m["content"].startswith("[Session archive ")]
                assert len(markers) == 1
                self.key = re.match(r"\[Session archive ([a-f0-9]{64})", markers[0])[1]
                record = json.loads((store.root / "archives" / str(sid) / f"{self.key}.json").read_bytes())
                assert record["sha256"] == lifecycle.digest(record["content"])
                assert "key_105" in record["content"] and "key_105" not in json.dumps(messages)
                assert any("unique_current_rate" in m.get("content", "") for m in messages)
                persisted = [json.loads(line) for line in journal.read_bytes().splitlines()]
                assert [r["type"] for r in persisted[-2:]] == ["compaction_committed", "model_request_started"]
                assert persisted[-2]["payload"]["levels"] == ["L3"]
                assert persisted[-2]["payload"]["policy_version"] == 2
                return calls(("retrieve_archive", {"archive_id": self.key, "query": "key_105", "max_chars": 90}))
            assert messages[-1]["role"] == "tool" and "key_105" in messages[-1]["content"]
            assert len(messages[-1]["content"]) <= 90
            return sdk_reply("Recovered the requested prior rate.")
    sdk = Recall()
    monkeypatch.setattr(cli, "LLMClient", lambda conf: LLMClient(conf, sdk_client=sdk))
    assert cli.main([*base, "--compact-context", "3900", "200", "--message", "Look up the old rule."]) == 0
    assert len(sdk.requests) == 2 and journal.read_bytes().startswith(prefix)
    history = tuple(store.iter_events(sid))
    assert history[:len(original)] == original
    result = [e.payload for e in history if e.type == "tool_result"][-1]
    assert result.details["session_id"] == str(sid) and result.details["archive_id"] == sdk.key
    assert result.output == next(e.payload.output for e in original if e.type == "tool_result")[
        result.details["start_char"]:result.details["start_char"] + result.details["returned_chars"]]
    assert result.call_id in SessionReplay(store).replay(sid, "System").state.consumed_call_ids
    archive_files = list((store.root / "archives" / str(sid)).glob("*.json"))
    persistent = archive_files[0].read_bytes()
    before = journal.read_bytes()
    run_session_process("""
from pathlib import Path
from uuid import UUID
import sys
from minicodeagent.context.replay import SessionReplay
from minicodeagent.context.store import JsonlEventStore
from minicodeagent.context.archive import SessionArchive, RetrieveArchiveArgs
root, sid, key = Path(sys.argv[1]), UUID(sys.argv[2]), sys.argv[3]
store = JsonlEventStore(root)
for _ in range(2):
    state = SessionReplay(store).replay(sid, "Check").state
    text, details = SessionArchive(root / "archives", sid).lookup(RetrieveArchiveArgs(archive_id=key, query="key_105"), state.history)
    assert "key_105" in text and details["found"]
""", str(store.root), str(sid), sdk.key, cwd=project)
    assert journal.read_bytes() == before and archive_files[0].read_bytes() == persistent
    # Build a distinct second checkpoint. Keep the previously retrieved fact
    # and the untouched earlier source visible in the next real SDK envelope.
    second_table = old.replace("key_", "zone_")
    (project / "zones.py").write_text(second_table, encoding="utf-8")
    more = FakeSDK(calls(("read_file", {"path": "zones.py", "line_count": 200})),
                   calls(("edit_file", {"path": "zones.py", "old_text": "zone_001", "new_text": "rate_zero_one"})),
                   sdk_reply("Migrated the zone identifiers."))
    monkeypatch.setattr(cli, "LLMClient", lambda conf: LLMClient(conf, sdk_client=more))
    assert cli.main([*base, "--compact-context", "30000", "200", "--message", "Migrate the zone identifiers."],
                    approve_action=lambda *_: True) == 0
    after = FakeSDK(sdk_reply("Both migrations remain available."))
    monkeypatch.setattr(cli, "LLMClient", lambda conf: LLMClient(conf, sdk_client=after))
    assert cli.main([*base, "--compact-context", "4000", "200", "--message", "Check both migrations."]) == 0
    wire, = after.requests
    markers = [m["content"] for m in wire["messages"] if m["role"] == "tool" and m["content"].startswith("[Session archive ")]
    assert len(markers) == 2 and any(sdk.key in text for text in markers)
    assert any(m["content"] == result.output for m in wire["messages"] if m["role"] == "tool")
    assert any("unique_current_rate" in m.get("content", "") for m in wire["messages"])
    assert len([e for e in store.iter_events(sid) if e.type == "compaction_committed"]) == 2
    assert archive_files[0].read_bytes() == persistent
    with SessionService(store).fork(sid) as child:
        child_id = child.session_id
    fork = FakeSDK(calls(("retrieve_archive", {"archive_id": sdk.key, "query": "key_105", "max_chars": 60})),
                   sdk_reply("Confirmed the inherited rate."))
    monkeypatch.setattr(cli, "LLMClient", lambda conf: LLMClient(conf, sdk_client=fork))
    child_args = [str(child_id) if arg == str(sid) else arg for arg in base if arg != "--archive-context"]
    assert cli.main([*child_args, "--message", "Recall the inherited rate."]) == 0
    child_record = json.loads((store.root / "archives" / str(child_id) / f"{sdk.key}.json").read_bytes())
    assert child_record["session_id"] == str(child_id) and child_record["event_id"] != json.loads(persistent)["event_id"]
    assert "key_105" in fork.requests[-1]["messages"][-1]["content"]
    args = RetrieveArchiveArgs(archive_id=sdk.key)
    archive = SessionArchive(store.root / "archives", sid)
    with pytest.raises(ValueError):
        SessionArchive(store.root / "archives", uuid4()).lookup(args, history)
    with pytest.raises(ValueError):
        archive.lookup(args, original)
    inconsistent = json.loads(persistent)
    inconsistent["source_call_id"] = str(uuid4())
    archive_files[0].write_text(json.dumps(inconsistent), encoding="utf-8")
    with pytest.raises(ValueError, match="Session original"):
        archive.lookup(args, history)
    corrupted = json.loads(persistent)
    corrupted["content"] = "fabricated"
    archive_files[0].write_text(json.dumps(corrupted))
    with pytest.raises(ValueError):
        archive.lookup(args, history)
    for fields in ({"archive_id": "../outside"}, {"archive_id": sdk.key, "max_chars": 12001}):
        with pytest.raises(ValidationError):
            RetrieveArchiveArgs(**fields)


def test_policy_2_rejects_unconsumed_unknown_and_forged_tool_replacements(tool_history):
    _, _, writer, eligible, blocked = tool_history
    history = writer.history
    index = lifecycle.index(history)
    builder = ContextBuilder()
    state = inspect_projection_history(history)
    assert {event.seq for event in blocked}.isdisjoint(state.archive_sources())
    for event in (*blocked, eligible[0]):
        ref = lifecycle.reference(event, index[event.seq])
        text = lifecycle.marker(ref)
        if event == eligible[0]:
            text += "invented result"
        with pytest.raises(HistoryError):
            builder.project(history, "System", levels=("L3",), policy_version=2,
                            replacements=(TextReplacement(target_seq=event.seq, content=text,
                                                          archive=ref, archive_level="L3"),))


def test_archive_handoff_checks_target_and_fragments(archive_session):
    store, sid, _, _, _, _, protected = archive_session
    from test_l2_persistence import _start
    from minicodeagent.protocol import ModelReply
    with SessionService(store).open(sid) as handle:
        _start(handle.writer, "Keep the new milestone.")
        history = handle.writer.history
    def summary(request, *, max_output_tokens):
        payload = json.loads(request.messages[-1].content)
        result = {f: [] for f in ("files", "commands", "errors", "tests")}
        for item in payload["evidence"]:
            for label in result:
                if label in item["allowed_fields"] and not result[label]:
                    result[label].append(item["id"])
                    break
        assert result["commands"] and result["files"] and result["errors"] and result["tests"]
        return ModelReply(content=json.dumps({"task_goal": payload["task_goal"], **result}), finish_reason="stop")
    parts = SystemPromptParts("System")
    builder = ContextBuilder()
    view = builder.project(history, parts.text)
    policy = BudgetPolicy(4500, 200)
    manager = ContextWindowManager(builder, TokenEstimator(), policy, archive_mode=True, summarizer=summary)
    prepared = manager.prepare(history, view, parts, ())
    commit = prepared.compaction
    assert commit is not None and "L4" in commit.levels, prepared.diagnostic
    assert commit.after_tokens <= commit.target_tokens == policy.low_watermark
    assert commit.checkpoint.covered_through_seq < protected.seq
    assert prepared.request.messages[-1].content == "Keep the new milestone."
    visible = prepared.request.messages[1].content.splitlines()[2]
    assert {"task_goal", "constraints", "files", "commands", "errors", "tests", "open_issues", "next_steps"} <= json.loads(visible).keys()
    assert any(m.role == "tool" and m.content == protected.payload.output for m in prepared.request.messages)
    assert all(ref.source_seq < protected.seq for ref in commit.checkpoint.archives)
    with pytest.raises(ValidationError):
        type(commit).model_validate(commit.model_dump() | {"target_tokens": commit.after_tokens - 1})


def test_summary_restart_preserves_the_dispatch_or_its_unknown_outcome(tmp_path):
    from minicodeagent.protocol import ModelReply
    calls = []
    sid = uuid4()
    archive = SessionArchive(tmp_path / "private", sid)
    def respond():
        calls.append("confirmed")
        return ModelReply(content="a complete reply", finish_reason="stop")
    key = lifecycle.digest("summary body, source and limits")
    reply, cached = archive.summarize_once(key, respond)
    assert not cached
    again, cached = SessionArchive(archive.root, sid).summarize_once(key, respond)
    assert again == reply and cached and calls == ["confirmed"]
    def crash():
        calls.append("unknown")
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        archive.summarize_once(lifecycle.digest("new checkpoint"), crash)
    with pytest.raises(HistoryError):
        SessionArchive(archive.root, sid).summarize_once(lifecycle.digest("new checkpoint"), respond)
    assert calls == ["confirmed", "unknown"]


def test_resume_unknown_registered_main_does_not_redispatch(tmp_path, monkeypatch):
    from minicodeagent.context.events import ModelRequestStartedPayload, UserMessagePayload
    settings_value = settings()
    monkeypatch.setattr(Settings, "from_env", lambda _: settings_value)
    project = tmp_path / "project"
    project.mkdir()
    store = JsonlEventStore(tmp_path / "private")
    with SessionService(store).create(project) as handle:
        sid, turn = handle.session_id, uuid4()
        handle.writer.append("user_message", UserMessagePayload(turn_id=turn, content="Review the current changes."))
        handle.writer.append("model_request_started", ModelRequestStartedPayload(
            turn_id=turn, request_id=uuid4(), attempt=1, trigger="initial"))
    sdk = FakeSDK()
    monkeypatch.setattr(cli, "LLMClient", lambda conf: LLMClient(conf, sdk_client=sdk))
    before = tuple(store.iter_events(sid))
    assert cli.main(["resume", str(sid), "--data-root", str(store.root), "--continue", "--archive-context",
                     "--compact-context", "88872", "4096"]) != 0
    assert tuple(store.iter_events(sid)) == before and sdk.requests == []


@pytest.mark.parametrize(("kind", "argv", "stdout", "expected"), [
    ("diff", ["git", "diff"], "diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1 +1 @@\n-x\n+y", "@@ -1 +1 @@"),
    ("json", ["python", "-m", "json.tool"], '{"status":"ok","rows":[1,2,3]}', '"status":"ok"'),
    ("html", ["formatter", "--format", "html"], "<title>Build record</title><p>detail</p>", "Build record"),
    ("list_files", [], "\n".join(f"lib/module{i}.py" for i in range(12)), "[12 listed paths]"),
])
def test_typed_excerpts_are_grounded_in_the_recorded_result(kind, argv, stdout, expected):
    from minicodeagent.protocol import ToolCall, ToolResult
    call = ToolCall(name="run_command" if argv else "list_files", provider_call_id="receipt",
                    arguments_raw=json.dumps({"argv": argv} if argv else {"path": "."}))
    text = f"Exit code: 0\nstdout:\n{stdout}\nstderr:\n" if argv else stdout
    data = {"exit_code": 0, "stdout": stdout, "stderr": ""} if argv else {"count": 12}
    result = ToolResult(call_id=call.call_id, status="ok", output=text, details=data)
    if argv:
        assert lifecycle._command_kind({"argv": argv}, result) == kind
        assert lifecycle._command_kind({"argv": ["bash", "-c", "echo hello"]}, result) is None
    ref = lifecycle.ArchiveRef(archive_id="0" * 64, sha256=lifecycle.digest(text), source_seq=5,
                               source_call_id=call.call_id, content_type=kind, lifecycle="derived", original_chars=len(text))
    excerpt = lifecycle.excerpt(ref, call, result)
    assert excerpt.startswith(lifecycle.marker(ref)) and expected in excerpt
    if argv:
        assert lifecycle.excerpt(ref, call, result.model_copy(update={"output": "unrelated"})) is None


def test_lifecycle_protects_partial_reads_and_unknown_shell(tmp_path):
    from minicodeagent.context.events import ToolResultPayload
    from minicodeagent.protocol import ToolCall
    from minicodeagent.tools.builtin import register_builtin_tools
    from minicodeagent.tools.registry import ToolRegistry
    from minicodeagent.workspace import Workspace
    from test_l2_persistence import _reply, _start
    project = tmp_path / "project"
    project.mkdir()
    (project / "rates.py").write_text("A = 17\nB = 19\n")
    registry = ToolRegistry()
    register_builtin_tools(registry, confirm_command=lambda *_: False)
    with SessionService(JsonlEventStore(tmp_path / "data")).create(project) as handle:
        writer = handle.writer
        turn = _start(writer, "Review migration.")
        seqs = []
        consumed = ()
        for n, (name, args) in enumerate((
            ("read_file", {"path": "rates.py", "line_count": 1}),
            ("read_file", {"path": "rates.py"}), ("read_file", {"path": "./rates.py"}),
            ("edit_file", {"path": "rates.py", "old_text": "A = 17", "new_text": "A = 18"}),
            ("search_code", {"query": "A = 18"}), ("search_code", {"query": "A = 18"}),
        ), 1):
            call = ToolCall(name=name, arguments_raw=json.dumps(args), provider_call_id=f"life-{n}")
            _reply(writer, turn, n, calls=(call,), consumed=consumed)
            result = registry.execute(call, Workspace(project))
            seqs.append(writer.append("tool_result", ToolResultPayload(turn_id=turn, **result.model_dump())).seq)
            consumed = (call.call_id,)
        actual = lifecycle.index(writer.history)
        assert [actual[seq].lifecycle for seq in seqs] == ["fresh", "superseded", "stale", "derived", "duplicate", "derived"]
        assert inspect_projection_history(writer.history).handoff_bounds(actual).protected_from_seq < seqs[0]
