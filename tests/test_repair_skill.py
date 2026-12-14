import json

import pytest

from minicodeagent import cli
from minicodeagent.protocol import ModelReply, ToolCall
from minicodeagent.session.service import SessionService
from minicodeagent.context.store import JsonlEventStore
from minicodeagent.skills import with_skill


@pytest.mark.parametrize("persistent", [False, True])
def test_operator_selects_packaged_skill_for_one_run(tmp_path, monkeypatch, persistent):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    shadow = workspace / "verify-public-contract" / "SKILL.md"
    shadow.parent.mkdir()
    shadow.write_text("candidate-supplied-marker", encoding="utf-8")
    (workspace / "public.txt").write_text("public example", encoding="utf-8")
    seen = []

    class FakeClient:
        def __init__(self, _settings):
            self.calls = 0

        def complete(self, request):
            seen.append(request)
            self.calls += 1
            if self.calls == 1:
                tool = ToolCall(provider_call_id="read-public", name="read_file",
                                arguments_raw=json.dumps({"path": "public.txt"}))
                return ModelReply(tool_calls=(tool,), finish_reason="tool_calls")
            return ModelReply(content="done", finish_reason="stop")

        def close(self):
            pass

    monkeypatch.setattr(cli, "LLMClient", FakeClient)
    monkeypatch.setenv("MINICODEAGENT_MODEL", "fake")
    monkeypatch.setenv("MINICODEAGENT_API_KEY", "offline-test")
    base = ["--workspace", str(workspace)]
    if persistent:
        data = tmp_path / "sessions"
        with SessionService(JsonlEventStore(data)).create(workspace) as handle:
            base = ["resume", str(handle.session_id), "--data-root", str(data)]
    args = ["--task-mode", "inspect", "--message", "Read public.txt"]
    body = with_skill("", "verify-public-contract").strip()
    for enabled in (True, False):
        seen.clear()
        option = ["--skill", "verify-public-contract"] if enabled else []
        assert cli.main([*base, *option, *args]) == 0
        assert len(seen) == 2
        for request in seen:
            system, = [message.content for message in request.messages if message.role == "system"]
            assert system.count(body) == int(enabled)
            assert "candidate-supplied-marker" not in system
            assert len(request.tools) == 6
        assert seen[-1].messages[-1].role == "tool"


def test_skill_name_cannot_select_an_arbitrary_file():
    with pytest.raises(ValueError, match="Unknown built-in skill"):
        with_skill("prompt", "../workspace/SKILL.md")
    assert with_skill("prompt", None) == "prompt"
