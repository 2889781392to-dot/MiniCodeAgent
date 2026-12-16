"""Offline walkthrough. Scripted model, real tools, real pytest, temporary Session."""
import argparse
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

from minicodeagent.agent import AgentLoop
from minicodeagent.config import LoopLimits
from minicodeagent.context.builder import ContextBuilder
from minicodeagent.context.replay import SessionReplay
from minicodeagent.context.store import JsonlEventStore
from minicodeagent.protocol import ModelReply, ToolCall
from minicodeagent.session.service import SessionService
from minicodeagent.tools.builtin import register_builtin_tools
from minicodeagent.tools.registry import ToolRegistry
from minicodeagent.tools.runtime import RuntimeTools

PYTEST = [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_totals.py"]


class ScriptedModel:
    def __init__(self):
        self.step = 0

    def complete(self, request):
        self.step += 1
        last = request.messages[-1].content
        if self.step == 1:
            name, args = "read_file", {"path": "totals.py"}
        elif self.step in (2, 4):
            name, args = "run_command", {"argv": PYTEST}
        elif self.step == 3 and "1 failed" in last and "assert 0 == 6" in last:
            print("1. Pytest caught the bug: assert 0 == 6")
            name, args = "edit_file", dict(path="totals.py", old_text="return 0",
                                         new_text="return sum(n for n in values if n % 2 == 0)")
        elif self.step == 5 and "2 passed" in last:
            return ModelReply(content="2 passed", finish_reason="stop")
        else:
            raise RuntimeError("Unexpected tool result. Check the example and pytest installation.")
        call = ToolCall(name=name, provider_call_id=f"demo-{self.step}", arguments_raw=json.dumps(args))
        return ModelReply(tool_calls=(call,), finish_reason="tool_calls")


def run(root, trace=None):
    project = root / "workspace"
    project.mkdir()
    for name in ("totals.py", "test_totals.py"):
        shutil.copyfile(Path(__file__).parent / "bugfix" / name, project / name)

    def approve(request):
        if request.action == "edit_file" and request.target == project / "totals.py":
            print("2. Edit preview (temporary copy only)")
            print(request.diff.rstrip())
            return True
        return (request.action == "run_command" and request.target == project
                and request.argv[:-1] == tuple(PYTEST) and request.argv[-1].startswith("--junitxml="))

    store = JsonlEventStore(root / "logs")
    registry = ToolRegistry(RuntimeTools(approve))
    register_builtin_tools(registry, confirm_command=lambda *_: False)
    with SessionService(store).create(project) as session:
        agent = AgentLoop(ScriptedModel(), registry, session.workspace, session.writer,
                          ContextBuilder(), LoopLimits(), task_mode="edit")
        outcome = agent.run_turn("Fix total_even without changing its tests.")
    replay = SessionReplay(store).replay(session.session_id, "")
    results = [e.payload for e in replay.state.history if e.type == "tool_result"]
    if (outcome.status != "completed" or outcome.reason != "model_stop" or replay.unknown_call_ids
            or [r.status for r in results] != ["ok", "error", "ok", "ok"]
            or results[-1].details["execution_evidence"]["tests_passed"] != 2):
        raise RuntimeError("Missing verification evidence.")
    print(f"3. Final pytest: {outcome.content} | gate: {outcome.status}")
    print(f"4. JSONL replay: {replay.last_seq} events, {len(replay.pending_calls)} pending calls")
    if trace:
        from minicodeagent.trace import export_trace
        export_trace(trace, replay)
        print(f"5. Offline trace saved to {trace}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, help="Export the temporary session to a new .html file.")
    args = parser.parse_args()
    if args.trace and (args.trace.suffix.lower() != ".html" or args.trace.exists()):
        parser.error("Choose a new .html file.")
    print("Offline demo | scripted model | real filesystem and pytest | no API")
    with TemporaryDirectory(prefix="mca-demo-") as folder:
        run(Path(folder).resolve(), args.trace)
