"""Re-run a real model's edit on a reduced Go example. No network or model needed."""

import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from minicodeagent.protocol import ToolCall
from minicodeagent.tools.builtin import register_builtin_tools
from minicodeagent.tools.registry import ToolRegistry
from minicodeagent.tools.runtime import RuntimeTools
from minicodeagent.workspace import Workspace

# Recorded edit_file payload (job-rc1, Go Pig Latin, call 82, receipt 84). Everything around
# the loop is a small demonstration fixture, not the benchmark or its verifier.
BEFORE = """	cons := 0
	for cons < n && !isVowel(lower[cons]) {
		if lower[cons] == 'q' && cons+1 < n && lower[cons+1] == 'u' {
			break
		}
		cons++
	}"""
AFTER = BEFORE.replace("!isVowel(lower[cons])", "!isVowel(lower[cons]) && !(lower[cons] == 'y' && cons > 0)")
SOURCE = '''package demo

import "strings"

func isVowel(c byte) bool { return strings.ContainsRune("aeiou", rune(c)) }

// Only the consonant-prefix case needed in this example.
func translate(lower string) string {
	n := len(lower)
''' + BEFORE + '''
	return lower[cons:] + lower[:cons] + "ay"
}
'''
TEST = '''package demo

import "testing"

func TestSentence(t *testing.T) {
	for _, tc := range []struct{ in, want string }{{"my", "ymay"}, {"rhythm", "ythmrhay"}, {"yellow", "ellowyay"}} {
		if got := translate(tc.in); got != tc.want {
			t.Errorf("%s -> %s, want %s", tc.in, got, tc.want)
		}
	}
}
'''


def run(root: Path, go: str) -> None:
    source = root / "pig_latin.go"
    source.write_bytes(SOURCE.encode())
    test = root / "pig_latin_test.go"
    test.write_bytes(TEST.encode())
    (root / "go.mod").write_bytes(b"module demo\n\ngo 1.18\n")
    env = {k: os.environ[k] for k in ("PATH", "HOME", "USERPROFILE", "LOCALAPPDATA", "SYSTEMROOT",
                                      "TMP", "TEMP", "TMPDIR") if k in os.environ}
    env.update(GOTOOLCHAIN="local", GOPROXY="off", GOWORK="off", GOENV="off", CGO_ENABLED="0")

    def check():
        result = subprocess.run([go, "test", "-count=1", "-run", "TestSentence", "."], cwd=root,
                                env=env, capture_output=True, text=True, timeout=120)
        print(result.stdout + result.stderr, end="")
        return result

    print("1. Reproduce two failures")
    red = check()
    if red.returncode != 1 or not all(line in red.stdout for line in (
        "my -> myay, want ymay", "rhythm -> rhythmay, want ythmrhay"
    )):
        raise RuntimeError("Expected both original failure signatures. No edit applied.")

    print("2. Replay the recorded edit using MiniCodeAgent")
    approvals = []
    registry = ToolRegistry(RuntimeTools(lambda req: req.action == "edit_file" and req.target == source))
    register_builtin_tools(registry, confirm_command=lambda *_: False)
    call = ToolCall(provider_call_id="demo-edit", name="edit_file", arguments_raw=json.dumps(
        dict(path=source.name, old_text=BEFORE, new_text=AFTER)))
    result = registry.execute(call, Workspace(root), receipt=lambda req, ok: approvals.append((req, ok)))
    if result.status != "ok" or len(approvals) != 1 or not approvals[0][1]:
        raise RuntimeError(result.output)
    print(approvals[0][0].diff.rstrip())
    print("3. Run the same checks on the modified source")
    if test.read_bytes() != TEST.encode() or check().returncode:
        raise RuntimeError("Recheck failed.")
    print("3 cases passed | replay only | no model calls")


if __name__ == "__main__":
    go = shutil.which("go")
    if not go:
        raise SystemExit("Install Go 1.18+ or try the Python-only examples/repair_demo.py.")
    with TemporaryDirectory(prefix="mca-go-replay-") as tmp:
        run(Path(tmp).resolve(), go)
