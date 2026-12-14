"""Previews and approvals for the built-in workspace tools."""

from collections.abc import Callable
from dataclasses import dataclass
from difflib import unified_diff
from hashlib import sha256
from pathlib import Path
from typing import Literal
from uuid import UUID


Action = Literal["write_file", "edit_file", "run_command", "run_tests"]
MAX_PREVIEW_BYTES = 64 * 1024
_WIDER_EFFECT = {"bash", "cmd", "dash", "fish", "powershell", "pwsh", "sh", "zsh",
                 "curl", "wget", "git", "rm", "rmdir", "mv", "chmod"}


@dataclass(frozen=True, slots=True)
class ApprovalRequest:
    call_id: UUID
    action: Action
    target: Path
    fingerprint: str
    diff: str | None = None
    before: str | None = None
    after: str | None = None
    argv: tuple[str, ...] = ()
    timeout_seconds: float | None = None
    warning: str | None = None
    workspace_revision: str | None = None
    test_files: tuple[tuple[str, str], ...] = ()
    test_policy: str | None = None
    max_output_chars: int | None = None


ApproveAction = Callable[[ApprovalRequest], bool]


def digest(content: bytes | None) -> str | None:
    return None if content is None else sha256(content).hexdigest()


def file_preview(path: str, before: str | None, after: str) -> str:
    """Keep whitespace visible, including changes that only affect line endings."""
    old_lines = [] if before is None else [repr(line) + "\n" for line in before.splitlines(keepends=True)]
    new_lines = [repr(line) + "\n" for line in after.splitlines(keepends=True)]
    return "".join(unified_diff(old_lines, new_lines, "/dev/null" if before is None else f"a/{path}", f"b/{path}"))


def command_warning(argv: tuple[str, ...]) -> str | None:
    program = Path(argv[0]).stem.casefold()
    if program in _WIDER_EFFECT or (program.startswith("python") and "-c" in argv):
        return "This command can have effects beyond the workspace with your OS permissions."
    return None
