"""Build a bounded Pytest command from workspace-relative selectors."""

from dataclasses import dataclass
import os
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import stat
import sys
from typing import Annotated

from pydantic import Field

from ..protocol import ProtocolModel
from ..workspace import Workspace, WorkspaceError
from .permissions import digest

_SELECTOR = re.compile(r"tests/(?:[A-Za-z0-9_]+/)*test_[A-Za-z0-9_]+\.py")
_NODE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\[[A-Za-z0-9_.-]{1,120}\])?")


class RunTestsArgs(ProtocolModel):
    targets: list[Annotated[str, Field(max_length=420)]] = Field(
        default_factory=list, max_length=8, description="Public allowlisted test files or exact file::node selectors. Use paths from inspect_project(mode=tests). No shell commands or pytest flags.",
    )
    node_ids: list[Annotated[str, Field(max_length=420)]] = Field(
        default_factory=list, max_length=8, description="Exact public file::test_name or file::Class::test_name nodes only. Put bare file paths in targets.",
    )
    summary_only: bool = Field(default=False, description="Capture passing test output for a concise verification receipt; failures retain diagnostics.")
    timeout: float = Field(default=30, gt=0, le=30, allow_inf_nan=False)
    max_output_chars: int = Field(default=12_000, ge=512, le=16_000)


class TestSelectionError(ValueError):
    def __init__(self, code: str, message: str, rejection: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.rejection = rejection or code


@dataclass(frozen=True, slots=True)
class TestRunner:
    python: Path
    allowed_files: frozenset[str] | None = None

    def __post_init__(self) -> None:
        if not self.python.is_absolute():
            raise ValueError("Configure an absolute Python executable for structured tests.")

    @property
    def prefix(self) -> tuple[str, ...]:
        return (str(self.python), "-B", "-P", "-m", "pytest", "-s", "-q", "-p", "no:cacheprovider",
                "--noconftest", "-c", os.devnull, "--rootdir=.", "--confcutdir=.", "-o", "junit_family=xunit1")

    @property
    def quiet_prefix(self) -> tuple[str, ...]:
        return tuple("--capture=sys" if part == "-s" else part for part in self.prefix)

    @property
    def policy_fingerprint(self) -> str:
        """Bind the selector policy, fixed interpreter/flags and entire trusted allowlist."""
        policy = ["structured-pytest-v2.6.1", self.prefix, self.quiet_prefix, _SELECTOR.pattern, _NODE.pattern,
                  sorted(self.allowed_files) if self.allowed_files is not None else None]
        return digest(json.dumps(policy, separators=(",", ":")).encode())

    @staticmethod
    def _visible_file(workspace: Workspace, path: str) -> Path:
        target = workspace.root
        for part in PurePosixPath(path).parts:
            target = target / part
            entry = target.lstat()
            if stat.S_ISLNK(entry.st_mode) or (
                getattr(entry, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            ):
                raise TestSelectionError("test_input_unavailable", "Test paths cannot contain aliases.", "test_path_alias")
        if not stat.S_ISREG(entry.st_mode) or target != workspace.resolve_path(path, expect="file"):
            raise TestSelectionError("test_input_unavailable", "Select a regular workspace test file.")
        if entry.st_size > 256 * 1024:
            raise TestSelectionError("test_input_unavailable", "The test exceeds the preview byte limit.")
        return target

    def public_targets(self, workspace: Workspace) -> list[str]:
        """Bounded suggestions from this runner's visible inputs, without importing tests."""
        if self.allowed_files is None:
            tests_dir = workspace.root / "tests"
            try:
                item = tests_dir.lstat()
                if not stat.S_ISDIR(item.st_mode) or getattr(item, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                    return []
            except OSError:
                return []
            paths = (p.relative_to(workspace.root).as_posix() for p in workspace.walk_files(tests_dir))
        else:
            paths = sorted(self.allowed_files)
        found = []
        for path in paths:
            if not _SELECTOR.fullmatch(path) or len(path) > 420:
                continue
            try:
                self._visible_file(workspace, path)
            except (OSError, WorkspaceError, TestSelectionError):
                continue
            found.append(path)
            if len(found) == 16:
                break
        return found

    def prepare(self, args: RunTestsArgs, workspace: Workspace) -> tuple[tuple[str, ...], dict[str, str]]:
        selectors = (*args.targets, *args.node_ids)
        if not selectors:
            raise TestSelectionError("test_selection_count", "Select at least one visible file or exact node.", "empty_selection")
        if len(selectors) > 8 or len(set(selectors)) != len(selectors):
            raise TestSelectionError("test_selection_count", "Select 1–8 unique visible test files or nodes.")
        hashes = {}
        for index, selector in enumerate(selectors):
            path, *nodes = selector.split("::")
            if path.startswith("-"):
                raise TestSelectionError("test_target_not_allowed", "Pytest flags are fixed by the runner.", "unsupported_test_option")
            if PureWindowsPath(path).anchor or ".." in PureWindowsPath(path).parts:
                raise TestSelectionError("test_target_not_allowed", "Supply workspace-relative public test paths.", "test_path_scope")
            if not _SELECTOR.fullmatch(path):
                raise TestSelectionError("test_target_not_allowed", "Use an explicit tests/test_*.py workspace file.")
            if index >= len(args.targets) and not nodes:
                raise TestSelectionError("invalid_test_node", "Put bare file paths in targets; node_ids requires file::node.", "selector_field_mismatch")
            if len(nodes) > 2 or any(not _NODE.fullmatch(n) for n in nodes):
                raise TestSelectionError("invalid_test_node", "Use file::test_name or file::Class::test_name.")
            if self.allowed_files is not None and path not in self.allowed_files:
                raise TestSelectionError("test_target_not_allowed", "The selected file is outside this runner's public test allowlist.")
            try:
                target = self._visible_file(workspace, path)
                with target.open("rb") as stream:
                    content = stream.read(256 * 1024 + 1)
                if len(content) > 256 * 1024:
                    raise WorkspaceError("The test file exceeds the preview byte limit.")
            except FileNotFoundError as exc:
                raise TestSelectionError("test_input_unavailable", "The selected workspace test file is missing.", "test_file_missing") from exc
            except (OSError, WorkspaceError) as exc:
                raise TestSelectionError("test_input_unavailable", "The selected test must be a readable regular workspace file.") from exc
            hashes[path] = digest(content)
        prefix = self.quiet_prefix if args.summary_only else self.prefix
        return (*prefix, *selectors), hashes


def default_test_runner() -> TestRunner:
    return TestRunner(Path(sys.executable).absolute())
