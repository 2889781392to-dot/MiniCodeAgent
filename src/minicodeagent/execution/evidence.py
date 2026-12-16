"""Execution observations derived from settled tool operations."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import stat
from xml.etree import ElementTree
from uuid import UUID

from ..context.events import ConversationHistory, ToolResultPayload
from ..workspace import IGNORED_NAMES, Workspace

_MAX_ENTRIES = 2_000
_MAX_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class WorkspaceRevision:
    digest: str
    files: dict[str, str]


def snapshot(workspace: Workspace, *, ignore_root_dirs: frozenset[str] = frozenset()) -> WorkspaceRevision | None:
    entries = 0
    remaining = _MAX_BYTES
    files: dict[str, str] = {}
    pending = [workspace.root]
    try:
        while pending:
            folder = pending.pop()
            for path in folder.iterdir():
                entries += 1
                if entries > _MAX_ENTRIES:
                    return None
                if path.name.casefold() in IGNORED_NAMES:
                    continue
                metadata = path.lstat()
                if stat.S_ISLNK(metadata.st_mode) or (
                    getattr(metadata, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
                ):
                    continue
                if stat.S_ISDIR(metadata.st_mode):
                    if folder == workspace.root and path.name in ignore_root_dirs:
                        continue
                    pending.append(path)
                elif stat.S_ISREG(metadata.st_mode):
                    if metadata.st_size > remaining:
                        return None
                    with path.open("rb") as stream:
                        content = stream.read(remaining + 1)
                    after = path.lstat()
                    if len(content) != metadata.st_size or (
                        metadata.st_ino, metadata.st_mtime_ns, metadata.st_size
                    ) != (after.st_ino, after.st_mtime_ns, after.st_size):
                        return None
                    remaining -= len(content)
                    files[path.relative_to(workspace.root).as_posix()] = sha256(content).hexdigest()
    except OSError:
        return None
    encoded = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return WorkspaceRevision(sha256(encoded).hexdigest(), files)


def validation_command(argv: tuple[str, ...]) -> bool:
    program = Path(argv[0]).stem.casefold()
    index = 1
    while index < len(argv) and argv[index] in {"-B", "-I", "-E", "-P", "-s", "-u"}:
        index += 1
    return program in {"pytest", "py.test"} or (
        (program == "py" or program.startswith("python")) and argv[index:index + 2] == ("-m", "pytest")
    )


def pytest_checks(receipt: Path, cwd: str) -> tuple[int, list[str], list[str]]:
    """Keep case identities for replay without persisting arbitrary parameter values."""
    try:
        with receipt.open("rb") as stream:
            data = stream.read(1024 * 1024 + 1)
        if len(data) > 1024 * 1024:
            return 0, [], []
        suite = ElementTree.fromstring(data)
        cases = suite.findall(".//testcase")
        if suite.tag not in {"testsuite", "testsuites"}:
            return 0, [], []
        passed, failed = [], []
        errors = False
        for case in cases:
            identity = [cwd, case.get("file"), case.get("classname"), case.get("name")]
            key = sha256(json.dumps(identity).encode()).hexdigest()
            if case.find("failure") is not None:
                failed.append(key)
            elif case.find("error") is not None:
                errors = True
                # Setup/teardown errors on named tests require a successful rerun.
                # Collection errors may have no runnable test identity.
                if case.get("classname") and case.get("name"):
                    failed.append(key)
            elif case.find("skipped") is None:
                passed.append(key)
        return (0 if failed or errors else len(passed)), passed, failed
    except (OSError, ElementTree.ParseError):
        return 0, [], []


def passed_tests(receipt: Path) -> int:
    return pytest_checks(receipt, ".")[0]


def test_diagnostic(receipt: Path) -> dict:
    """Capture bounded test facts without guessing a cause from stdout."""
    try:
        with receipt.open("rb") as stream:
            data = stream.read(1024 * 1024 + 1)
        if len(data) > 1024 * 1024:
            return {"status": "receipt_unavailable"}
        suite = ElementTree.fromstring(data)
        if suite.tag not in ("testsuites", "testsuite"):
            return {"status": "receipt_unavailable"}
        nodes = suite.findall(".//testcase")
        failures = []
        for case in nodes:
            failure = case.find("failure")
            if failure is None:
                failure = case.find("error")
            if failure is not None:
                file = case.get("file", "").replace("\\", "/")
                group, name = case.get("classname", ""), case.get("name", "")
                prefix = file.removesuffix(".py").replace("/", ".")
                node_id = None
                if prefix and (group == prefix or group.startswith(prefix + ".")):
                    class_path = group[len(prefix):].lstrip(".").replace(".", "::")
                    node_id = "::".join(part for part in (file, class_path, name) if part)[:420]
                failures.append({"node": ".".join((case.get("classname", ""), case.get("name", "")))[:280],
                                 "file": file[:240], "node_id": node_id,
                                 "message": failure.get("message", "")[:480], "kind": failure.tag})
                if len(failures) == 8:
                    break
        return {"status": "observed" if nodes else "no_test_nodes", "nodes": len(nodes), "failures": failures}
    except (OSError, ElementTree.ParseError):
        return {"status": "receipt_unavailable"}


def has_visible_tests(revision: WorkspaceRevision) -> bool:
    return any(Path(name).match("test_*.py") or Path(name).match("*_test.py") for name in revision.files)


def local_test_edits(history: ConversationHistory, turn_id: UUID) -> dict[str, str]:
    """Report likely test paths touched via file tools. Never use filenames as pass evidence."""
    edits = {}
    for event in history:
        item = event.payload
        if not isinstance(item, ToolResultPayload) or item.turn_id != turn_id or item.status != "ok":
            continue
        evidence = item.details.get("execution_evidence")
        if not isinstance(evidence, dict) or evidence.get("kind") != "file" or not evidence.get("changed"):
            continue
        target = evidence.get("target")
        if not isinstance(target, str) or "before" not in evidence or not evidence.get("after"):
            continue
        path = Path(target)
        if (path.match("test_*.py") or path.name.endswith(("_test.py", "_test.go", "Test.java", "Tests.java"))
                or path.stem.endswith((".test", ".spec")) or "tests" in path.parts[:-1]):
            edits.setdefault(target, "created" if evidence["before"] is None else "modified")
    return edits


def gate_evidence(history: ConversationHistory, turn_id: UUID) -> tuple[bool, str | None, bool]:
    changed = False
    verified_revision = None
    failed_validation = False
    failed_cases: set[str] = set()
    checked_cases: set[str] = set()
    for event in history:
        item = event.payload
        if not isinstance(item, ToolResultPayload) or item.turn_id != turn_id:
            continue
        evidence = item.details.get("execution_evidence")
        if not isinstance(evidence, dict):
            if item.details.get("execution_outcome") == "unknown":
                verified_revision = None
                checked_cases.clear()
            continue
        if evidence.get("changed") or evidence.get("uncertain"):
            changed |= bool(evidence.get("changed"))
            verified_revision = None
            checked_cases.clear()
        if evidence.get("validation_attempt"):
            failed_cases.update(evidence.get("failed_cases", ()))
            failed_validation = not evidence.get("verified", False)
            revision = evidence.get("revision") if not failed_validation else None
            if revision != verified_revision or failed_validation:
                checked_cases.clear()
            verified_revision = revision
            if revision:
                checked_cases.update(evidence.get("passed_cases", ()))
    return changed, verified_revision, failed_validation or not failed_cases.issubset(checked_cases)
