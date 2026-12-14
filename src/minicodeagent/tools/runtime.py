"""Evaluate approvals and record evidence at the built-in dispatch boundary."""

import os
import shutil
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import BaseModel

from ..execution.evidence import pytest_checks, snapshot, test_diagnostic, validation_command
from ..execution.trajectory import strategy_fingerprint
from ..protocol import ToolCall, ToolResult
from ..workspace import Workspace, WorkspaceError
from .permissions import ApprovalRequest, ApproveAction, MAX_PREVIEW_BYTES, command_warning, digest, file_preview
from .process import MAX_STREAM_BYTES, PosixCommandIdentity, execute_command
from .testing import RunTestsArgs, TestRunner, TestSelectionError


def _result(call: ToolCall, code: str, message: str, *, interrupted: bool = False) -> ToolResult:
    return ToolResult(
        call_id=call.call_id, status="interrupted" if interrupted else "error", output=message,
        details={"error_code": code, "execution_outcome": "not_started"},
    )


def _observed(result: ToolResult, **evidence: object) -> ToolResult:
    return result.model_copy(update={"details": {**result.details, "execution_evidence": evidence}})


def _identity(path: Path) -> tuple[int, int, int]:
    value = path.stat()
    return value.st_dev, value.st_ino, value.st_mode


def _file(workspace: Workspace, path: str) -> tuple[Path, bytes | None]:
    target = workspace.resolve_path(path, expect="write")
    if not target.exists():
        return target, None
    with target.open("rb") as stream:
        content = stream.read(256 * 1024 + 1)
    if len(content) > 256 * 1024 or b"\0" in content:
        raise ValueError("Only bounded UTF-8 text files can be edited.")
    return target, content


class RuntimeTools:
    def __init__(
        self, approve: ApproveAction, *, command_limit: float = 300,
        command_identity: PosixCommandIdentity | None = None,
        sandbox_launcher: Callable[[ApprovalRequest], tuple[str, ...]] | None = None,
        permission_policy_id: str = "per-call-confirmation",
    ) -> None:
        self.approve = approve
        self.command_limit = command_limit
        self.command_identity = command_identity
        self.sandbox_launcher = sandbox_launcher
        self.permission_policy_id = permission_policy_id

    def execute(
        self, call: ToolCall, args: BaseModel, workspace: Workspace, *,
        repeated: Callable[[str, str, str | None], tuple[int, ...]],
        receipt: Callable[[ApprovalRequest, bool], None], test_runner: TestRunner | None = None,
    ) -> ToolResult:
        params = args.model_dump(mode="json")
        if call.name == "run_tests":
            if test_runner is None or not isinstance(args, RunTestsArgs):
                return _result(call, "test_runner_unavailable", "Structured tests require a fixed, approved profile.")
            return self._tests(call, args, workspace, receipt, test_runner)
        if call.name == "run_command":
            return self._command(call, params, workspace, receipt)
        return self._mutation(call, params, workspace, repeated, receipt)

    def _authorize(
        self, call: ToolCall, request: ApprovalRequest, record: Callable[[ApprovalRequest, bool], None],
    ) -> ToolResult | None:
        interrupted = False
        try:
            approved = self.approve(request) is True
        except KeyboardInterrupt:
            approved = False
            interrupted = True
        except Exception:
            approved = False
        # Persistence must succeed before an approved operation can start.
        record(request, approved)
        if not approved:
            command = request.action in ("run_command", "run_tests")
            return _result(
                call, "command_denied" if command else "permission_denied",
                ("Test preview denied by the configured permission policy. Check allowed visible targets and retry with an eligible test."
                 if request.action == "run_tests" else
                 ("Command" if command else "File change") + " confirmation was denied or unavailable."),
                interrupted=interrupted,
            )
        return None

    def _mutation(self, call, params, workspace, repeated, receipt) -> ToolResult:
        try:
            spelling = params["path"]
            path, old = _file(workspace, spelling)
            target = workspace.relative_path(path)
            text = None if old is None else old.decode("utf-8")
        except (OSError, ValueError, WorkspaceError):
            return _result(call, "tool_error", "Cannot preview this workspace file.")
        params["path"] = target
        before = digest(old)
        proposed = params.get("content")
        if call.name == "edit_file":
            match = params["old_text"]
            if text is not None:
                index = text.find(match)
                if index >= 0 and text.find(match, index + 1) < 0:
                    proposed = text[:index] + params["new_text"] + text[index + len(match):]
        diff = None if proposed is None else file_preview(target, text, proposed)
        patch = digest(diff.encode("utf-8")) if diff is not None else None
        strategy = strategy_fingerprint(call.name, params, patch)
        state = dict(kind="file", target=target, fingerprint=strategy, before=before, patch_sha256=patch)
        if matches := repeated(strategy, target, before):
            return _result(call, "repeated_strategy",
                           f"The same modification stalled at Session events {matches}. Re-read the target or change the patch.")
        if proposed is None:
            return _observed(_result(
                call, "tool_error", "The edit requires one exact occurrence of old_text. Re-read the target.",
            ), **state, after=before, stalled=True)
        content = proposed.encode("utf-8")
        after = digest(content)
        if old == content:
            return _observed(_result(call, "no_change", "The proposed modification leaves the file unchanged."),
                             **state, after=before, stalled=True)
        assert diff is not None
        if len(diff.encode("utf-8")) > MAX_PREVIEW_BYTES or len(content) > 256 * 1024:
            return _result(call, "preview_limit", "The complete change exceeds the approval preview limit.")
        request = ApprovalRequest(call.call_id, call.name, path, strategy, diff, before, after)
        if denial := self._authorize(call, request, receipt):
            return denial
        try:
            resolved, current = _file(workspace, spelling)
            if resolved != path or current != old:
                return _result(call, "approval_stale", "The approved path or file contents changed before execution.")
            resolved.parent.mkdir(parents=True, exist_ok=True)
            confirmed, current = _file(workspace, spelling)
            if confirmed != path or current != old:
                return _result(call, "approval_stale", "The approved path or file contents changed before writing.")
            path.write_bytes(content)
            actual = digest(path.read_bytes())
        except (OSError, ValueError, WorkspaceError):
            return _observed(ToolResult(
                call_id=call.call_id, status="error", output="The approved file change could not be confirmed.",
                details={"error_code": "tool_error", "execution_outcome": "unknown"},
            ), **state, uncertain=True)
        if actual != after:
            return _observed(ToolResult(
                call_id=call.call_id, status="error", output="The file changed during the approved operation.",
                details={"error_code": "tool_error", "execution_outcome": "unknown"},
            ), **state, after=actual, uncertain=True)
        return _observed(ToolResult(
            call_id=call.call_id, status="ok", output=f"{'Wrote' if call.name == 'write_file' else 'Edited'} {target}.",
            details={"path": target, "bytes_written": len(content)},
        ), **state, after=after, changed=True)

    def _command(self, call, params, workspace, receipt) -> ToolResult:
        argv = tuple(params["argv"])
        if not argv[0].strip() or any("\0" in arg for arg in argv):
            return _result(call, "invalid_arguments", "argv must contain an executable and no null characters.")
        if validation_command(argv) and not any(
            arg.startswith(("--junitxml", "--junit-xml")) for arg in argv[1:]
        ):
            with TemporaryDirectory(prefix="mca-validation-") as directory:
                report = Path(directory) / "pytest.xml"
                if self.command_identity is not None:
                    Path(directory).chmod(0o711)
                    report.touch(mode=0o600)
                    os.chown(report, self.command_identity.uid, self.command_identity.gid)
                return self._execute_command(call, params, workspace, receipt, (
                    *argv, f"--junitxml={report}",
                ), report)
        return self._execute_command(call, params, workspace, receipt, argv, None)

    def _tests(self, call, args, workspace, receipt, runner) -> ToolResult:
        try:
            argv, hashes = runner.prepare(args, workspace)
        except TestSelectionError as exc:
            return ToolResult(call_id=call.call_id, status="error", output=str(exc),
                              details={"error_code": exc.code, "rejection_code": exc.rejection,
                                       "execution_outcome": "not_started"})
        with TemporaryDirectory(prefix="mca-validation-") as directory:
            report = Path(directory) / "pytest.xml"
            if self.command_identity is not None:
                Path(directory).chmod(0o711)
                report.touch(mode=0o600)
                os.chown(report, self.command_identity.uid, self.command_identity.gid)
            return self._execute_command(call, {"cwd": ".", "timeout_seconds": args.timeout}, workspace, receipt,
                                         (*argv, f"--junitxml={report}"), report,
                                         verify_tests=lambda: runner.prepare(args, workspace) == (argv, hashes),
                                         test_inputs=hashes, max_output=args.max_output_chars,
                                         test_policy=runner.policy_fingerprint)

    def _execute_command(
        self, call, params, workspace, receipt, argv, report, *,
        verify_tests=None, test_inputs=None, max_output=None, test_policy=None,
    ) -> ToolResult:
        if not argv[0].strip() or any("\0" in arg for arg in argv):
            return _result(call, "invalid_arguments", "argv must contain an executable and no null characters.")
        requested = params["timeout_seconds"]
        if requested > self.command_limit:
            return _result(call, "command_timeout_limit", f"The command exceeds the {self.command_limit:g}s limit.")
        try:
            cwd = workspace.resolve_path(params["cwd"], expect="dir")
            directory = _identity(cwd)
        except (OSError, WorkspaceError):
            return _result(call, "tool_error", "Cannot resolve the command workspace directory.")
        # Capture executable identity when it can be resolved before launch. Do
        # not rewrite argv, which is both the approved and executed argument list.
        relative_program = Path(argv[0])
        executable_name = (
            shutil.which(argv[0]) if not relative_program.parent.parts else str(cwd / relative_program)
        )
        executable = Path(executable_name).resolve() if executable_name else None
        try:
            executable_id = _identity(executable) if executable is not None else None
        except OSError:
            return _result(call, "tool_error", "Cannot inspect the requested executable.")
        binding = {"cwd": str(cwd), "argv": argv, "timeout_seconds": requested,
                   "executable": str(executable) if executable else None, "test_inputs": test_inputs}
        preview_revision = None
        authority = (self.approve, self.sandbox_launcher, self.command_identity, self.command_limit, self.permission_policy_id)
        if test_inputs is not None:
            preview_revision = snapshot(workspace)
            if preview_revision is None:
                return _result(call, "test_revision_unavailable", "Cannot establish a bounded workspace revision for test approval.")
            effective_policy = strategy_fingerprint("run_tests_policy", {
                "profile": test_policy, "approval_policy": self.permission_policy_id,
                "command_limit": self.command_limit, "sandbox_launcher": self.sandbox_launcher is not None,
                "uid": self.command_identity.uid if self.command_identity else None,
                "gid": self.command_identity.gid if self.command_identity else None,
            })
            binding.update(workspace_revision=preview_revision.digest, test_policy=effective_policy,
                           max_output_chars=max_output, executable_identity=executable_id)
        request = ApprovalRequest(
            call.call_id, call.name, cwd, strategy_fingerprint(call.name, binding),
            argv=argv, timeout_seconds=requested, before=digest(str(test_inputs).encode()) if test_inputs else None,
            warning=command_warning(argv),
            workspace_revision=binding.get("workspace_revision"), test_files=tuple(sorted((test_inputs or {}).items())),
            test_policy=binding.get("test_policy"), max_output_chars=max_output,
        )
        if denial := self._authorize(call, request, receipt):
            return denial
        before = snapshot(workspace)
        try:
            if test_inputs is not None and (
                before != preview_revision
                or authority != (self.approve, self.sandbox_launcher, self.command_identity, self.command_limit, self.permission_policy_id)
            ):
                return _result(call, "approval_stale", "The workspace revision or permission policy changed after approval. Request a fresh preview.")
            if verify_tests is not None and not verify_tests():
                return _result(call, "approval_stale", "The test input changed after approval. Inspect it and request approval again.")
            if cwd.resolve(strict=True) != cwd or _identity(cwd) != directory:
                return _result(call, "approval_stale", "The approved command directory changed before launch.")
            if executable is not None and (
                not (name := (shutil.which(argv[0]) if not relative_program.parent.parts else str(cwd / relative_program)))
                or Path(name).resolve() != executable
                or _identity(executable) != executable_id
            ):
                return _result(call, "approval_stale", "The approved executable changed before launch.")
        except (OSError, RuntimeError, TestSelectionError):
            return _result(call, "approval_stale", "The approved command or test selection changed before launch.")
        prefix = self.sandbox_launcher(request) if self.sandbox_launcher is not None else ()
        if self.sandbox_launcher is not None and not prefix:
            return _result(call, "sandbox_unavailable", "The configured command sandbox is unavailable.")
        result = execute_command(
            argv, cwd, requested, call.call_id, lambda *_: True,
            identity=self.command_identity, launch_prefix=prefix, fixed_pytest=test_inputs is not None,
            capture_stream_bytes=MAX_STREAM_BYTES if max_output is None else (max_output - 164 - min(480, max_output // 4)) // 2,
        )
        if result.details.get("execution_outcome") == "not_started":
            return result
        after = snapshot(workspace)
        known = before is not None and after is not None
        changed_paths = [] if not known else sorted(
            name for name in before.files.keys() | after.files.keys() if before.files.get(name) != after.files.get(name)
        )
        uncertain = not known or result.details.get("execution_outcome") == "unknown"
        validation = validation_command(argv)
        count, passed, failed = 0, [], []
        if report is not None and validation:
            count, passed, failed = pytest_checks(report, workspace.relative_path(cwd))
        if test_inputs is not None:
            diagnostic = test_diagnostic(report)
            output = result.output
            summary = None
            # Only output crosses the model boundary. Keep bounded node information
            # available even when the useful assertion spans a truncated stream.
            if result.status != "ok":
                failures = diagnostic.get("failures", [])
                names = ", ".join(item.get("node_id") or item["node"] for item in failures[:3])
                summary = f"Test diagnosis: {names or diagnostic['status']}."[:min(480, max_output // 4)]
                room = max_output - len(summary) - 1
                if len(output) > room:
                    marker = "\n[bounded test output]\n"
                    half = (room - len(marker)) // 2
                    output = output[:half] + marker + output[-half:]
                output = output + "\n" + summary
            result = result.model_copy(update={"output": output, "details": {
                **result.details, "approved_argv": list(argv), "test_input_sha256": test_inputs,
                "test_diagnostic": diagnostic, "test_summary": summary, "approval_sha256": request.fingerprint,
                "approval_revision": request.workspace_revision, "permission_policy_sha256": request.test_policy,
            }})
        return _observed(
            result, kind="command", target=workspace.relative_path(cwd), fingerprint=request.fingerprint,
            before=before.digest if before else None, revision=after.digest if after else None,
            changed=bool(changed_paths), changed_paths=changed_paths[:32],
            uncertain=uncertain, validation_attempt=validation, tests_passed=count,
            passed_cases=passed, failed_cases=failed,
            verified=(validation and count > 0 and not uncertain and not changed_paths and result.status == "ok"
                      and not result.details.get("stdout_truncated") and not result.details.get("stderr_truncated")),
        )
