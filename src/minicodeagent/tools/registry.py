"""Bind public tool specifications to validated local handlers."""

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from uuid import UUID

from pydantic import BaseModel, ValidationError

from ..context.events import ConversationHistory
from ..execution.stage import current_stage
from ..protocol import ToolCall, ToolResult, ToolSpec, parse_tool_arguments
from ..workspace import Workspace, WorkspaceError
from .permissions import ApprovalRequest
from .runtime import RuntimeTools
from .testing import RunTestsArgs, TestRunner

MAX_OUTPUT_CHARS = 20_000
MAX_DETAILS_BYTES = 128 * 1024


class ToolFailure(ValueError):
    """A controlled tool diagnostic that can be returned to the model."""


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[BaseModel, Workspace, UUID], ToolResult]


class ToolRegistry:
    def __init__(self, runtime: RuntimeTools | None = None, *, include_previous_public_failure: bool = True) -> None:
        self._tools: dict[str, tuple[ToolDefinition, ToolSpec]] = {}
        self._in_use = False
        self._runtime = runtime
        self._include_previous_public_failure = include_previous_public_failure
        self._test_runner: TestRunner | None = None
        self._admit: Callable[[ToolCall], str | None] | None = None
        self._observation_history: Callable[[], ConversationHistory] | None = None

    def track_source_observations(self, history: Callable[[], ConversationHistory]) -> None:
        if self._in_use or self._observation_history is not None:
            raise RuntimeError("Source observation history is fixed while a request is in use.")
        self._observation_history = history

    def set_admission(self, admit: Callable[[ToolCall], str | None]) -> None:
        if self._in_use or self._admit is not None:
            raise RuntimeError("Tool admission is fixed while a request is in use.")
        self._admit = admit

    def configure_test_runner(self, runner: TestRunner) -> None:
        if self._runtime is None or self._in_use or self._test_runner is not None:
            raise RuntimeError("Recorded command approval and a fixed test runner are required.")
        self._test_runner = runner

    def public_test_targets(self, workspace: Workspace) -> list[str]:
        return self._test_runner.public_targets(workspace) if self._test_runner is not None else []

    def _previous_public_failure(self, workspace: Workspace) -> dict | None:
        """Offer a diagnostic from this stage without granting approval or verification."""
        if not self._include_previous_public_failure or self._observation_history is None or self._test_runner is None:
            return None
        events = current_stage(self._observation_history())
        approvals = {e.payload.call_id: e.payload for e in events if e.type == "tool_approval_decided"
                     and e.payload.action == "run_tests" and e.payload.approved}
        for event in reversed(events):
            if event.type != "tool_result" or event.payload.status != "error":
                continue
            details = event.payload.details
            approval = approvals.get(event.payload.call_id)
            evidence = details.get("execution_evidence", {})
            diagnostic = details.get("test_diagnostic", {})
            if (approval is None or not approval.workspace_revision or details.get("exit_code") != 1
                    or details.get("approval_sha256") != approval.fingerprint
                    or details.get("approval_revision") != approval.workspace_revision
                    or not evidence.get("validation_attempt") or evidence.get("uncertain")
                    or evidence.get("revision") != approval.workspace_revision
                    or diagnostic.get("status") != "observed"):
                continue
            tested_files = dict(approval.test_files)
            for failure in diagnostic.get("failures", ()):
                node = failure.get("node_id")
                if not isinstance(node, str):
                    continue
                path = node.partition("::")[0]
                if path not in tested_files:
                    continue
                try:
                    _, hashes = self._test_runner.prepare(RunTestsArgs(node_ids=[node]), workspace)
                except (OSError, ValueError):
                    continue
                # Keep the hint bound to the same public test file contents.
                if hashes[path] == tested_files[path]:
                    return {"node_id": node, "tested_revision": approval.workspace_revision, "result_seq": event.seq}
        return None

    def register(self, definition: ToolDefinition) -> None:
        if self._in_use:
            raise RuntimeError("Tool bindings are in use by a model request.")
        if definition.name in self._tools:
            raise ValueError(f"Tool already registered: {definition.name}")
        spec = ToolSpec(
            name=definition.name,
            description=definition.description,
            parameters=definition.args_model.model_json_schema(),
        )
        self._tools[definition.name] = (definition, spec)

    def definitions(self) -> tuple[ToolSpec, ...]:
        return tuple(spec.model_copy(deep=True) for _, spec in self._tools.values())

    @contextmanager
    def fixed_bindings(self) -> Iterator[None]:
        if self._in_use:
            raise RuntimeError("Tool bindings are already in use.")
        self._in_use = True
        try:
            yield
        finally:
            self._in_use = False

    def execute(
        self, call: ToolCall, workspace: Workspace, *,
        repeated: Callable[[str, str, str | None], tuple[int, ...]] | None = None,
        receipt: Callable[[ApprovalRequest, bool], None] | None = None,
    ) -> ToolResult:
        result = self._execute(call, workspace, repeated=repeated, receipt=receipt)
        if (call.name != "run_tests" or self._test_runner is None
                or result.details.get("execution_outcome") != "not_started"):
            return result

        # The model receives output, while Session stores typed details as well.
        code = result.details.get("rejection_code") or result.details.get("error_code", "test_not_started")
        try:
            params = parse_tool_arguments(call.arguments_raw)
        except (ValueError, RecursionError, OverflowError):
            params = {}
        requested = []
        for field in ("targets", "node_ids"):
            values = params.get(field, [])
            if isinstance(values, list):
                requested.extend(v[:120] for v in values[:8] if isinstance(v, str))
            elif isinstance(values, str):
                requested.append(values[:120])
        allowed = self.public_test_targets(workspace)
        if code == "approval_stale":
            advice = "Inspect the current revision and request a fresh recorded preview."
        elif code in {"command_denied", "permission_denied"}:
            advice = "Respect the approval decision. Use an eligible public target with recorded approval."
        elif code == "tool_allowance":
            advice = "Stop issuing test calls for this stage once its allowance is exhausted."
        elif allowed:
            advice = "Retry run_tests with a relevant file from allowed_targets in targets, or its exact node in node_ids."
        else:
            advice = "Inspect the workspace and the runner's public test profile before requesting another test."
        recovery = {
            "rejection_code": code, "rejection_reason": result.output[:400],
            "requested_target": requested[:8], "allowed_targets": allowed, "next_action_hint": advice,
            "schema_error": code in {"invalid_arguments", "unsupported_test_option", "invalid_test_node",
                                     "selector_field_mismatch", "invalid_test_timeout", "empty_selection", "test_selection_count"},
        }
        previous = result.details.get("previous_public_failure")
        if result.details.get("error_code") in {
            "test_target_not_allowed", "invalid_test_node", "test_input_unavailable", "test_selection_count",
        }:
            previous = self._previous_public_failure(workspace)
        if previous is not None:
            recovery["previous_public_failure"] = previous
        return result.model_copy(update={
            "output": recovery["rejection_reason"] + "\nRecovery: " + json.dumps(recovery),
            "details": {**result.details, **recovery},
        })

    def _execute(
        self, call: ToolCall, workspace: Workspace, *,
        repeated: Callable[[str, str, str | None], tuple[int, ...]] | None = None,
        receipt: Callable[[ApprovalRequest, bool], None] | None = None,
    ) -> ToolResult:
        if self._admit is not None and (reason := self._admit(call)):
            return self._error(call, "tool_allowance", reason)
        binding = self._tools.get(call.name)
        if binding is None:
            return self._error(call, "unknown_tool", f"Unknown tool: {call.name[:100]}")

        tool, spec = binding
        try:
            parsed = parse_tool_arguments(call.arguments_raw)
            # Tool arguments are objects. Reject unknown names even if a supplied
            # Pydantic model accepts extra fields by default.
            properties = spec.parameters.get("properties", {})
            if isinstance(properties, dict) and parsed.keys() - properties.keys():
                return self._error(call, "invalid_arguments", "Unexpected tool argument fields.",
                                   rejection="unsupported_test_option" if call.name == "run_tests" else None)
            arguments = tool.args_model.model_validate(parsed, strict=True)
        except ValidationError as exc:
            # Input values are omitted. Field names and messages suffice for repair.
            problems = []
            errors = exc.errors(include_input=False, include_url=False)
            for error in errors[:5]:
                field = ".".join(map(str, error["loc"]))[:100] or "arguments"
                problems.append(f"{field}: {error['msg']}")
            bad_timeout = call.name == "run_tests" and any(e["loc"] == ("timeout",) for e in errors)
            result = self._error(call, "invalid_arguments", "Invalid arguments: " + "; ".join(problems),
                                 rejection="invalid_test_timeout" if bad_timeout else None)
            if call.name == "run_tests" and all(e["loc"][:1] in {("targets",), ("node_ids",)} for e in errors):
                previous = self._previous_public_failure(workspace)
                if previous is not None:
                    return result.model_copy(update={"details": {**result.details, "previous_public_failure": previous}})
            return result
        except (ValueError, RecursionError, OverflowError):
            return self._error(call, "invalid_arguments", "Arguments must be a valid JSON object.")

        if self._runtime is not None and call.name in {"write_file", "edit_file", "run_command", "run_tests"}:
            if receipt is None:
                return self._error(call, "permission_denied", "A recorded approval channel is required.")
            result = self._runtime.execute(call, arguments, workspace,
                                           repeated=repeated or (lambda *_: ()), receipt=receipt,
                                           test_runner=self._test_runner)
        else:
            try:
                result = tool.handler(arguments, workspace, call.call_id)
            except (WorkspaceError, ToolFailure) as exc:
                return self._error(call, "tool_error", str(exc))
            except Exception:
                return self._error(call, "tool_error", "Tool execution failed or returned invalid result details.")
        try:
            if self._observation_history is not None and call.name == "read_file" and result.status == "ok":
                current = result.details.get("source_observation")
                if current:
                    previous = next((e for e in reversed(self._observation_history())
                                     if e.type == "tool_result" and e.payload.status == "ok"
                                     and e.payload.details.get("source_observation") == current), None)
                    if previous:
                        result = result.model_copy(update={
                            "output": result.output + f"\n[Same file revision and range observed at Session seq {previous.seq}.]",
                            "details": {**result.details, "duplicate_source_seq": previous.seq},
                        })
            if not isinstance(result, ToolResult) or result.call_id != call.call_id:
                raise ToolFailure("Tool returned an invalid result or a mismatched call ID.")
            result = ToolResult.model_validate(result.model_dump(mode="python", warnings=False), strict=True)
            if len(result.output) > MAX_OUTPUT_CHARS:
                marker = "\n[tool output truncated]\n"
                keep = (MAX_OUTPUT_CHARS - len(marker)) // 2
                result = result.model_copy(update={
                    "output": result.output[:keep] + marker + result.output[-keep:],
                    "details": {**result.details, "output_truncated": True},
                })
            if len(json.dumps(result.details, allow_nan=False)) > MAX_DETAILS_BYTES:
                raise ToolFailure("Tool returned oversized result details.")
        except (WorkspaceError, ToolFailure) as exc:
            return self._error(call, "tool_error", str(exc))
        except Exception:
            return self._error(call, "tool_error", "Tool execution failed or returned invalid result details.")

        return result

    @staticmethod
    def _error(call: ToolCall, code: str, message: str, *, rejection: str | None = None) -> ToolResult:
        details = {"error_code": code}
        if call.name == "run_tests" and code in {"tool_allowance", "unknown_tool", "invalid_arguments", "permission_denied"}:
            details["execution_outcome"] = "not_started"
            if rejection:
                details["rejection_code"] = rejection
        return ToolResult(
            call_id=call.call_id,
            status="error",
            output=message[:MAX_OUTPUT_CHARS],
            details=details,
        )
