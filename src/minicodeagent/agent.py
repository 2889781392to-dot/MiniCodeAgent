"""Coordinate one synchronous model/tool turn."""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Protocol
from uuid import UUID, uuid4

from .chat_payload import encode_chat_payload
from .config import LoopLimits
from .context.archive import SessionArchive
from .context.budget import BudgetPolicy, ContextMeasurementSnapshot, SystemPromptParts, TokenEstimate, TokenEstimator
from .context.builder import ContextBuilder, ContextProjection
from .context.events import (
    AssistantMessagePayload,
    CompletionGateFeedbackPayload,
    HistoryError,
    ModelRequestStartedPayload,
    ModelRequestTrigger,
    SessionCreatedPayload,
    StagePlanSeed,
    StageContract,
    StageReplanPayload,
    HandoffEvidence,
    TaskMode,
    ToolApprovalPayload,
    ToolResultPayload,
    TurnFinishedPayload,
    UserMessagePayload,
    inspect_history,
)
from .context.manager import CompactionDiagnostic, ContextWindowManager
from .context.replay import SessionState
from .context.writer import EventWriteError, SessionEventWriter
from .execution.evidence import snapshot
from .execution.gate import INSTRUCTIONS, check_completion
from .execution.trajectory import same_failed_strategy, suggest_test
from .project_memory import ProjectMemoryError, load_project_memory
from .protocol import ChatRequest, ModelError, ModelReply, ToolResult, TurnOutcome
from .tools.registry import MAX_OUTPUT_CHARS, ToolRegistry
from .tools.permissions import ApprovalRequest
from .workspace import Workspace

SYSTEM_PROMPT = (
    "You are a coding agent in a local project. Inspect relevant files before editing, "
    "and use the tools to verify changes when possible. Commands require user approval. "
    "Use argv with a workspace cwd. Preserve unrelated files and changes. "
    "Report what you changed, what was actually tested, and any remaining issues."
)


class ModelClient(Protocol):
    def complete(self, request: ChatRequest) -> ModelReply: ...


@dataclass
class _Turn:
    id: UUID = field(default_factory=uuid4)
    model_attempts: int = 0
    tool_batches: int = 0
    retried_transient: bool = False
    retried_overflow: bool = False
    in_flight_call: UUID | None = None
    request_id: UUID | None = None
    task_mode: TaskMode | None = None
    gate_feedback: CompletionGateFeedbackPayload | None = None
    handoff: HandoffEvidence | None = None
    saved_stop: tuple[str, int] | None = None


class AgentLoop:
    _completion_check = staticmethod(check_completion)

    def __init__(
        self,
        client: ModelClient,
        registry: ToolRegistry,
        workspace: Workspace,
        writer: SessionEventWriter,
        builder: ContextBuilder,
        limits: LoopLimits,
        *,
        track_requests: bool = False,
        system_prompt: str = SYSTEM_PROMPT,
        environment_prompt: Callable[[], str] | None = None,
        token_estimator: TokenEstimator | None = None,
        budget_policy: BudgetPolicy | None = None,
        compact_context: bool = False,
        archive_root: Path | None = None,
        on_measurement: Callable[[ContextMeasurementSnapshot], None] | None = None,
        task_mode: TaskMode | None = None,
        stage_controller: bool = False,
        stage_contract: StageContract | None = None,
        stage_grader: Callable[[HandoffEvidence], Path] | None = None,
    ) -> None:
        self.client = client
        self.registry = registry
        self.workspace = workspace
        self.writer = writer
        self.builder = builder
        self.limits = limits
        self.track_requests = track_requests or task_mode == "edit" or archive_root is not None
        self.task_mode = task_mode
        if stage_contract is not None and (not stage_controller or task_mode != "edit"):
            raise ValueError("Stage contracts require a controlled edit turn.")
        self.stage_contract = stage_contract
        self.stage_grader = stage_grader
        self.stage_controller = stage_controller
        self.system_prompt = system_prompt
        self._environment_prompt = environment_prompt
        self._token_estimator = token_estimator if token_estimator is not None else TokenEstimator()
        self._budget_policy = budget_policy
        self._window_manager = None
        self._archive = None
        if archive_root is not None:
            archive_root = Path(archive_root).absolute()
            if not writer.holds_log_lease:
                raise ValueError("Archive-backed compaction requires the active Session JSONL write lease.")
            history = writer.history
            if not compact_context and not any(e.type == "compaction_committed" and e.payload.policy_version == 2
                                               for e in history):
                raise ValueError("Enable compaction to create a new archive-backed Session.")
            if archive_root.resolve().is_relative_to(workspace.root) or archive_root.resolve() != archive_root:
                raise ValueError("The archive must be in a trusted directory outside the workspace.")
            self._archive = SessionArchive(archive_root, writer.session_id)
            self._archive.check_summary_receipts()
            if not history or history[0].type != "session_created":
                raise ValueError("Archived context requires a bound Session.")
            metadata = history[0].payload
            if metadata.parent_session_id is not None:
                # Fork copied the raw facts, with new event IDs. Publish originals
                # in the child's namespace without reading the parent's store.
                for event in history[:metadata.parent_through_seq]:
                    if event.type == "compaction_committed" and event.payload.policy_version == 2:
                        self._archive.persist(history[:event.payload.base_seq], event.payload)
            registry.register(self._archive.definition(lambda: writer.history))
        elif compact_context and any(event.type == "compaction_committed" and event.payload.policy_version == 2
                                     for event in writer.history):
            raise ValueError("Resume archive-backed compaction with its Session archive enabled.")
        if compact_context:
            if budget_policy is None:
                raise ValueError("Context compaction requires an explicit budget policy.")
            payload_encoder = getattr(type(client), "request_payload", None)
            encode = client.request_payload if payload_encoder is not None else encode_chat_payload
            summarizer = client.summarize if getattr(type(client), "summarize", None) is not None else None
            encode_summary = client.summary_payload if getattr(type(client), "summary_payload", None) is not None else None
            self._window_manager = ContextWindowManager(
                builder, self._token_estimator, budget_policy, encode=encode, enable_checkpoint=True,
                summarizer=summarizer, encode_summary=encode_summary, archive_mode=self._archive is not None,
                summary_journal=self._archive,
            )
        self._on_measurement = on_measurement
        self._measurements: list[ContextMeasurementSnapshot] = []

    @property
    def measurements(self) -> tuple[ContextMeasurementSnapshot, ...]:
        """Local observations for the most recent run_turn or continue_turn."""
        return tuple(self._measurements)

    def _stage_policy(self, mode):
        if self.stage_controller and mode == "edit":
            return "v2.5" if self.stage_contract is not None else "v2.4"
        return None

    def run_turn(self, content: str) -> TurnOutcome:
        self._measurements.clear()
        turn = _Turn(task_mode=self.task_mode)
        if not content.strip():
            return TurnOutcome(turn_id=turn.id, status="failed", reason="empty_input")
        return self._run(turn, trigger="initial", content=content)

    def continue_turn(self, state: SessionState) -> TurnOutcome:
        self._measurements.clear()
        if state.session_id != self.writer.session_id or state.history != self.writer.history:
            raise HistoryError("Continuation requires the current session history.")
        current = state.current_turn
        if current is None or current.finished is not None:
            raise HistoryError("There is no open turn to continue.")
        user = state.history[current.user_seq - 1].payload
        if user.stage_contract != self.stage_contract or user.stage_policy != self._stage_policy(current.task_mode):
            raise HistoryError("Continue the turn with its original stage controller policy.")
        if current.pending_calls:
            raise HistoryError("Settle pending calls before continuing the turn.")
        if not self.track_requests or current.latest_request is None:
            raise HistoryError("Request attempt history is unavailable. Start a new turn.")
        reply = current.latest_reply.payload if current.latest_reply is not None else None
        if self._archive is not None and (reply is None or reply.request_id != current.latest_request.request_id):
            raise HistoryError("The registered request has no confirmed response. Reconcile its upstream ledger before continuation.")
        saved_stop = None
        trigger: ModelRequestTrigger = "gate_followup" if current.gate_pending else "resume"
        if (
            isinstance(reply, AssistantMessagePayload)
            and reply.request_id == current.latest_request.request_id
            and not reply.tool_calls
        ):
            if current.task_mode != "edit" or reply.finish_reason != "stop" or not reply.content.strip():
                raise HistoryError("The latest reply must be finalized before continuing.")
            if not current.gate_pending:
                assert current.latest_reply is not None
                saved_stop = (reply.content, current.latest_reply.seq)
        turn = _Turn(
            id=current.turn_id, model_attempts=current.model_attempts,
            tool_batches=current.tool_batches, retried_transient=current.retried_transient,
            retried_overflow=current.retried_overflow,
            task_mode=current.task_mode, gate_feedback=current.gate_feedback, saved_stop=saved_stop,
        )
        return self._run(turn, trigger=trigger)

    def _run(self, turn: _Turn, *, trigger: ModelRequestTrigger, content: str | None = None) -> TurnOutcome:
        try:
            try:
                system_parts = (
                    self._request_system_prompt()
                    if turn.model_attempts < self.limits.max_provider_calls else SystemPromptParts(self.system_prompt)
                )
                if content is not None:
                    revision = snapshot(self.workspace) if turn.task_mode == "edit" else None
                    controlled = self.stage_controller and turn.task_mode == "edit"
                    self.writer.append("user_message", UserMessagePayload(
                        turn_id=turn.id, content=content, task_mode=turn.task_mode,
                        workspace_revision=revision.digest if revision is not None else None,
                        stage_policy=self._stage_policy(turn.task_mode), stage_contract=self.stage_contract,
                        stage_plan_seed=StagePlanSeed.from_task(content) if controlled else None,
                    ))
                outcome = None
                if turn.saved_stop is not None:
                    outcome = self._gate_completion(turn, *turn.saved_stop)
                    trigger = "gate_followup"
                if outcome is None:
                    outcome = self._drive(turn, trigger, system_parts)
            except KeyboardInterrupt:
                active, pending = inspect_history(self.writer.history)
                if active == turn.id:
                    for call in pending:
                        started = call.call_id == turn.in_flight_call
                        self.writer.append("tool_result", ToolResultPayload(
                            turn_id=turn.id,
                            call_id=call.call_id,
                            status="interrupted",
                            output="Interrupted. The execution result is unknown." if started
                            else "Skipped because the turn was interrupted before dispatch.",
                            details={"execution_outcome": "unknown" if started else "not_started"},
                        ))
                outcome = TurnOutcome(turn_id=turn.id, status="interrupted", reason="interrupted")
            except HistoryError as exc:
                outcome = TurnOutcome(turn_id=turn.id, status="failed", reason="context_error", content=str(exc))

            if any(
                isinstance(event.payload, UserMessagePayload) and event.payload.turn_id == turn.id
                for event in self.writer.history
            ):
                outcome = self._finish_turn(outcome, turn.handoff)
            return outcome
        except ProjectMemoryError as exc:
            return TurnOutcome(turn_id=turn.id, status="failed", reason="project_memory_error", content=str(exc))
        except EventWriteError as exc:
            # Do not dispatch further work, or claim the turn was committed.
            return TurnOutcome(turn_id=turn.id, status="failed", reason="writer_error", content=str(exc))

    def _request_system_prompt(self) -> SystemPromptParts:
        history = self.writer.history
        metadata = history[0].payload if history else None
        project_memory = ""
        if not isinstance(metadata, SessionCreatedPayload) or Path(metadata.workspace) == self.workspace.root:
            background = load_project_memory(self.workspace)
            if background is not None:
                project_memory = (
                    "\n\n[Project background from Workspace AGENTS.md]\n"
                    f"{background}\n"
                    "[End project background]"
                )
        runtime_context = "\n\n" + self._environment_prompt() if self._environment_prompt is not None else ""
        return SystemPromptParts(self.system_prompt, project_memory, runtime_context)

    def _drive(self, turn: _Turn, trigger: ModelRequestTrigger, system_parts: SystemPromptParts) -> TurnOutcome:
        while True:
            if self.stage_contract is not None:
                from .execution.stage import handoff_evidence
                proof = handoff_evidence(self.writer.history, self.workspace, self.stage_contract)
                if proof is not None:
                    outcome = self._handoff(turn, proof)
                    if outcome is not None:
                        return outcome
            if turn.model_attempts >= self.limits.max_provider_calls:
                break
            history = self.writer.history
            request_parts = system_parts
            if turn.gate_feedback is not None:
                feedback = turn.gate_feedback
                request_parts = SystemPromptParts(
                    system_parts.system_prompt,
                    system_parts.project_memory,
                    system_parts.runtime_context + f"\n\n[Completion gate, assistant seq {feedback.assistant_seq}] "
                    + INSTRUCTIONS[feedback.reason],
                )
            if self.stage_controller and turn.task_mode == "edit":
                from .execution.stage import guidance
                feedback_text = guidance(self.writer, self.limits.max_tool_batches - turn.tool_batches)
                request_parts = replace(request_parts, runtime_context=request_parts.runtime_context + "\n[Stage controller]" + feedback_text)
                history = self.writer.history
            projection = self.builder.project(history, request_parts.text)
            with self.registry.fixed_bindings():
                tools = self.registry.definitions()
                comparison = None
                if self._window_manager is None:
                    request = ChatRequest(messages=projection.messages, tools=tools)
                else:
                    prepared = self._window_manager.prepare(history, projection, request_parts, tools)
                    comparison = prepared.diagnostic
                    if not comparison.can_send:
                        assert self._budget_policy is not None
                        return TurnOutcome(
                            turn_id=turn.id, status="limited", reason="context_budget",
                            content=(
                                f"Context budget [{comparison.status}]. "
                                f"Original estimate {comparison.original_tokens}, "
                                f"candidate estimate {comparison.candidate_tokens}, "
                                f"input capacity {self._budget_policy.input_capacity}."
                            ),
                        )
                    if prepared.compaction is not None:
                        self._commit_compaction(history, prepared.compaction)
                    request, projection = prepared.request, prepared.projection
                try:
                    reply, projection = self._request_with_overflow_recovery(
                        turn, request, projection, trigger, request_parts, comparison,
                    )
                except ModelError as exc:
                    return TurnOutcome(turn_id=turn.id, status="failed", reason=exc.kind, content=str(exc))

                if reply.finish_reason == "length":
                    seq = self._save_reply(turn, reply, projection)
                    return TurnOutcome(turn_id=turn.id, status="limited", reason="output_length",
                                       content=reply.content, assistant_seq=seq)
                if reply.finish_reason == "content_filter":
                    return TurnOutcome(turn_id=turn.id, status="failed", reason="content_filter")

                if reply.tool_calls or reply.finish_reason == "tool_calls":
                    reason = self._batch_rejection(turn, reply, projection)
                    if reason == "protocol_error":
                        return TurnOutcome(
                            turn_id=turn.id, status="failed", reason=reason,
                            content="The model returned an incomplete or ambiguous tool batch.",
                        )
                    if reason is not None:
                        seq = self._save_reply(turn, reply, projection, rejected=True)
                        return TurnOutcome(turn_id=turn.id, status="limited", reason=reason,
                                           content=reply.content, assistant_seq=seq)

                    self._save_reply(turn, reply, projection, accept=True)
                    turn.tool_batches += 1
                    for call in reply.tool_calls:
                        turn.in_flight_call = call.call_id
                        result = self._stage_tool(
                            call, turn.task_mode,
                            repeated=lambda *key: same_failed_strategy(self.writer.history, *key),
                            receipt=lambda approval, allowed: self._record_approval(turn, approval, allowed),
                        )
                        if (turn.task_mode == "edit" and not self.stage_controller
                                and call.name == "read_file" and call is reply.tool_calls[-1]):
                            result = self._test_reminder(turn, result)
                        self.writer.append("tool_result", ToolResultPayload(
                            turn_id=turn.id, **result.model_dump(mode="python"),
                        ))
                        turn.in_flight_call = None
                        if result.status == "interrupted":
                            raise KeyboardInterrupt
                    trigger = "after_tools"
                    continue

                seq = self._save_reply(turn, reply, projection)
                completed = reply.finish_reason == "stop" and bool(reply.content.strip())
                if completed and turn.task_mode == "edit":
                    outcome = self._gate_completion(turn, reply.content, seq)
                    if outcome is None:
                        trigger = "gate_followup"
                        continue
                    return outcome
                return TurnOutcome(
                    turn_id=turn.id, status="completed" if completed else "failed",
                    reason="model_stop" if completed else "unexpected_finish_reason",
                    content=reply.content, assistant_seq=seq,
                )

        return TurnOutcome(turn_id=turn.id, status="limited", reason="provider_call_limit")

    def _test_reminder(self, turn: _Turn, result: ToolResult) -> ToolResult:
        # The next test needs a second request to consume its result.
        remaining = min(self.limits.max_tool_batches - turn.tool_batches,
                        self.limits.max_provider_calls - turn.model_attempts - 1)
        if not suggest_test(self.writer.history, turn.id, result, remaining):
            return result
        note = (f"\n[Already covered on this revision. Remaining tool batches: {remaining}. "
                "A test file was edited. Request the relevant test now if permitted. "
                "Compare failures with the public contract before changing assertions.]")
        if len(result.output) + len(note) > MAX_OUTPUT_CHARS:
            return result
        return result.model_copy(update={"output": result.output + note,
                                         "details": {**result.details, "test_reminder": True}})

    def _stage_tool(self, call, task_mode, **options):
        if self.stage_contract is not None:
            from .execution.stage import handoff_evidence
            if handoff_evidence(self.writer.history, self.workspace, self.stage_contract):
                return ToolResult(call_id=call.call_id, status="error",
                                  output="Stage ready for independent grading. Call skipped before dispatch.",
                                  details={"execution_outcome": "not_started", "error_code": "stage_ready"})
        return self._execute_tool(call, task_mode, **options)

    def _handoff(self, turn, proof):
        from .execution.stage import checked_grade, stage_state
        if self.stage_grader is not None:
            status, digest, revision = checked_grade(self.stage_grader(proof), self.workspace)
            if revision != proof.workspace_revision:
                raise HistoryError("Independent grader received a different workspace revision.")
            if status == "business_failed" and stage_state(self.writer.history)["repair_attempts"] < 2:
                last = self.writer.history[-1]
                self.writer.append("stage_replan", StageReplanPayload(turn_id=turn.id, reason="independent_failure",
                                   source_seq=last.seq, grade_sha256=digest, rejected_revision=revision))
                return None
        turn.handoff = proof
        return TurnOutcome(turn_id=turn.id, status="completed", reason="stage_handoff_ready")

    def _execute_tool(self, call, task_mode, **options):
        if self.stage_controller and task_mode == "edit":
            from .execution.stage import execute
            return execute(self.registry, self.workspace, self.writer, call, **options)
        return self.registry.execute(call, self.workspace, **options)

    def _record_approval(self, turn: _Turn, approval: ApprovalRequest, allowed: bool) -> None:
        self.writer.append("tool_approval_decided", ToolApprovalPayload(
            turn_id=turn.id, call_id=approval.call_id, action=approval.action, target=str(approval.target),
            fingerprint=approval.fingerprint, approved=allowed, before=approval.before,
            after=approval.after, argv=approval.argv, timeout_seconds=approval.timeout_seconds,
            workspace_revision=approval.workspace_revision, test_files=approval.test_files,
            test_policy=approval.test_policy, max_output_chars=approval.max_output_chars,
        ))

    def _gate_completion(self, turn: _Turn, content: str, seq: int) -> TurnOutcome | None:
        problem, reason = self._completion_check(self.writer.history, turn.id, self.workspace)
        if self.stage_controller:
            from .execution.stage import stage_state
            state = stage_state(self.writer.history)
            if self.stage_contract is not None and problem is None:
                problem, reason = "missing_stage_change", "completion_unverified"
            if not state["plan_seq"]:
                problem, reason = "missing_stage_plan", "completion_unverified"
            elif not state["effective_files"]:
                problem, reason = "missing_stage_change", "completion_unverified"
        if problem is None:
            return TurnOutcome(turn_id=turn.id, status="completed", reason=reason, content=content, assistant_seq=seq)
        if turn.gate_feedback is None and turn.model_attempts < self.limits.max_provider_calls:
            feedback = CompletionGateFeedbackPayload(turn_id=turn.id, assistant_seq=seq, reason=problem)
            self.writer.append("completion_gate_feedback", feedback)
            turn.gate_feedback = feedback
            return None
        return TurnOutcome(
            turn_id=turn.id, status="limited", reason=reason, content=INSTRUCTIONS[problem], assistant_seq=seq,
        )

    def _request_with_overflow_recovery(
        self, turn: _Turn, request: ChatRequest, projection: ContextProjection,
        trigger: ModelRequestTrigger, system_parts: SystemPromptParts, comparison: CompactionDiagnostic | None,
    ) -> tuple[ModelReply, ContextProjection]:
        try:
            return self._request(turn, request, trigger, system_parts, comparison), projection
        except ModelError as exc:
            if exc.kind != "context_length" or self._window_manager is None or turn.retried_overflow:
                raise

        if turn.model_attempts >= self.limits.max_provider_calls:
            raise ModelError("context_length", "The provider rejected the context length. No main attempts remain.")
        observation = self._measurements[-1] if self._measurements else None
        if observation is None or observation.request_id != turn.request_id or (
            rejected_tokens := observation.estimate.estimated_input_tokens
        ) is None:
            raise ModelError("context_length", "The rejected request could not be measured for safe recovery.")

        prepared = self._window_manager.prepare(
            self.writer.history, projection, system_parts, request.tools, rejected_tokens=rejected_tokens,
        )
        if not prepared.diagnostic.can_send or prepared.compaction is None:
            raise ModelError(
                "context_length", f"No strictly smaller context fits after provider rejection "
                f"[{prepared.diagnostic.status}; rejected estimate {rejected_tokens}].",
            )
        self._commit_compaction(self.writer.history, prepared.compaction)
        turn.retried_overflow = True
        reply = self._request(turn, prepared.request, "retry_overflow", system_parts, prepared.diagnostic)
        return reply, prepared.projection

    def _commit_compaction(self, history, payload):
        if self._archive is not None:
            try:
                self._archive.persist(history, payload)
            except (OSError, ValueError, KeyError) as exc:
                raise EventWriteError("Could not persist and verify the Session archive before compaction.") from exc
        self.writer.append("compaction_committed", payload)

    def _request(
        self, turn: _Turn, request: ChatRequest, trigger: ModelRequestTrigger, system_parts: SystemPromptParts,
        comparison: CompactionDiagnostic | None,
    ) -> ModelReply:
        while True:
            start = ModelRequestStartedPayload(
                turn_id=turn.id, request_id=uuid4(), attempt=turn.model_attempts + 1, trigger=trigger,
            )
            if self.track_requests:
                self.writer.append("model_request_started", start)
            turn.request_id = start.request_id
            turn.model_attempts = start.attempt
            try:
                return self._complete(request, system_parts, start, comparison)
            except ModelError as exc:
                if (trigger == "retry_overflow" or not exc.retryable or turn.retried_transient
                        or (self._archive is not None and exc.kind in {"timeout", "connection"})
                        or turn.model_attempts >= self.limits.max_provider_calls):
                    raise
                turn.retried_transient = True
                trigger = "retry_transient"

    def _complete(
        self, request: ChatRequest, system_parts: SystemPromptParts, start: ModelRequestStartedPayload,
        comparison: CompactionDiagnostic | None,
    ) -> ModelReply:
        snapshot = None
        reply = None
        failure = None

        def measure(payload: dict | None = None) -> None:
            nonlocal snapshot
            try:
                estimate = self._token_estimator.estimate(request, system_parts=system_parts, payload=payload)
            except Exception:
                estimate = TokenEstimator.unavailable(request, "Tokenizer could not measure this request.")
            if not isinstance(estimate, TokenEstimate):
                estimate = TokenEstimator.unavailable(request, "Tokenizer returned an invalid measurement.")
            snapshot = ContextMeasurementSnapshot(
                request_id=start.request_id, turn_id=start.turn_id, attempt=start.attempt, trigger=start.trigger,
                estimate=estimate, budget_policy=self._budget_policy,
                dispatch_boundary="model_client" if payload is None else "sdk_create",
                compaction=comparison,
            )

        try:
            # The optional adapter method supplies the very same payload used for SDK dispatch.
            complete_with_payload = getattr(type(self.client), "complete_with_payload", None)
            if complete_with_payload is None:
                measure()
                response = self.client.complete(request)
            else:
                response = complete_with_payload(self.client, request, measure)
            if isinstance(response, ModelReply):
                # Pydantic copies and nested model instances can bypass validation.
                try:
                    reply = ModelReply.model_validate(response.model_dump(warnings=False))
                except ValueError:
                    pass
                else:
                    return reply
            raise ModelError("protocol_error", "The model client returned an invalid reply.")
        except ModelError as exc:
            failure = exc.kind
            raise
        except KeyboardInterrupt:
            failure = "interrupted"
            raise
        except Exception:
            failure = "client_error"
            raise
        finally:
            if snapshot is not None:
                observation = replace(
                    snapshot,
                    actual_usage=reply.usage if reply is not None else None,
                    prompt_tokens_details=reply.prompt_tokens_details if reply is not None else None,
                    failure_kind=failure,
                )
                self._measurements.append(observation)
                if self._on_measurement is not None:
                    try:
                        self._on_measurement(observation)
                    except Exception:
                        # An observer does not participate in request or event settlement.
                        pass

    def _finish_turn(self, outcome: TurnOutcome, handoff=None) -> TurnOutcome:
        payload = TurnFinishedPayload(
            turn_id=outcome.turn_id, status=outcome.status, reason=outcome.reason,
            assistant_seq=outcome.assistant_seq, handoff=handoff,
        )
        try:
            self.writer.append("turn_finished", payload)
        except KeyboardInterrupt:
            active, _ = inspect_history(self.writer.history)
            if active == outcome.turn_id:
                # No terminal event was committed. Close the turn once as interrupted.
                self.writer.append("turn_finished", payload.model_copy(update={
                    "status": "interrupted", "reason": "interrupted",
                }))
                return TurnOutcome(
                    turn_id=outcome.turn_id, status="interrupted", reason="interrupted",
                    assistant_seq=outcome.assistant_seq,
                )
        return outcome

    def _batch_rejection(
        self, turn: _Turn, reply: ModelReply, projection: ContextProjection,
    ) -> str | None:
        calls = reply.tool_calls
        local_ids = {call.call_id for call in calls}
        provider_ids = {call.provider_call_id for call in calls}
        if (
            reply.finish_reason != "tool_calls" or not calls or len(local_ids) != len(calls)
            or len(provider_ids) != len(calls) or local_ids.intersection(projection.consumed_call_ids)
        ):
            return "protocol_error"
        if len(calls) > self.limits.max_calls_per_batch:
            return "tool_batch_size_limit"
        if turn.tool_batches >= self.limits.max_tool_batches:
            return "tool_batch_limit"
        if turn.model_attempts >= self.limits.max_provider_calls:
            return "provider_call_limit"
        return None

    def _save_reply(
        self, turn: _Turn, reply: ModelReply, projection: ContextProjection,
        *, accept: bool = False, rejected: bool = False,
    ) -> int:
        assert turn.request_id is not None
        event = self.writer.append("assistant_message", AssistantMessagePayload(
            turn_id=turn.id,
            request_id=turn.request_id,
            content=reply.content,
            finish_reason=reply.finish_reason,
            usage=reply.usage,
            tool_calls=reply.tool_calls if accept else (),
            rejected_tool_calls=reply.tool_calls if rejected else (),
            consumed_call_ids=(projection.consumed_call_ids if self._archive is None
                               or reply.finish_reason in {"stop", "tool_calls", "length"} else ()),
        ))
        bind = getattr(type(self.client), "bind_reply", None)
        if bind is not None:
            bind(self.client, turn.request_id)
        return event.seq
