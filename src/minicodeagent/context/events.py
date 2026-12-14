"""Events and the rules for accepting and closing tool transactions."""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
import ntpath
from pathlib import PurePosixPath, PureWindowsPath
import posixpath
from typing import Annotated, Literal, NamedTuple
from uuid import UUID

from pydantic import Field, field_validator, model_validator

from ..protocol import ProtocolModel, TokenUsage, ToolCall, ToolResult, TurnStatus
from .compression import l1, l2, l3, l4, lifecycle

EventType = Literal[
    "session_created", "user_message", "model_request_started", "assistant_message",
    "tool_result", "tool_approval_decided", "completion_gate_feedback", "turn_finished", "compaction_committed",
    "stage_replan", "stage_graded",
]
ModelRequestTrigger = Literal["initial", "after_tools", "resume", "gate_followup", "retry_transient", "retry_overflow"]
TaskMode = Literal["edit", "inspect"]
GateReason = Literal["missing_change", "validation_failed", "missing_validation", "missing_stage_plan", "missing_stage_change"]
CompactionLevel = Literal["L1", "L2", "L3", "L4"]
CompactionLevels = tuple[CompactionLevel, ...]
_COMPACTION_LAYER_ORDER = ("L1", "L2", "L3", "L4")


def _valid_compaction_levels(levels: CompactionLevels) -> bool:
    return bool(levels) and levels == tuple(level for level in _COMPACTION_LAYER_ORDER if level in levels)


class SessionCreatedPayload(ProtocolModel):
    title: str
    workspace: str
    parent_session_id: UUID | None = None
    parent_through_seq: int | None = Field(default=None, ge=1)

    @field_validator("workspace")
    @classmethod
    def check_workspace_path(cls, value: str) -> str:
        # Check the stored spelling without consulting the live filesystem.
        windows_path = PureWindowsPath(value).is_absolute() and ntpath.normpath(value) == value
        posix_path = PurePosixPath(value).is_absolute() and posixpath.normpath(value) == value
        if "\0" in value or not (windows_path or posix_path):
            raise ValueError("Workspace must be a normalized absolute path.")
        return value

    @model_validator(mode="after")
    def check_parent_reference(self) -> "SessionCreatedPayload":
        if (self.parent_session_id is None) != (self.parent_through_seq is None):
            raise ValueError("Parent session ID and sequence must be provided together.")
        return self


class StagePlanSeed(ProtocolModel):
    """Public planning baseline recorded atomically with the stage-opening user event."""
    goal: str
    requirements: tuple[str, ...]
    known_facts: tuple[str, ...] = ()
    affected_files: tuple[str, ...] = ()
    dependencies: tuple[str, ...] = ()
    implementation_steps: tuple[str, ...] = ()
    test_targets: tuple[str, ...] = ()
    required_public_tests: tuple[str, ...] = ()
    optional_diagnostic_tests: tuple[str, ...] = ()
    acceptance_criteria: tuple[str, ...] = ()
    risks: tuple[str, ...] = ()
    expected_artifacts: tuple[str, ...] = ()

    @classmethod
    def from_task(cls, content: str) -> "StagePlanSeed":
        lines = tuple(line.strip()[:300] for line in content.splitlines() if line.strip())[:6]
        return cls(goal=lines[0] if lines else "", requirements=lines, acceptance_criteria=lines)


class StageContract(ProtocolModel):
    """Coordinator-owned public acceptance inputs for one stage."""
    required_tests: tuple[str, ...] = Field(min_length=1)
    protected_files: dict[str, str]
    complete_test_files: dict[str, tuple[str, ...]] = Field(default_factory=dict)


class HandoffEvidence(ProtocolModel):
    workspace_revision: str = Field(pattern=r"^[0-9a-f]{64}$")
    changed_files: dict[str, str]
    validation_seqs: tuple[int, ...] = Field(min_length=1)
    plan_seq: int = Field(ge=1)


class UserMessagePayload(ProtocolModel):
    turn_id: UUID
    content: str
    task_mode: TaskMode | None = None
    workspace_revision: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    stage_policy: Literal["v2.4", "v2.5"] | None = None
    stage_contract: StageContract | None = None
    stage_plan_seed: StagePlanSeed | None = None


class StageReplanPayload(ProtocolModel):
    turn_id: UUID
    source_seq: int = Field(ge=1)
    reason: Literal["exploration_without_edit", "stalled_batches", "failed_validation", "handoff_ready", "independent_failure"]
    grade_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    rejected_revision: str | None = None


class StageGradedPayload(ProtocolModel):
    turn_id: UUID
    status: Literal["passed", "business_failed"]
    receipt_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    workspace_revision: str = Field(pattern=r"^[0-9a-f]{64}$")


class ModelRequestStartedPayload(ProtocolModel):
    turn_id: UUID
    request_id: UUID
    attempt: int = Field(ge=1)
    trigger: ModelRequestTrigger


class AssistantMessagePayload(ProtocolModel):
    turn_id: UUID
    request_id: UUID
    content: str
    finish_reason: str
    tool_calls: tuple[ToolCall, ...] = ()
    consumed_call_ids: tuple[UUID, ...] = ()
    usage: TokenUsage | None = None
    rejected_tool_calls: tuple[ToolCall, ...] = ()


class ToolResultPayload(ToolResult):
    turn_id: UUID


class ToolApprovalPayload(ProtocolModel):
    turn_id: UUID
    call_id: UUID
    action: Literal["write_file", "edit_file", "run_command", "run_tests"]
    target: str
    fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    approved: bool
    before: str | None = None
    after: str | None = None
    argv: tuple[str, ...] = ()
    timeout_seconds: float | None = None
    workspace_revision: str | None = None
    test_files: tuple[tuple[str, str], ...] = ()
    test_policy: str | None = None
    max_output_chars: int | None = None


class CompletionGateFeedbackPayload(ProtocolModel):
    turn_id: UUID
    assistant_seq: int = Field(ge=1)
    reason: GateReason


class TurnFinishedPayload(ProtocolModel):
    turn_id: UUID
    status: TurnStatus
    reason: str
    assistant_seq: int | None = Field(default=None, ge=1)
    handoff: HandoffEvidence | None = None


class TextReplacement(ProtocolModel):
    target_seq: int = Field(ge=1)
    content: str
    archive: lifecycle.ArchiveRef | None = None
    archive_level: Literal["L2", "L3"] | None = None


class ExtractiveCheckpoint(ProtocolModel):
    covered_through_seq: int = Field(ge=1)
    kind: Literal["extractive"]
    summary: tuple[str, ...] = Field(min_length=1)


class HandoffCheckpoint(ProtocolModel):
    covered_through_seq: int = Field(ge=1)
    kind: Literal["handoff"]
    summary: l4.CodingHandoff | l4.ArchiveCodingHandoff
    archives: tuple[lifecycle.ArchiveRef, ...] = ()


Checkpoint = Annotated[ExtractiveCheckpoint | HandoffCheckpoint, Field(discriminator="kind")]


def checkpoint_evidence(checkpoint: Checkpoint | None) -> tuple[str, ...]:
    if checkpoint is None:
        return ()
    if isinstance(checkpoint, ExtractiveCheckpoint):
        return checkpoint.summary
    return l4.cited_items(checkpoint.summary)


def _checkpoint_level(checkpoint: Checkpoint | None) -> CompactionLevels:
    if checkpoint is None:
        return ()
    return ("L3",) if checkpoint.kind == "extractive" else ("L4",)


def _matches_checkpoint_level(levels: CompactionLevels, checkpoint: Checkpoint | None) -> bool:
    return tuple(level for level in levels if level in ("L3", "L4")) == _checkpoint_level(checkpoint)


class CompactionCommittedPayload(ProtocolModel):
    """The selected text overlays and optional history checkpoint."""

    base_seq: int = Field(ge=1)
    policy_version: Literal[1, 2] = 1
    levels: CompactionLevels = ("L1",)
    trigger: Literal["threshold", "overflow"] = "threshold"
    before_tokens: int = Field(ge=1)
    after_tokens: int = Field(ge=1)
    target_tokens: int | None = Field(default=None, ge=1)
    replacements: tuple[TextReplacement, ...]
    checkpoint: Checkpoint | None = None

    @model_validator(mode="after")
    def check_compaction(self) -> "CompactionCommittedPayload":
        if not _valid_compaction_levels(self.levels):
            raise ValueError("Compaction levels must be unique and in supported order.")
        if self.policy_version == 2:
            present = {r.archive_level or "L1" for r in self.replacements}
            if self.checkpoint is not None:
                if not isinstance(self.checkpoint, HandoffCheckpoint):
                    raise ValueError("Version 2 L3 uses paired tool placeholders.")
                if self.target_tokens is None or self.after_tokens > self.target_tokens:
                    raise ValueError("Archive handoff exceeds its declared low watermark.")
                present.add("L4")
            if set(self.levels) != present or self.after_tokens >= self.before_tokens:
                raise ValueError("Archive compaction requires a measured reduction and actual layers.")
            return self
        if (self.target_tokens is not None or any(r.archive or r.archive_level for r in self.replacements)
                or getattr(self.checkpoint, "archives", ()) or isinstance(getattr(self.checkpoint, "summary", None),
                                                                         l4.ArchiveCodingHandoff)):
            raise ValueError("Archive references require compaction policy 2.")
        if not _matches_checkpoint_level(self.levels, self.checkpoint):
            raise ValueError("L3 requires an extractive checkpoint and L4 requires a handoff checkpoint.")
        if bool(self.replacements) != any(level in ("L1", "L2") for level in self.levels):
            raise ValueError("L1 and L2 require text replacements.")
        if self.after_tokens >= self.before_tokens:
            raise ValueError("A compaction commit must reduce the estimated input tokens.")
        return self


EventPayload = (
    SessionCreatedPayload | UserMessagePayload | ModelRequestStartedPayload
    | AssistantMessagePayload | ToolResultPayload | ToolApprovalPayload | CompletionGateFeedbackPayload
    | TurnFinishedPayload | CompactionCommittedPayload | StageReplanPayload | StageGradedPayload
)
_PAYLOAD_TYPES = {
    "session_created": SessionCreatedPayload,
    "user_message": UserMessagePayload,
    "model_request_started": ModelRequestStartedPayload,
    "assistant_message": AssistantMessagePayload,
    "tool_result": ToolResultPayload,
    "tool_approval_decided": ToolApprovalPayload,
    "completion_gate_feedback": CompletionGateFeedbackPayload,
    "turn_finished": TurnFinishedPayload,
    "stage_replan": StageReplanPayload,
    "stage_graded": StageGradedPayload,
    "compaction_committed": CompactionCommittedPayload,
}


class SessionEvent(ProtocolModel):
    v: Literal[1] = 1
    session_id: UUID
    event_id: UUID
    seq: int = Field(ge=1)
    ts: datetime
    type: EventType
    payload: EventPayload

    @model_validator(mode="after")
    def match_payload_type(self) -> "SessionEvent":
        if not isinstance(self.payload, _PAYLOAD_TYPES[self.type]):
            raise ValueError("Event type does not match its payload.")
        if self.type == "session_created" and self.seq != 1:
            raise ValueError("The session creation event must have sequence 1.")
        return self


ConversationHistory = tuple[SessionEvent, ...]


class HistoryError(ValueError):
    pass


def check_event_position(event: SessionEvent, session_id: UUID, seq: int, known_ids: set[UUID]) -> None:
    """Check the envelope of an event in a complete session log."""
    if event.session_id != session_id:
        raise HistoryError("Event session ID does not match the log.")
    if event.seq != seq:
        raise HistoryError(f"Expected sequence {seq}, got {event.seq}.")
    if seq == 1 and event.type != "session_created":
        raise HistoryError("The log must start with session_created.")
    if event.event_id in known_ids:
        raise HistoryError("Duplicate event ID.")


class _ToolResultSource(NamedTuple):
    batch_seq: int
    call: ToolCall
    result: ToolResultPayload


@dataclass(frozen=True, slots=True)
class ArchiveBounds:
    start_seq: int
    covered_through_seq: int | None
    protected_from_seq: int | None
    protected_batches: tuple[int, ...] = ()
    stop_reason: str | None = None

    @property
    def covered_events(self) -> int:
        return 0 if self.covered_through_seq is None else self.covered_through_seq - self.start_seq + 1


class _TurnHistory:
    """Check turn and tool transitions without rescanning the accepted prefix."""

    def __init__(self) -> None:
        self.active_turn: UUID | None = None
        self.pending: deque[ToolCall] = deque()
        self._turn_ids: set[UUID] = set()
        self._assistant_seqs: set[int] = set()
        self._call_ids: set[UUID] = set()
        self._result_ids: set[UUID] = set()
        self._approval_ids: set[UUID] = set()
        self.consumed_call_ids: set[UUID] = set()
        self._request_ids: set[UUID] = set()
        self._reply_request_ids: set[UUID] = set()
        self._ordinary_texts: dict[int, str] = {}
        self._recent_blocks: deque[int] = deque(maxlen=2)
        self._complete_blocks: list[tuple[int, int]] = []
        self._latest_user_seq: int | None = None
        self._batch_seq: int | None = None
        self._tool_batches: dict[int, list[_ToolResultSource]] = {}
        self._tool_sources: dict[int, _ToolResultSource] = {}
        self.projection_replacements: dict[int, TextReplacement] = {}
        self.checkpoint: Checkpoint | None = None
        self.latest_request: ModelRequestStartedPayload | None = None
        self.retried_transient = False
        self.retried_overflow = False
        self.task_mode: TaskMode | None = None
        self.gate_pending = False
        self.gate_seen = False

    def apply(self, event: SessionEvent, *, first: bool, history: Sequence[SessionEvent]) -> None:
        payload = event.payload
        if isinstance(payload, SessionCreatedPayload):
            if not first:
                raise HistoryError("Session creation must be the first event.")
            return
        if isinstance(payload, UserMessagePayload):
            if self.active_turn is not None or payload.turn_id in self._turn_ids:
                raise HistoryError("Previous turn must be closed before a new user message.")
            self.active_turn = payload.turn_id
            self._turn_ids.add(payload.turn_id)
            self._assistant_seqs.clear()
            self._latest_user_seq = event.seq
            self._ordinary_texts[event.seq] = payload.content
            self._record_block(event.seq, event.seq)
            self.latest_request = None
            self.retried_transient = False
            self.retried_overflow = False
            self.task_mode = payload.task_mode
            self.gate_seen = False
            self.gate_pending = False
            return

        if isinstance(payload, CompactionCommittedPayload):
            payload = CompactionCommittedPayload.model_validate(payload.model_dump(warnings=False))
            if payload.base_seq != event.seq - 1:
                raise HistoryError("The compaction base does not match the previous event.")
            prefix = history[:payload.base_seq] if payload.policy_version == 2 else history
            self.validate_replacements(payload.replacements, payload.levels, payload.checkpoint, prefix,
                                       policy_version=payload.policy_version)
            if payload.checkpoint is not None:
                self.checkpoint = payload.checkpoint
                self.projection_replacements = {
                    seq: item for seq, item in self.projection_replacements.items() if seq > self.covered_through_seq
                }
            self.projection_replacements.update((item.target_seq, item) for item in payload.replacements)
            return

        if isinstance(payload, StageGradedPayload):
            prior = history[event.seq - 2].payload if event.seq > 1 else None
            if not isinstance(prior, TurnFinishedPayload) or prior.status != "completed" or prior.turn_id != payload.turn_id:
                raise HistoryError("Independent grade requires a completed, ungraded turn.")
            return
        if payload.turn_id != self.active_turn:
            raise HistoryError("Event does not belong to the current turn.")
        if isinstance(payload, ToolApprovalPayload):
            if not self.pending or (
                self.pending[0].call_id, self.pending[0].name
            ) != (payload.call_id, payload.action) or payload.call_id in self._approval_ids:
                raise HistoryError("Approval must identify the next accepted call exactly once.")
            self._approval_ids.add(payload.call_id)
            return
        if isinstance(payload, ToolResultPayload):
            if not self.pending or self.pending[0].call_id != payload.call_id:
                raise HistoryError("Tool result must settle the next accepted call.")
            assert self._batch_seq is not None
            call = self.pending.popleft()
            source = _ToolResultSource(self._batch_seq, call, payload)
            self._tool_sources[event.seq] = source
            self._tool_batches[self._batch_seq].append(source)
            self._result_ids.add(payload.call_id)
            if not self.pending:
                self._record_block(self._batch_seq, event.seq)
                self._batch_seq = None
            return
        if self.pending:
            raise HistoryError("All accepted calls must be settled before the next message or turn end.")

        if isinstance(payload, CompletionGateFeedbackPayload):
            prior = history[event.seq - 2]
            candidate = prior.payload
            if (
                self.task_mode != "edit" or self.gate_seen or prior.seq != payload.assistant_seq
                or not isinstance(candidate, AssistantMessagePayload) or candidate.finish_reason != "stop"
                or not candidate.content.strip() or candidate.tool_calls or candidate.rejected_tool_calls
            ):
                raise HistoryError("Gate feedback requires a saved natural completion and an unused gate.")
            self.gate_seen = True
            self.gate_pending = True
            return

        if isinstance(payload, StageReplanPayload):
            prior = history[event.seq - 2] if event.seq > 1 else None
            if prior is None or prior.type != "tool_result" or prior.seq != payload.source_seq:
                raise HistoryError("Stage feedback must follow the latest settled tool batch.")
            return
        if isinstance(payload, ModelRequestStartedPayload):
            self._record_request(payload, history[event.seq - 2].payload)
            return

        if isinstance(payload, AssistantMessagePayload):
            if self.gate_pending and self.latest_request is not None:
                raise HistoryError("Gate feedback must be followed by a registered request.")
            self.gate_pending = False
            if payload.request_id in self._reply_request_ids:
                raise HistoryError("The model request already has an assistant response.")
            if self.latest_request is not None:
                if payload.request_id != self.latest_request.request_id:
                    raise HistoryError("Assistant reply does not match the latest registered request.")
            elif payload.request_id in self._request_ids:
                raise HistoryError("Duplicate model request ID.")
            if not self._result_ids.issuperset(payload.consumed_call_ids):
                raise HistoryError("Assistant consumption refers to a missing tool result.")
            local_ids = {call.call_id for call in payload.tool_calls}
            provider_ids = {call.provider_call_id for call in payload.tool_calls}
            if (
                len(local_ids) != len(payload.tool_calls)
                or len(provider_ids) != len(payload.tool_calls)
                or not self._call_ids.isdisjoint(local_ids)
            ):
                raise HistoryError("Duplicate identity in an accepted tool batch.")
            self._reply_request_ids.add(payload.request_id)
            self._request_ids.add(payload.request_id)
            self._assistant_seqs.add(event.seq)
            self._call_ids.update(local_ids)
            self.consumed_call_ids.update(payload.consumed_call_ids)
            self.pending.extend(payload.tool_calls)
            if self.pending:
                self._batch_seq = event.seq
                self._tool_batches[event.seq] = []
            elif payload.content:
                self._record_block(event.seq, event.seq)
                if not payload.rejected_tool_calls:
                    self._ordinary_texts[event.seq] = payload.content
        else:
            if payload.assistant_seq is not None and payload.assistant_seq not in self._assistant_seqs:
                raise HistoryError("Turn end refers to an assistant message outside the turn.")
            self.active_turn = None

    def _record_block(self, start_seq: int, end_seq: int) -> None:
        self._recent_blocks.append(start_seq)
        self._complete_blocks.append((start_seq, end_seq))

    @property
    def covered_through_seq(self) -> int:
        return self.checkpoint.covered_through_seq if self.checkpoint is not None else 0

    def _require_compaction_boundary(self) -> None:
        if self.active_turn is None or self.pending:
            raise HistoryError("Compaction requires an open turn without an unsettled tool batch.")

    def _l1_target_is_available(self, seq: int) -> bool:
        return (
            seq > self.covered_through_seq and seq != self._latest_user_seq
            and seq not in self._recent_blocks and seq not in self.projection_replacements
        )

    def l1_sources(self) -> dict[int, str]:
        self._require_compaction_boundary()
        return {
            seq: content for seq, content in self._ordinary_texts.items() if self._l1_target_is_available(seq)
        }

    def _l2_batch_is_available(self, seq: int) -> bool:
        # Preserve the entire transaction if any sibling lacks durable evidence.
        return seq not in self._recent_blocks and all(
            source.call.call_id in self.consumed_call_ids
            and source.result.status in ("ok", "error")
            and source.result.details.get("execution_outcome") not in ("unknown", "not_started")
            for source in self._tool_batches[seq]
        )

    def l2_sources(self) -> dict[int, _ToolResultSource]:
        self._require_compaction_boundary()
        eligible_batches = {seq for seq in self._tool_batches if self._l2_batch_is_available(seq)}
        return {
            seq: source for seq, source in self._tool_sources.items()
            if seq > self.covered_through_seq and seq not in self.projection_replacements
            and source.batch_seq in eligible_batches
        }

    def l3_bounds(self) -> ArchiveBounds:
        start = self.covered_through_seq + 1
        protected_batches = tuple(
            seq for seq in self._tool_batches
            if seq >= start and (seq == self._batch_seq or not self._l2_batch_is_available(seq))
        )
        if self.pending:
            return ArchiveBounds(start, None, self._batch_seq, protected_batches, "pending_tool_calls")
        if self.active_turn is None:
            return ArchiveBounds(start, None, None, protected_batches, "no_open_turn")
        assert self._latest_user_seq is not None
        protected_from = min(self._latest_user_seq, *self._recent_blocks, *protected_batches)
        covered = next((
            end for head, end in reversed(self._complete_blocks) if start <= head and end < protected_from
        ), None)
        reason = None
        if covered is None:
            reason = "protected_tool_transaction" if protected_from in protected_batches else "no_complete_prefix"
        return ArchiveBounds(start, covered, protected_from, protected_batches, reason)

    def handoff_bounds(self, observations: dict[int, lifecycle.Observation]) -> ArchiveBounds:
        bounds = self.l3_bounds()
        if bounds.covered_through_seq is None:
            return bounds
        protected = [self._tool_sources[seq].batch_seq for seq, obs in observations.items()
                     if bounds.start_seq <= seq <= bounds.covered_through_seq and obs.lifecycle == "fresh"]
        if not protected:
            return bounds
        start = min(protected)
        covered = next((end for head, end in reversed(self._complete_blocks)
                        if head >= bounds.start_seq and end < start), None)
        return ArchiveBounds(bounds.start_seq, covered, start, tuple(sorted(set(protected))), "fresh_tool_result")

    def archive_sources(self):
        self._require_compaction_boundary()
        return {seq: source for seq, source in self._tool_sources.items()
                if seq > self.covered_through_seq and self._l2_batch_is_available(source.batch_seq)}

    def _validate_checkpoint(self, checkpoint: Checkpoint, history: Sequence[SessionEvent]) -> None:
        bounds = self.l3_bounds()
        end = checkpoint.covered_through_seq
        if (
            bounds.protected_from_seq is None or not bounds.start_seq <= end < bounds.protected_from_seq
            or end > len(history) or history[end - 1].seq != end
            or not any(bounds.start_seq <= head and tail <= end for head, tail in self._complete_blocks)
            or any(head <= end < tail for head, tail in self._complete_blocks)
        ):
            raise HistoryError("Checkpoint must extend the legal prefix without crossing protected or partial blocks.")
        previous_items = checkpoint_evidence(self.checkpoint)
        if isinstance(checkpoint, HandoffCheckpoint):
            assert self._latest_user_seq is not None
            goal = self._ordinary_texts[self._latest_user_seq]
            valid = l4.is_grounded(
                checkpoint.summary, history[:end], end, goal, previous_items, self.covered_through_seq,
                preserve_previous=isinstance(self.checkpoint, HandoffCheckpoint),
            )
        else:
            valid = l3.is_extractive_summary(
                checkpoint.summary, history[:end], end, previous_items, self.covered_through_seq,
            )
            if isinstance(self.checkpoint, HandoffCheckpoint):
                valid = valid and set(previous_items).issubset(checkpoint.summary)
        if not valid:
            raise HistoryError("Checkpoint summary does not match its original evidence or inherited entries.")

    def validate_replacements(
        self, replacements: tuple[TextReplacement, ...], levels: CompactionLevels,
        checkpoint: Checkpoint | None = None, history: Sequence[SessionEvent] = (), *, policy_version: int = 1,
    ) -> None:
        self._require_compaction_boundary()
        if not _valid_compaction_levels(levels):
            raise HistoryError("Compaction levels must be unique and in supported order.")
        if policy_version == 1 and not _matches_checkpoint_level(levels, checkpoint):
            raise HistoryError("L3 requires an extractive checkpoint and L4 requires a handoff checkpoint.")
        targets: set[int] = set()
        used_levels: set[CompactionLevel] = set()
        covered = self.covered_through_seq
        observations = lifecycle.index(history) if policy_version == 2 else {}
        if checkpoint is not None:
            self._validate_checkpoint(checkpoint, history)
            if policy_version == 2:
                end = checkpoint.covered_through_seq
                safe = self.handoff_bounds(observations).covered_through_seq
                if not isinstance(checkpoint, HandoffCheckpoint) or safe is None or end > safe:
                    raise HistoryError("Handoff would cross a protected tool source.")
                expected = tuple(lifecycle.reference(history[seq - 1], obs)
                                 for seq, obs in observations.items() if covered < seq <= end)
                if checkpoint.archives != expected:
                    raise HistoryError("Handoff archive references must match the covered tool results.")
            covered = checkpoint.covered_through_seq
            used_levels.update(_checkpoint_level(checkpoint))
        for item in replacements:
            seq = item.target_seq
            if seq <= covered:
                raise HistoryError("A compaction replacement cannot target archived history.")
            old = self.projection_replacements.get(seq)
            upgrade = policy_version == 2 and old and old.archive_level == "L2" and item.archive_level == "L3"
            if seq in targets or (old and not upgrade):
                raise HistoryError("Compaction targets must be unique and not already replaced.")
            if item.archive_level is not None or item.archive is not None:
                source = self._tool_sources.get(seq)
                obs = observations.get(seq)
                if (policy_version != 2 or item.archive_level not in levels or source is None or obs is None
                        or obs.lifecycle == "fresh" or not self._l2_batch_is_available(source.batch_seq)):
                    raise HistoryError("Archive replacement has a protected or ineligible source.")
                ref = lifecycle.reference(history[seq - 1], obs)
                expected_text = (lifecycle.marker(ref) if item.archive_level == "L3"
                                 else lifecycle.excerpt(ref, source.call, source.result))
                if item.archive != ref or item.content != expected_text:
                    raise HistoryError("Archive replacement does not match the recorded original.")
                used_levels.add(item.archive_level)
            elif "L1" in levels and seq in self._ordinary_texts and self._l1_target_is_available(seq):
                if not l1.is_display_edge_trim(self._ordinary_texts[seq], item.content):
                    raise HistoryError("The L1 replacement changes more than the allowed display edges.")
                used_levels.add("L1")
            elif policy_version == 1 and "L2" in levels and seq in self._tool_sources:
                source = self._tool_sources[seq]
                if not self._l2_batch_is_available(source.batch_seq):
                    raise HistoryError("The L2 transaction is protected or lacks durable consumption evidence.")
                if not l2.is_tool_result_excerpt(seq, source.call, source.result, item.content):
                    raise HistoryError("The L2 replacement does not match the original tool evidence.")
                used_levels.add("L2")
            else:
                raise HistoryError("The compaction target is protected or invalid for the selected levels.")
            targets.add(seq)
        if used_levels != set(levels):
            raise HistoryError("Each compaction level must contribute a replacement or checkpoint.")

    def _record_request(self, payload: ModelRequestStartedPayload, preceding: EventPayload) -> None:
        previous = self.latest_request
        if previous is None and self._assistant_seqs:
            raise HistoryError("Request tracking cannot begin after an unregistered reply.")
        if payload.attempt != (1 if previous is None else previous.attempt + 1):
            raise HistoryError("Model attempts must be sequential within a turn.")
        if (payload.trigger == "initial") != (previous is None):
            raise HistoryError("Only the first model attempt in a turn uses the initial trigger.")
        if payload.request_id in self._request_ids:
            raise HistoryError("Duplicate model request ID.")
        if (payload.trigger == "gate_followup") != self.gate_pending:
            raise HistoryError("A pending gate must be followed by exactly one registered follow-up.")
        if payload.trigger == "retry_transient" and (
            self.retried_transient or previous is None or previous.request_id in self._reply_request_ids
        ):
            raise HistoryError("A transient retry requires an unanswered attempt and unused retry budget.")
        if payload.trigger == "retry_overflow" and (
            self.retried_overflow or previous is None or previous.request_id in self._reply_request_ids
            or not isinstance(preceding, CompactionCommittedPayload) or preceding.trigger != "overflow"
        ):
            raise HistoryError("An overflow retry requires an unanswered attempt, an overflow commit and unused retry budget.")
        self._request_ids.add(payload.request_id)
        self.latest_request = payload
        self.gate_pending = False
        if payload.trigger == "retry_transient":
            self.retried_transient = True
        if payload.trigger == "retry_overflow":
            self.retried_overflow = True


def inspect_projection_history(history: ConversationHistory) -> _TurnHistory:
    state = _TurnHistory()
    for position, event in enumerate(history):
        state.apply(event, first=position == 0, history=history)
    return state


def inspect_history(history: ConversationHistory) -> tuple[UUID | None, tuple[ToolCall, ...]]:
    """Check event order and return an open turn and any unsettled calls."""
    state = inspect_projection_history(history)
    return state.active_turn, tuple(state.pending)
