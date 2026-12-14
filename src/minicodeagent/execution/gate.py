"""Check that a natural completion matches settled, current workspace evidence."""

from uuid import UUID

from ..context.events import ConversationHistory, GateReason, UserMessagePayload
from ..workspace import Workspace
from .evidence import gate_evidence, has_visible_tests, snapshot

INSTRUCTIONS: dict[GateReason, str] = {
    "missing_change": "No effective workspace change was confirmed. Inspect the request and make the required change.",
    "missing_stage_plan": "Record a scoped stage plan based on the current task and evidence.",
    "missing_stage_change": "No substantive change to a planned artifact is confirmed. Check the plan and the implementation diff.",
    "validation_failed": "Validation failed or an earlier failing case is still unverified. Inspect its output and rerun the failing cases on the final revision.",
    "missing_validation": "No effective verification of the current file versions was confirmed. Run the applicable visible tests after the last change.",
}


def check_completion(
    history: ConversationHistory, turn_id: UUID, workspace: Workspace,
) -> tuple[GateReason | None, str]:
    changed, verified, failed = gate_evidence(history, turn_id)
    if failed:
        return "validation_failed", "completion_unverified"
    if not changed:
        return "missing_change", "completion_unverified"
    revision = snapshot(workspace)
    initial = next((
        item.payload.workspace_revision for item in reversed(history)
        if isinstance(item.payload, UserMessagePayload) and item.payload.turn_id == turn_id
    ), None)
    if revision is not None and revision.digest == initial:
        return "missing_change", "completion_unverified"
    if revision is not None and revision.digest == verified:
        return None, "model_stop"
    if revision is not None and not has_visible_tests(revision):
        return None, "unverified"
    return "missing_validation", "completion_unverified"
