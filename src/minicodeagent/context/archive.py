"""Session-private originals. Only a durable compaction makes an object tool-visible."""

from __future__ import annotations

from datetime import UTC, datetime
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated
from uuid import UUID

from pydantic import Field

from ..protocol import ModelError, ModelReply, ProtocolModel, ToolResult
from ..tools.registry import ToolDefinition
from .compression.lifecycle import ArchiveRef, digest
from .events import CompactionCommittedPayload, ConversationHistory, HistoryError


class RetrieveArchiveArgs(ProtocolModel):
    archive_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    query: Annotated[str, Field(min_length=1, max_length=120)] | None = None
    max_chars: int = Field(default=4000, ge=1, le=12000)


def references(payload: CompactionCommittedPayload):
    for ref in getattr(payload.checkpoint, "archives", ()):
        yield ref
    for item in payload.replacements:
        if item.archive is not None:
            yield item.archive


def _durable_record(path: Path, record: dict):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    staged = None
    try:
        with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as file:
            staged = Path(file.name)
            json.dump(record, file, ensure_ascii=False, separators=(",", ":"))
            file.flush()
            os.fsync(file.fileno())
        os.replace(staged, path)
        if os.name == "posix":
            for directory in (path.parent, path.parent.parent, path.parent.parent.parent):
                fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


class SessionArchive:
    def __init__(self, root: Path, session_id: UUID):
        self.root = Path(root).absolute()
        self.session_id = session_id

    def _path(self, ref: ArchiveRef):
        path = self.root / str(self.session_id) / (ref.archive_id + ".json")
        if path.resolve() != path:
            raise ValueError("Archive path must have no link or alias.")
        return path

    def _verify(self, record, ref, source):
        if (source.type != "tool_result" or source.session_id != self.session_id or source.seq != ref.source_seq
                or source.payload.call_id != ref.source_call_id or digest(source.payload.output) != ref.sha256
                or ref.original_chars != len(source.payload.output)
                or ref.archive_id != digest(f"{source.seq}/{source.payload.call_id}/{ref.sha256}")):
            raise ValueError("Archive source identity mismatch.")
        expected = {"session_id": str(self.session_id), "archive_id": ref.archive_id,
                    "event_id": str(source.event_id), "source_seq": source.seq,
                    "call_id": str(ref.source_call_id), "source_call_id": str(ref.source_call_id), "sha256": ref.sha256,
                    "original_chars": ref.original_chars, "content_type": ref.content_type,
                    "content": source.payload.output, "retrievable": True}
        if not isinstance(record, dict) or any(record.get(k) != value for k, value in expected.items()):
            raise ValueError("Stored archive does not match its Session original.")
        return expected

    def persist(self, history: ConversationHistory, payload: CompactionCommittedPayload):
        for ref in references(payload):
            source = history[ref.source_seq - 1]
            path = self._path(ref)
            if path.exists():
                self._verify(json.loads(path.read_bytes()), ref, source)
                continue
            record = dict(ref.model_dump(mode="json"), session_id=str(self.session_id), event_id=str(source.event_id),
                          call_id=str(ref.source_call_id), created_at=datetime.now(UTC).isoformat(),
                          content=source.payload.output, retrievable=True)
            self._verify(record, ref, source)
            _durable_record(path, record)

    def check_summary_receipts(self):
        directory = self.root / str(self.session_id)
        if directory.resolve() != directory:
            raise HistoryError("Session archive directory is not trusted.")
        for path in directory.glob("summary-*.json"):
            if path.is_symlink():
                raise HistoryError("Invalid summary receipt path.")
            try:
                item = json.loads(path.read_bytes())
                if (item["session_id"] != str(self.session_id) or path.stem != "summary-" + item["key"]
                        or item["status"] not in {"response", "rejected"}):
                    raise ValueError
                if item["status"] == "response":
                    reply = ModelReply.model_validate_json(json.dumps(item["response"]))
                    if digest(reply.model_dump_json()) != item["response_sha256"]:
                        raise ValueError
                elif not isinstance(item.get("kind"), str):
                    raise ValueError
            except (ValueError, TypeError, OSError, KeyError) as exc:
                raise HistoryError("Unsettled or invalid summary receipt. Reconcile the upstream ledger before dispatch.") from exc

    def summarize_once(self, key, send):
        # Caller holds the Session write lease. A crash between these two
        # durable writes leaves a pending receipt and precludes redispatch.
        self.check_summary_receipts()
        path = self.root / str(self.session_id) / f"summary-{key}.json"
        if path.exists():
            item = json.loads(path.read_bytes())
            if item["status"] == "rejected":
                return None, True
            return ModelReply.model_validate_json(json.dumps(item["response"])), True
        info = {"session_id": str(self.session_id), "key": key}
        _durable_record(path, info | {"status": "pending"})
        try:
            reply = send()
        except ModelError as exc:
            if exc.kind in {"timeout", "connection", "api_error"}:
                raise HistoryError("Summary outcome is uncertain. Retained the pending upstream receipt.") from exc
            _durable_record(path, info | {"status": "rejected", "kind": exc.kind})
            raise
        except Exception as exc:
            raise HistoryError("Summary dispatch failed with an uncertain outcome.") from exc
        if not isinstance(reply, ModelReply):
            _durable_record(path, info | {"status": "rejected", "kind": "invalid_response"})
            return None, False
        _durable_record(path, info | {"status": "response", "response": reply.model_dump(mode="json"),
                                      "response_sha256": digest(reply.model_dump_json())})
        return reply, False

    def lookup(self, args: RetrieveArchiveArgs, history: ConversationHistory):
        if not history or history[0].session_id != self.session_id:
            raise ValueError("Session mismatch.")
        for event in reversed(history):
            if event.type != "compaction_committed" or event.session_id != self.session_id:
                continue
            ref = next((ref for ref in references(event.payload) if ref.archive_id == args.archive_id), None)
            if ref is not None:
                break
        else:
            raise ValueError("No published archive in this Session.")
        source = history[ref.source_seq - 1]
        raw = self._verify(json.loads(self._path(ref).read_bytes()), ref, source)["content"]
        start = raw.find(args.query) if args.query is not None else 0
        if start < 0:
            excerpt = ""
        else:
            if args.query:
                start = max(raw.rfind("\n", 0, start) + 1, start - max(0, (args.max_chars - len(args.query)) // 2))
            excerpt = raw[start:start + args.max_chars]
        details = {"session_id": str(self.session_id), "archive_id": ref.archive_id, "sha256": ref.sha256,
                   "source_seq": ref.source_seq, "source_call_id": str(ref.source_call_id),
                   "original_chars": len(raw), "returned_chars": len(excerpt), "max_chars": args.max_chars,
                   "start_char": max(start, 0), "found": start >= 0, "truncated": len(excerpt) < len(raw)}
        return excerpt, details

    def definition(self, live_history) -> ToolDefinition:
        def handler(args, workspace, call_id):
            try:
                output, details = self.lookup(args, live_history())
            except (OSError, KeyError, TypeError, ValueError):
                return ToolResult(call_id=call_id, status="error", output="Archive unavailable for this Session.",
                                  details={"error_code": "archive_unavailable"})
            return ToolResult(call_id=call_id, status="ok", output=output, details=details)
        return ToolDefinition("retrieve_archive", "Retrieve a bounded excerpt from a published tool result in this "
                              "Session by archive_id. Supply a literal query to locate a prior observation.",
                              RetrieveArchiveArgs, handler)
