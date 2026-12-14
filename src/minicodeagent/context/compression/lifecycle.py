"""Deterministic lifecycle and source receipts for opt-in session archives."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import PurePosixPath
from typing import Literal, TYPE_CHECKING
from uuid import UUID

from pydantic import Field

from ...protocol import ProtocolModel, parse_tool_arguments
from . import l2

if TYPE_CHECKING:
    from ..events import ConversationHistory, SessionEvent

Lifecycle = Literal["fresh", "stale", "superseded", "derived", "duplicate"]


class ArchiveRef(ProtocolModel):
    archive_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_seq: int = Field(ge=1)
    source_call_id: UUID
    content_type: str
    lifecycle: Lifecycle
    original_chars: int = Field(ge=0)


@dataclass(frozen=True)
class Observation:
    lifecycle: Lifecycle
    kind: str
    path: str | None = None


def digest(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def reference(event: SessionEvent, obs: Observation) -> ArchiveRef:
    checksum = digest(event.payload.output)
    # A fork copies these identifiers within its own separate namespace. The
    # lookup never takes a Session ID supplied by a tool caller.
    key = digest(f"{event.seq}/{event.payload.call_id}/{checksum}")
    return ArchiveRef(archive_id=key, sha256=checksum, source_seq=event.seq,
                      source_call_id=event.payload.call_id, original_chars=len(event.payload.output),
                      content_type=obs.kind, lifecycle=obs.lifecycle)


def _command_kind(args, result):
    d = result.details
    argv = args.get("argv")
    if (not isinstance(argv, list) or not argv or not all(type(x) is str for x in argv)
            or type(d.get("exit_code")) is not int or result.status != ("ok" if d["exit_code"] == 0 else "error")
            or not isinstance(d.get("stdout"), str) or not isinstance(d.get("stderr"), str)):
        return None
    exe = PurePosixPath(argv[0].replace("\\", "/")).name.lower().removesuffix(".exe")
    index = 1
    while index < len(argv) and argv[index] in {"-B", "-I", "-E", "-P", "-s", "-u"}:
        index += 1
    execution = d.get("execution_evidence")
    if ((isinstance(execution, dict) and execution.get("validation_attempt") is True)
            or exe in {"pytest", "py.test"} or (exe.startswith("python") and argv[index:index + 2] == ["-m", "pytest"])):
        return "test_log"
    if exe == "diff" or (exe == "git" and argv[1:2] == ["diff"]):
        return "diff"
    for fmt in ("json", "html"):
        if (f"--{fmt}" in argv or f"--format={fmt}" in argv
                or any(argv[i:i+2] == ["--format", fmt] for i in range(len(argv) - 1))
                or (fmt == "json" and exe.startswith("python") and argv[1:3] == ["-m", "json.tool"])):
            return fmt
    return None


def index(history: ConversationHistory) -> dict[int, Observation]:
    calls = {}
    full_reads: dict[str, list[int]] = {}
    seen = {}
    results = {}
    for event in history:
        p = event.payload
        if event.type == "assistant_message":
            calls.update((c.call_id, c) for c in p.tool_calls)
        if event.type != "tool_result":
            continue
        obs = Observation("fresh", "unknown")
        results[event.seq] = obs
        call = calls.get(p.call_id)
        if not call or p.status not in {"ok", "error"}:
            continue
        try:
            args = parse_tool_arguments(call.arguments_raw)
        except (ValueError, RecursionError, OverflowError):
            continue
        d = p.details
        if d.get("execution_outcome") in {"unknown", "not_started"} or d.get("capture_incomplete"):
            continue
        if call.name == "read_file" and p.status == "ok":
            path = d.get("path")
            obs = Observation("fresh", "source", path if isinstance(path, str) else None)
            count = args.get("line_count", 80)
            if (obs.path and isinstance(args.get("path"), str) and args.get("start_line", 1) == 1
                    and type(d.get("total_lines")) is int and type(count) is int and 0 <= d["total_lines"] <= count
                    and d.get("full_file") is True and d.get("next_start_line") is None and not d.get("output_truncated")):
                for seq in full_reads.get(path, []):
                    results[seq] = replace(results[seq], lifecycle="superseded")
                full_reads[path] = [event.seq]
        elif call.name in {"write_file", "edit_file"} and p.status == "ok" and isinstance(d.get("path"), str):
            path = d["path"]
            for seq in full_reads.pop(path, []):
                results[seq] = replace(results[seq], lifecycle="stale")
            obs = Observation("derived", "mutation", path)
        elif call.name in {"run_command", "run_tests"}:
            command = {"argv": d.get("approved_argv")} if call.name == "run_tests" else args
            kind = _command_kind(command, p)
            if kind is not None:
                obs = Observation("derived", kind)
        elif call.name in {"search_code", "list_files"} and p.status == "ok" and type(d.get("count")) is int:
            obs = Observation("derived", call.name)
        elif call.name == "retrieve_archive":
            # An explicit recollection stays visible until a later safe checkpoint.
            obs = Observation("fresh", "retrieval")
        if obs.lifecycle == "derived":
            signature = (call.name, json.dumps(args, sort_keys=True, ensure_ascii=False),
                         obs.kind, p.status, digest(p.output))
            previous = seen.get(signature)
            if previous is not None:
                results[previous] = replace(results[previous], lifecycle="duplicate")
            seen[signature] = event.seq
        results[event.seq] = obs
    return results


def marker(ref: ArchiveRef) -> str:
    return (
        f"[Session archive {ref.archive_id} | sha256={ref.sha256} | seq={ref.source_seq} "
        f"| call={ref.source_call_id} | {ref.content_type}/{ref.lifecycle} | chars={ref.original_chars}]"
    )


class _HTMLHeadings(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tag = ""
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in {"title", "h1", "h2", "h3"}:
            self.tag = tag

    def handle_endtag(self, tag):
        if tag == self.tag:
            self.tag = ""

    def handle_data(self, data):
        if self.tag and data.strip() and len(self.parts) < 8:
            self.parts.append(data.strip()[:160])


def excerpt(ref, call, result):
    """Return a typed, deterministic excerpt. Source text is archived in full."""
    kind = ref.content_type
    if kind in {"diff", "json", "html", "test_log"}:
        if not l2.matches_command_output(result, structured_test=call.name == "run_tests"):
            return None
    if kind in {"test_log", "search_code"}:
        text = l2.extract_tool_result(ref.source_seq, call, result)
    elif kind == "list_files":
        lines = result.output.splitlines()
        text = "\n".join([*lines[:3], f"[{len(lines)} listed paths]", *lines[-3:]]) if len(lines) > 6 else None
    elif kind == "diff":
        lines = [line[:400] for line in result.details["stdout"].splitlines()
                 if line.startswith(("diff --git ", "--- ", "+++ ", "@@"))]
        text = "\n".join(lines[:24])
    elif kind == "json":
        try:
            data = json.loads(result.details["stdout"])
        except (ValueError, RecursionError):
            return None
        if isinstance(data, dict):
            selected = {k: data[k] for k in ("status", "ok", "count", "error", "errors", "version") if k in data}
            text = json.dumps({"keys": list(data)[:16], "fields": selected}, ensure_ascii=False, separators=(",", ":"))
        elif isinstance(data, list):
            text = json.dumps({"array_count": len(data)})
        else:
            return None
        if len(text) > 1600:
            return None
    elif kind == "html":
        parser = _HTMLHeadings()
        parser.feed(result.details["stdout"])
        text = "\n".join(parser.parts)
    else:
        return None
    if not text:
        return None
    return marker(ref) + "\n" + text
