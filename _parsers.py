"""Tolerant raw-data parsers for various conversation file formats."""
from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

from ._constants import MAX_RECORD_MESSAGES

logger = logging.getLogger("memory_evolution")


# --------------------------------------------------------------------------- #
# scalar / content cleaning
# --------------------------------------------------------------------------- #

def clean_scalar(raw: str) -> str:
    """Strip surrounding quotes from a YAML scalar value."""
    s = (raw or "").strip()
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        return s[1:-1].replace("''", "'")
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        v = s[1:-1]
        v = re.sub(r'\\"', '"', v)
        v = v.replace("\\n", "\n").replace("\\t", "\t").replace("\\\\", "\\")
        return v
    return s.strip("'\"")


def clean_content(raw: str) -> str:
    """Clean multi-line content from a YAML block."""
    s = re.sub(r"\\\n[ \t]*", "", raw or "")
    s = "\n".join(line.rstrip() for line in s.splitlines()).strip()
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        return s[1:-1].replace("''", "'")
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        v = s[1:-1]
        v = re.sub(r'\\"', '"', v)
        v = v.replace("\\n", "\n").replace("\\t", "\t").replace("\\\\", "\\")
        return v
    return "\n".join(line[4:] if line.startswith("    ") else line for line in s.splitlines())


# --------------------------------------------------------------------------- #
# frontmatter
# --------------------------------------------------------------------------- #

def parse_frontmatter(text: str) -> tuple[dict, list[str]]:
    """Parse ``---`` delimited YAML frontmatter and return (meta, body_lines)."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, lines
    try:
        end = next(i for i, line in enumerate(lines[1:], 1) if line.strip() == "---")
    except StopIteration:
        return {}, lines
    meta: dict[str, str] = {}
    for line in lines[1:end]:
        if not line.strip() or line.startswith((" ", "\t")):
            continue
        m = re.match(r"^([A-Za-z_][\w]*):(.*)$", line)
        if m:
            meta[m.group(1)] = clean_scalar(m.group(2))
    return meta, lines[end + 1:]


# --------------------------------------------------------------------------- #
# gateway-markdown parser
# --------------------------------------------------------------------------- #

def parse_gateway_markdown(text: str, path: Path) -> list[dict]:
    """Parse a markdown conversation file with YAML frontmatter."""
    meta, lines = parse_frontmatter(text)
    if not meta:
        return [{"id": "", "messages": [{"role": "user", "content": text.strip()}]}]
    fm_end = None
    all_lines = text.splitlines()
    for i, line in enumerate(all_lines[1:], 1):
        if line.strip() == "---":
            fm_end = i
            break
    fm_lines = all_lines[1:fm_end] if fm_end else []
    messages: list[dict] = []
    try:
        start = next(
            i for i, l in enumerate(fm_lines)
            if l.strip() == "messages:" and not l.startswith((" ", "\t"))
        )
    except StopIteration:
        start = None
    if start is not None:
        end = len(fm_lines)
        for j in range(start + 1, len(fm_lines)):
            l = fm_lines[j]
            if l.strip() and not l.startswith((" ", "\t")) and re.match(r"^[A-Za-z_]\w*:", l):
                end = j
                break
        chunks, current = [], None
        for l in fm_lines[start + 1:end]:
            if re.match(r"^\s*-\s*role:", l):
                if current:
                    chunks.append(current)
                current = [l]
            elif current is not None:
                current.append(l)
        if current:
            chunks.append(current)
        for chunk in chunks:
            role_m = re.match(r"^\s*-\s*role:\s*(.*)$", chunk[0])
            role = clean_scalar(role_m.group(1)) if role_m else "unknown"
            content = ""
            for idx, l in enumerate(chunk):
                m = re.match(r"^\s*content:\s*(.*)$", l)
                if m:
                    content = clean_content("\n".join([m.group(1)] + chunk[idx + 1:]))
                    break
            if content:
                messages.append({"role": role, "content": content})
    if not messages and meta.get("response_text"):
        messages.append({"role": "user", "content": meta.get("title") or path.stem})
        messages.append({"role": "assistant", "content": meta.get("response_text")})
    return [{"id": meta.get("id", ""), "messages": messages}]


# --------------------------------------------------------------------------- #
# JSON message parsers
# --------------------------------------------------------------------------- #

def normalize_json_message(item: Any) -> dict | None:
    """Normalize a raw JSON message dict into a uniform format."""
    if not isinstance(item, dict) or "role" not in item or "content" not in item:
        return None
    msg: dict[str, str] = {"role": str(item["role"]), "content": str(item["content"])}
    for key in ("id", "message_id", "uuid"):
        if item.get(key):
            msg["id"] = str(item[key])
            break
    return msg


def parse_json_messages(data: Any) -> list[dict]:
    """Extract a list of messages from various JSON structures."""
    if isinstance(data, dict):
        for key in ("messages", "conversation", "history", "records"):
            if isinstance(data.get(key), list):
                return [m for m in (normalize_json_message(x) for x in data[key]) if m]
        single = normalize_json_message(data)
        return [single] if single else []
    if isinstance(data, list):
        out = []
        for item in data:
            normalized = normalize_json_message(item)
            if normalized:
                out.append(normalized)
            elif isinstance(item, dict):
                out.extend(parse_json_messages(item))
        return out
    return []


def parse_json_source(path: Path) -> list[dict]:
    """Parse a JSON conversation file."""
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        logger.debug("failed to parse JSON source: %s", path)
        return []
    meta = data.get("metadata") if isinstance(data, dict) and isinstance(data.get("metadata"), dict) else {}

    def pick(*keys: str) -> str:
        for key in keys:
            for container in (data, meta):
                if isinstance(container, dict):
                    value = container.get(key)
                    if value is not None and str(value).strip():
                        return str(value)
        return ""

    record = {
        "id": pick("id", "record_id", "uuid", "conversation_id"),
        "created_at": pick("created_at", "createTime", "create_time", "timestamp", "date"),
        "source": pick("source", "provider", "channel", "app"),
        "messages": parse_json_messages(data),
    }
    return [record] if record["messages"] else []


# --------------------------------------------------------------------------- #
# unified source parser
# --------------------------------------------------------------------------- #

def parse_source(path: Path) -> list[dict]:
    """Parse any supported conversation file format into record dicts."""
    text = path.read_text(encoding="utf-8", errors="replace")
    suffix = path.suffix.lower()
    if suffix in (".md", ".markdown") and text.startswith("---"):
        return parse_gateway_markdown(text, path)
    if suffix == ".jsonl":
        messages = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                messages.extend(parse_json_messages(json.loads(line)))
            except Exception:
                messages.append({"role": "user", "content": line})
        return [{"id": "", "messages": messages}] if messages else []
    if suffix == ".json":
        return parse_json_source(path)
    if suffix in (".md", ".markdown", ".txt", ".log"):
        return [{"id": "", "messages": [{"role": "user", "content": text.strip()}]}] if text.strip() else []
    return []


# --------------------------------------------------------------------------- #
# message ID and record scanning
# --------------------------------------------------------------------------- #

def message_id(path: Path, record_id: str, index: int, message: dict) -> str:
    """Compute a stable identifier for a message."""
    stable = message.get("id")
    if stable:
        return str(stable)
    raw = f"{path}|{record_id}|{index}|{message.get('role', '')}|{message.get('content', '')}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def scan_records(
    data_dir: Path,
    memory_dir: Path,
    state: dict,
    min_new_messages: int,
    max_records: int,
) -> list[dict]:
    """Scan *data_dir* for conversation files and return unprocessed records.

    Accepts *memory_dir* explicitly (instead of relying on a global) so
    that files inside the memory directory are correctly skipped.
    """
    from ._store import is_within  # local import to avoid circular dependency

    processed = set(state.get("processed", []))
    records: list[dict] = []
    for path in sorted(data_dir.rglob("*")):
        if len(records) >= max_records:
            break
        if not path.is_file():
            continue
        # Skip hidden files and anything nested inside a hidden/vendor
        # directory (e.g. .git/, .venv/, node_modules/).
        rel_parts = path.relative_to(data_dir).parts
        if any(part.startswith(".") or part == "node_modules" for part in rel_parts):
            continue
        if path.suffix.lower() not in {".md", ".markdown", ".json", ".jsonl", ".txt", ".log"}:
            continue
        if is_within(path, memory_dir):
            continue
        fresh: list[dict] = []
        ids: list[str] = []
        record_id = ""
        created_at = ""
        source = ""
        for rec in parse_source(path):
            record_id = record_id or rec.get("id", "")
            created_at = created_at or rec.get("created_at", "")
            source = source or rec.get("source", "")
            for idx, msg in enumerate(rec.get("messages", [])):
                mid = message_id(path, rec.get("id", ""), idx, msg)
                if mid in processed:
                    continue
                fresh.append(msg)
                ids.append(mid)
        if len(fresh) < min_new_messages:
            continue
        records.append({
            "file": str(path),
            "record_id": record_id,
            "created_at": created_at,
            "source": source,
            "messages": fresh[-MAX_RECORD_MESSAGES:],
            "source_ids": ids[-MAX_RECORD_MESSAGES:],
        })
    return records


# --------------------------------------------------------------------------- #
# JSON value parsers (for LLM output)
# --------------------------------------------------------------------------- #

def parse_json_value(text: str) -> Any:
    """Parse a JSON object or array, tolerating fences and surrounding text."""
    t = (text or "").strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
    try:
        return json.loads(t)
    except Exception:
        starts = [i for i in (t.find("{"), t.find("[")) if i >= 0]
        if not starts:
            raise RuntimeError(f"LLM did not return JSON: {t[:300]}")
        start = min(starts)
        closer = "}" if t[start] == "{" else "]"
        end = t.rfind(closer)
        if end <= start:
            raise RuntimeError(f"LLM did not return JSON: {t[:300]}")
        return json.loads(t[start:end + 1])


def parse_json_array(text: str) -> list[dict]:
    """Parse an LLM response that should be a JSON array of dicts."""
    t = (text or "").strip()
    if "NO_EXTRACTION_NEEDED" in t:
        return []
    obj = parse_json_value(t)
    if not isinstance(obj, list):
        raise RuntimeError("LLM JSON root is not an array")
    return [x for x in obj if isinstance(x, dict)]


def parse_selected_memories(text: str) -> list[str]:
    """Parse MEMORY_SELECTOR output in either object or array form.

    The original prompt asks for ``{"selected_memories": [...]}`` while older
    endpoints return a bare array; both are accepted, including arrays of
    strings or of objects carrying ``path``/``filename``/``name``.
    """
    raw = (text or "").strip()
    if not raw or "NO_EXTRACTION_NEEDED" in raw:
        return []
    try:
        obj = parse_json_value(raw)
    except Exception as exc:
        logger.warning("memory selector returned unparseable JSON: %s", exc)
        return []
    if isinstance(obj, dict):
        obj = [obj]
    if not isinstance(obj, list):
        return []
    selected: list[str] = []
    for item in obj:
        if isinstance(item, str):
            if item.strip():
                selected.append(item.strip())
        elif isinstance(item, dict):
            value = item.get("selected_memories")
            if isinstance(value, list):
                selected.extend(str(x).strip() for x in value if str(x).strip())
            else:
                for key in ("path", "file", "filename", "name"):
                    candidate = item.get(key)
                    if isinstance(candidate, str) and candidate.strip():
                        selected.append(candidate.strip())
                        break
    return list(dict.fromkeys(selected))
