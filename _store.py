"""Memory file store: read, write, index, and manifest operations."""
from __future__ import annotations

import logging
import re
from pathlib import Path
from string import Template

from . import prompts
from ._constants import (
    ALLOWED_TYPES,
    INDEX_NAME,
    MAX_MANIFEST_BYTES,
    MAX_MANIFEST_FILES,
    MAX_RECORD_MESSAGES,
)
from ._parsers import parse_frontmatter
from ._paths import atomic_write_text, iso_z

logger = logging.getLogger("memory-evolution")


# --------------------------------------------------------------------------- #
# path containment
# --------------------------------------------------------------------------- #

def is_within(path: Path, root: Path) -> bool:
    """Return True if *path* is under *root* (resolved)."""
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


# --------------------------------------------------------------------------- #
# memory file iteration
# --------------------------------------------------------------------------- #

def frontmatter_of(text: str) -> dict:
    """Convenience wrapper: return only the metadata dict of frontmatter."""
    meta, _ = parse_frontmatter(text)
    return meta


def iter_memory_files(memory_dir: Path) -> list[Path]:
    """Return memory markdown files sorted by mtime, most recent first."""
    if not memory_dir.exists():
        return []
    entries: list[tuple[float, Path]] = []
    for path in memory_dir.rglob("*.md"):
        if path.name == INDEX_NAME or path.name.startswith("."):
            continue
        try:
            entries.append((path.stat().st_mtime, path))
        except FileNotFoundError:
            continue
    entries.sort(key=lambda item: item[0], reverse=True)
    return [path for _, path in entries]


# --------------------------------------------------------------------------- #
# manifest / index
# --------------------------------------------------------------------------- #

def build_memory_manifest(memory_dir: Path) -> list[str]:
    """Build a summary manifest of existing memory files."""
    lines = []
    for path in iter_memory_files(memory_dir)[:MAX_MANIFEST_FILES]:
        try:
            mtime = path.stat().st_mtime
            text = path.read_text(encoding="utf-8", errors="replace")[:MAX_MANIFEST_BYTES]
        except FileNotFoundError:
            continue
        meta = frontmatter_of(text)
        description = meta.get("description") or meta.get("name") or path.stem
        rel = path.relative_to(memory_dir).as_posix()
        lines.append(f"[{rel} ({iso_z(mtime)}): {description}]")
    return lines


def build_extract_prompt(memory_dir: Path) -> str:
    """Build the full extraction-agent system prompt with current manifest."""
    example = "[user_role.md (2026-11-01T00:00:00.000Z): data scientist]"
    manifest = build_memory_manifest(memory_dir)
    replacement = "\n".join(manifest) if manifest else "(no existing memories)"
    return prompts.EXTRACT_PROMPT_TEMPLATE.replace(example, replacement)


def build_conversation_prompt(records: list[dict]) -> str:
    """Format conversation records into a user prompt for the extraction agent."""
    parts = ["## Recent conversation records"]
    for rec in records:
        block = [f"### {rec['file']}"]
        if rec.get("created_at"):
            block.append(f"created_at: {rec['created_at']}")
        if rec.get("source"):
            block.append(f"source: {rec['source']}")
        if rec.get("record_id"):
            block.append(f"id: {rec['record_id']}")
        for msg in rec["messages"][-MAX_RECORD_MESSAGES:]:
            block.append(f"[{msg.get('role', 'user')}] {msg.get('content', '')}")
        parts.append("\n".join(block))
    return "\n\n".join(parts)


# --------------------------------------------------------------------------- #
# memory file normalization / write
# --------------------------------------------------------------------------- #

def _format_memory_text(path: Path, text: str) -> str:
    """Return *text* normalized with consistent frontmatter for *path*."""
    meta, body_lines = parse_frontmatter(text)
    if not meta:
        body_lines = text.splitlines()
        meta = {}
    name = meta.get("name") or path.stem
    description = meta.get("description") or ""
    mtype = meta.get("type") or (path.parent.name if path.parent.name in ALLOWED_TYPES else "user")
    if mtype not in ALLOWED_TYPES:
        mtype = "user"
    body = "\n".join(body_lines).strip()
    fm = "\n".join([
        "---",
        f"name: {name}",
        f"description: {description}",
        f"type: {mtype}",
        "---",
        "",
    ])
    return fm + body + "\n"


def normalize_memory_file(path: Path) -> None:
    """Ensure *path* has consistent frontmatter format."""
    if path.name == INDEX_NAME:
        return
    text = path.read_text(encoding="utf-8", errors="replace")
    atomic_write_text(path, _format_memory_text(path, text))


def rebuild_memory_index(memory_dir: Path) -> int:
    """Rebuild the ``MEMORY.md`` index from memory files on disk."""
    entries = []
    for path in iter_memory_files(memory_dir):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            continue
        meta = frontmatter_of(text)
        name = meta.get("name") or path.stem
        description = meta.get("description") or ""
        rel = path.relative_to(memory_dir).as_posix()
        line = f"- [{name}]({rel}) — {description}"
        entries.append(line[:150])
    atomic_write_text(
        memory_dir / INDEX_NAME,
        "\n".join(entries) + ("\n" if entries else ""),
    )
    return len(entries)


def write_memory_text(memory_dir: Path, relative_path: str, content: str) -> str:
    """Write a memory file at *relative_path* inside *memory_dir*."""
    rel = Path(relative_path)
    if rel.is_absolute():
        return f"ERROR: path must be relative to memory dir: {relative_path}"
    target = (memory_dir / rel).resolve()
    if not is_within(target, memory_dir):
        return f"ERROR: write outside memory directory is forbidden: {relative_path}"
    if target.suffix.lower() != ".md":
        return f"ERROR: only .md files are accepted: {relative_path}"
    atomic_write_text(target, _format_memory_text(target, content.rstrip() + "\n"))
    return f"OK: wrote {rel.as_posix()}"
