"""
Public API facade — re-exports all public symbols from internal modules.

Public API:
    auto_save_memory(data_dir, llm_url, llm_model, llm_key, ...)
    get_memory(memory_dir=None, query=None, ...)
    inject_memory(input_json_text, memory_dir=None, ...) -> str

``inject_memory`` : it inserts the memory reminder as an ``input_text``
block at the head of the user message content array and returns the ready-to-send JSON body.

The extraction flow mirrors the original MemoryExtractionService:
  - tolerant scan of raw conversation files
  - existing-memory manifest (mtime sorted, first 4096 bytes, max 200 files)
  - full verbatim extraction prompt with Read/Grep/Glob/Write/Edit tools
  - at most 5 tool turns, then MEMORY.md index rebuild
  - per-message cursor so repeated runs are incremental

A JSON-output fallback is provided for endpoints without function calling.
"""
from __future__ import annotations

import asyncio
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ._constants import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_MAX_TURNS,
    DEFAULT_RETRY_BACKOFF,
    INDEX_NAME,
    MAX_INDEX_LINES,
    MAX_INJECT_CHARS,
    MIN_NEW_MESSAGES,
    STATE_NAME,
)
from ._injection import (
    add_system_reminder,
    build_relevant_memories_block,
    extract_last_user_query,
    get_memory,
    inject_memory,
    inject_memory_messages,
    neutralize_reminder_block_content,
    neutralize_reminder_boundary_tags,
)
from ._llm import ToolCallUnsupported, extract_with_json, extract_with_tools
from ._parsers import scan_records
from ._paths import (
    estimate_tokens,
    load_state,
    locked,
    resolve_memory_dir,
    save_state,
)
from ._store import (
    build_extract_prompt,
    build_memory_manifest,
    rebuild_memory_index,
)
from . import prompts

import logging
logger = logging.getLogger("memory-evolution")


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #

def auto_save_memory(
    data_dir: str | os.PathLike,
    llm_url: str,
    llm_model: str,
    llm_key: str,
    memory_dir: str | os.PathLike | None = None,
    *,
    min_new_messages: int = MIN_NEW_MESSAGES,
    max_records: int = 5,
    max_turns: int = DEFAULT_MAX_TURNS,
    prefer_tools: bool = True,
    timeout: int = 120,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_backoff: float = DEFAULT_RETRY_BACKOFF,
) -> dict:
    """Scan raw conversations and create/update persistent memory files.

    Returns a summary dict. Repeated calls are incremental: only messages not
    yet recorded in the state file are sent to the LLM.
    """
    data_root = Path(data_dir).expanduser().resolve()
    if not data_root.is_dir():
        raise ValueError(f"data_dir is not a directory: {data_root}")
    memory_root = resolve_memory_dir(memory_dir)
    memory_root.mkdir(parents=True, exist_ok=True)

    stats: dict[str, Any] = {}
    with locked(memory_root / STATE_NAME):
        state = load_state(memory_root)
        records = scan_records(data_root, memory_root, state, min_new_messages, max_records)
        if not records:
            return {"records_processed": 0, "memories_written": 0, "message": "no new records",
                    "llm_calls": 0, "llm_seconds": 0.0, "llm_retries": 0}

        try:
            result = (extract_with_tools(
                records, memory_root, data_root, llm_url, llm_model, llm_key, max_turns,
                timeout=timeout, max_retries=max_retries, retry_backoff=retry_backoff, stats=stats,
            ) if prefer_tools else None)
        except ToolCallUnsupported:
            result = None
        if result is None:
            result = extract_with_json(
                records, memory_root, llm_url, llm_model, llm_key,
                timeout=timeout, max_retries=max_retries, retry_backoff=retry_backoff, stats=stats,
            )

        processed_list = list(state["processed"])
        seen = set(processed_list)
        for rec in records:
            for sid in rec["source_ids"]:
                if sid not in seen:
                    seen.add(sid)
                    processed_list.append(sid)
        state["processed"] = processed_list
        state["runs"].append({
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "records": len(records),
            "tool_writes": result["tool_writes"],
            "source_ids": [sid for rec in records for sid in rec["source_ids"]],
        })
        save_state(memory_root, state)

    return {
        "records_processed": len(records),
        "turns": result["turns"],
        "tool_writes": result["tool_writes"],
        "memories_written": len(result["tool_writes"]),
        "index_entries": result["index_entries"],
        "llm_calls": stats.get("llm_calls", 0),
        "llm_seconds": round(stats.get("llm_seconds", 0.0), 3),
        "llm_retries": stats.get("llm_retries", 0),
        "state_file": str(memory_root / STATE_NAME),
        "memory_dir": str(memory_root),
    }


def clear_memory(memory_dir: str | os.PathLike | None = None) -> dict:
    """Delete all memory files and reset the incremental cursor."""
    root = resolve_memory_dir(memory_dir)
    removed = []
    with locked(root / STATE_NAME):
        from ._store import iter_memory_files
        for path in iter_memory_files(root):
            removed.append(path.relative_to(root).as_posix())
            path.unlink()
        for path in (root / STATE_NAME, root / INDEX_NAME):
            if path.exists():
                path.unlink()
    return {"removed": removed, "memory_dir": str(root)}


def import_memory(
    text: str,
    llm_url: str,
    llm_model: str,
    llm_key: str,
    memory_dir: str | os.PathLike | None = None,
) -> dict:
    """Import external memory text through the same extraction flow."""
    import json
    root = resolve_memory_dir(memory_dir)
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "import.md"
        source.write_text(
            "---\nid: memory-import\nmessages:\n- role: user\n"
            + "\n".join("  " + line for line in ("content: " + json.dumps(text, ensure_ascii=False)).splitlines())
            + "\n---\n\n" + text,
            encoding="utf-8",
        )
        return auto_save_memory(tmp, llm_url, llm_model, llm_key, root, min_new_messages=1)


def get_extract_prompt(memory_dir: str | os.PathLike | None = None) -> str:
    """Return the full extraction-agent system prompt."""
    return build_extract_prompt(resolve_memory_dir(memory_dir))


def get_conversation_search_tool_description() -> str:
    """Return the conversation_search tool description."""
    return prompts.CONVERSATION_SEARCH_TOOL_DESCRIPTION


def get_import_profile_prompt() -> str:
    """Return the import profile prompt."""
    return prompts.IMPORT_PROFILE_PROMPT


def get_legacy_memory_prompt(memory_dir: str | os.PathLike | None = None) -> str:
    """Return the legacy memory system prompt."""
    root = resolve_memory_dir(memory_dir)
    index = (root / INDEX_NAME).read_text(encoding="utf-8", errors="replace") if (root / INDEX_NAME).exists() else ""
    if not index.strip():
        index = "(currently empty — create it when you first save a memory)"
    return (prompts.LEGACY_MEMORY_PROMPT_TEMPLATE
            .replace("<memoryDir>", str(root))
            .replace("<scope description>", "Scope: project-local memory for this working directory.")
            .replace('<MEMORY.md 内容；文件为空时为 "(currently empty — create it when you first save a memory)">', index.strip()))


# --------------------------------------------------------------------------- #
# async wrappers — Python 3.9+ (asyncio.to_thread)
# --------------------------------------------------------------------------- #

async def auto_save_memory_async(*args, **kwargs) -> dict:
    """Non-blocking auto_save_memory for FastAPI/asyncio applications."""
    return await asyncio.to_thread(auto_save_memory, *args, **kwargs)


async def get_memory_async(*args, **kwargs) -> str:
    """Non-blocking get_memory."""
    return await asyncio.to_thread(get_memory, *args, **kwargs)


async def inject_memory_async(*args, **kwargs) -> str:
    """Non-blocking inject_memory."""
    return await asyncio.to_thread(inject_memory, *args, **kwargs)


async def clear_memory_async(*args, **kwargs) -> dict:
    """Non-blocking clear_memory."""
    return await asyncio.to_thread(clear_memory, *args, **kwargs)


async def import_memory_async(*args, **kwargs) -> dict:
    """Non-blocking import_memory."""
    return await asyncio.to_thread(import_memory, *args, **kwargs)
