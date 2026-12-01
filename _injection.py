"""Context injection: insert memory reminders into LLM conversation bodies."""
from __future__ import annotations

import contextlib
import copy
import json
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import prompts
from ._constants import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_RETRY_BACKOFF,
    MAX_INDEX_LINES,
    MAX_INJECT_CHARS,
    STATE_NAME,
)
from ._llm import select_memories
from ._paths import estimate_tokens, locked, resolve_memory_dir
from ._store import (
    INDEX_NAME,
    build_memory_manifest,
    is_within,
    iter_memory_files,
)

logger = logging.getLogger("memory-evolution")

# --------------------------------------------------------------------------- #
# compiled patterns
# --------------------------------------------------------------------------- #

_REMINDER_OPENER_RE = re.compile(r"^<system-reminder\b[^>]*>")
_REMINDER_CLOSER = "</system-reminder>"
_REMINDER_CLOSER_RE = re.compile(r"</system-reminder>")
_QUERY_STRIP_RES = tuple(re.compile(p, re.S) for p in (
    r"<system-reminder[^>]*>[\s\S]*?</system-reminder>",
    r"<command-name>[\s\S]*?</command-name>",
    r"<local-command-stdout>[\s\S]*?</local-command-stdout>",
    r"<command-message>[\s\S]*?</command-message>",
))


# --------------------------------------------------------------------------- #
# tag neutralization
# --------------------------------------------------------------------------- #

def neutralize_reminder_boundary_tags(text: str) -> str:
    """Escape ``</system-reminder>`` tags to prevent injection."""
    if _REMINDER_CLOSER in text:
        return _REMINDER_CLOSER_RE.sub("&lt;/system-reminder&gt;", text)
    return text


def neutralize_reminder_block_content(text: str) -> str:
    """Port of MessageUtils.neutralizeReminderBlockContent.

    When the text is already wrapped in <system-reminder>...</system-reminder>,
    only the inner content is neutralized; the outer wrapper is preserved.
    """
    match = _REMINDER_OPENER_RE.match(text)
    trimmed = text.rstrip()
    if match and trimmed.endswith(_REMINDER_CLOSER):
        opener_len = match.end()
        close_start = len(trimmed) - len(_REMINDER_CLOSER)
        if close_start > opener_len:
            return (text[:opener_len]
                    + neutralize_reminder_boundary_tags(text[opener_len:close_start])
                    + text[close_start:])
        return text
    return neutralize_reminder_boundary_tags(text)


# --------------------------------------------------------------------------- #
# message helpers
# --------------------------------------------------------------------------- #

def is_user_message(message: Any) -> bool:
    """Return True if *message* is a user-role message dict."""
    return (isinstance(message, dict)
            and message.get("role") == "user"
            and message.get("type", "message") == "message")


def find_first_user_message(messages: list) -> dict | None:
    """Return the first user message, or None."""
    for message in messages:
        if is_user_message(message):
            return message
    return None


def find_last_user_message(messages: list) -> dict | None:
    """Return the last user message, or None."""
    for message in reversed(messages):
        if is_user_message(message):
            return message
    return None


def first_user_contains_role(messages: list, role: str) -> bool:
    """Port of MessageUtils.firstUserMessageContainsRole (anti-duplication)."""
    target = find_first_user_message(messages)
    if target is None:
        return False
    marker = f'data-role="{role}"'
    content = target.get("content")
    if isinstance(content, str):
        return marker in content
    if isinstance(content, list):
        return any(
            isinstance(block, dict)
            and block.get("type") in ("input_text", "text")
            and isinstance(block.get("text"), str)
            and marker in block["text"]
            for block in content
        )
    return False


def ensure_content_is_array(message: dict) -> None:
    """Convert a string ``content`` field to an ``input_text`` array."""
    if isinstance(message.get("content"), str):
        message["content"] = [{"type": "input_text", "text": message["content"]}]


# --------------------------------------------------------------------------- #
# system reminder insertion
# --------------------------------------------------------------------------- #

def add_system_reminder(
    messages: list,
    text: str,
    position: str = "last",
    *,
    neutralize: bool = True,
) -> bool:
    """Port of MessageUtils.addSystemReminder.

    ``position="first"`` targets the first user message (rules block),
    ``position="last"`` targets the last one (relevant memories).
    Returns True when the reminder was actually inserted.
    """
    target = (find_first_user_message(messages) if position == "first"
              else find_last_user_message(messages))
    if target is None:
        return False
    ensure_content_is_array(target)
    content = target.get("content")
    if not isinstance(content, list):
        return False
    value = neutralize_reminder_block_content(text) if neutralize else text
    content.insert(0, {"type": "input_text", "text": value})
    return True


# --------------------------------------------------------------------------- #
# user query extraction
# --------------------------------------------------------------------------- #

def extract_last_user_query(messages: list) -> str:
    """Port of MemoryContextInterceptor.extractLastUserQuery."""
    for message in reversed(messages):
        if not is_user_message(message):
            continue
        content = message.get("content")
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            text = "\n".join(
                str(block.get("text") or "")
                for block in content
                if isinstance(block, dict) and block.get("type") in ("input_text", "text")
            )
        else:
            continue
        for pattern in _QUERY_STRIP_RES:
            text = pattern.sub("", text)
        text = text.strip()
        if text:
            return text
    return ""


# --------------------------------------------------------------------------- #
# memory age
# --------------------------------------------------------------------------- #

def relative_age(path: Path) -> tuple[str, int]:
    """Return a human-readable age label and the age in days."""
    days = max(0, int((datetime.now(timezone.utc).timestamp() - path.stat().st_mtime) // 86400))
    if days == 0:
        label = "today"
    elif days == 1:
        label = "1 day ago"
    else:
        label = f"{days} days ago"
    return label, days


# --------------------------------------------------------------------------- #
# memory block builders
# --------------------------------------------------------------------------- #

def get_memory(
    memory_dir: str | os.PathLike | None = None,
    *,
    query: str | None = None,
    llm_url: str | None = None,
    llm_model: str | None = None,
    llm_key: str | None = None,
    include_files: bool = True,
    max_index_lines: int = MAX_INDEX_LINES,
    max_chars: int = MAX_INJECT_CHARS,
    max_tokens: int | None = None,
    timeout: int = 120,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_backoff: float = DEFAULT_RETRY_BACKOFF,
    stats: dict | None = None,
    wrap: bool = True,
    legacy: bool = False,
    snapshot_status: str | None = None,
    snapshot_dir: str | None = None,
) -> str:
    """Build the memory block to insert into a conversation system prompt.

    By default this returns the typed-memory system reminder,
    followed by the MEMORY.md index and (optionally) the memory bodies.
    """
    root = resolve_memory_dir(memory_dir)

    wanted: set[str] | None = None
    if include_files and query and llm_url and llm_model:
        try:
            wanted = set(select_memories(
                query, root, llm_url, llm_model, llm_key or "",
                timeout=timeout, max_retries=max_retries,
                retry_backoff=retry_backoff, stats=stats,
            ))
        except Exception as exc:
            logger.warning("memory selection failed, keeping full index: %s", exc)

    lock_ctx = locked(root / STATE_NAME) if root.exists() else contextlib.nullcontext()
    with lock_ctx:
        index_path = root / INDEX_NAME
        index_text = index_path.read_text(encoding="utf-8", errors="replace").strip() if index_path.exists() else ""
        if not index_text:
            index_text = "(currently empty — create it when you first save a memory)"
        index_text = "\n".join(index_text.splitlines()[:max_index_lines])

        if legacy:
            scope = "Scope: project-local memory for this working directory."
            text = prompts.LEGACY_MEMORY_PROMPT_TEMPLATE
            text = text.replace("<memoryDir>", str(root)).replace("<scope description>", scope)
            text = text.replace('<MEMORY.md 内容；文件为空时为 "(currently empty — create it when you first save a memory)">', index_text)
            if snapshot_status == "initialized":
                text += "\nYour memory was just initialized from the project's shared snapshot."
            elif snapshot_status == "pending-update" and snapshot_dir:
                text += f"\nA newer project memory snapshot exists at {snapshot_dir}; review it and merge anything useful into your memory."
        else:
            text = prompts.TYPED_MEMORY_PROMPT_TEMPLATE
            text = text.replace("<displayName>", "Memory").replace("<memoryDir>", str(root))
            text += "\n\n## MEMORY.md\n" + index_text

        if include_files:
            selected = iter_memory_files(root)
            if wanted is not None:
                matched = [
                    p for p in selected
                    if p.relative_to(root).as_posix() in wanted
                    or p.name in wanted
                    or p.stem in wanted
                ]
                if matched:
                    selected = matched
                else:
                    logger.warning("memory selector matched no files; keeping full index")

            def cost(value: str) -> int:
                return estimate_tokens(value) if max_tokens is not None else len(value)

            budget = ((max_tokens - estimate_tokens(text)) if max_tokens is not None
                      else (max_chars - len(text)))
            if budget <= 0 and max_tokens is not None:
                logger.warning("base memory prompt alone exceeds max_tokens=%d (%d tokens)",
                               max_tokens, estimate_tokens(text))
            for path in selected:
                if budget <= 0:
                    break
                rel = path.relative_to(root).as_posix()
                try:
                    body = path.read_text(encoding="utf-8", errors="replace").strip()
                    days = int((datetime.now(timezone.utc).timestamp() - path.stat().st_mtime) // 86400)
                except FileNotFoundError:
                    continue
                section = f"\n\n### {rel}\n{body}"
                if days >= 1:
                    section += "\n\n" + prompts.FRESHNESS_REMINDER_TEMPLATE.replace("<N>", str(days))
                size = cost(section)
                if size > budget:
                    logger.warning("skipping memory file %s: %d > %d remaining budget (whole-file drop)",
                                   rel, size, budget)
                    continue
                text += section
                budget -= size

    if wrap:
        return f'<system-reminder data-role="memory">\n{text}\n</system-reminder>'
    return text


def build_relevant_memories_block(
    memory_dir: str | os.PathLike | None,
    query: str,
    llm_url: str,
    llm_model: str,
    llm_key: str,
    *,
    max_chars: int = MAX_INJECT_CHARS,
    max_tokens: int | None = None,
    timeout: int = 120,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_backoff: float = DEFAULT_RETRY_BACKOFF,
    stats: dict | None = None,
) -> str:
    """Port of getRelevantMemoriesContent: selected files, no typed rules."""
    root = resolve_memory_dir(memory_dir)
    if not query or not llm_url or not llm_model:
        return ""
    try:
        wanted = set(select_memories(
            query, root, llm_url, llm_model, llm_key or "",
            timeout=timeout, max_retries=max_retries,
            retry_backoff=retry_backoff, stats=stats,
        ))
    except Exception as exc:
        logger.warning("relevant memory selection failed: %s", exc)
        return ""
    if not wanted:
        logger.debug("memory selector returned no files for query: %s", query[:120])
        return ""
    header = ("\n## Relevant memories for this query\n\n"
              "The following memories were automatically selected as relevant to your current task:\n\n")

    def cost(value: str) -> int:
        return estimate_tokens(value) if max_tokens is not None else len(value)

    parts: list[str] = []
    budget = ((max_tokens - estimate_tokens(header)) if max_tokens is not None
              else (max_chars - len(header)))
    lock_ctx = locked(root / STATE_NAME) if root.exists() else contextlib.nullcontext()
    with lock_ctx:
        for path in iter_memory_files(root):
            if budget <= 0:
                break
            rel = path.relative_to(root).as_posix()
            if not (rel in wanted or path.name in wanted or path.stem in wanted):
                continue
            try:
                label, days = relative_age(path)
                body = path.read_text(encoding="utf-8", errors="replace").strip()
            except FileNotFoundError:
                continue
            section = f"### {path.name} ({label})\n\n{body}"
            if days >= 1:
                section += "\n\n> " + prompts.FRESHNESS_REMINDER_TEMPLATE.replace("<N>", str(days))
            size = cost(section)
            if size > budget:
                logger.warning("skipping relevant memory %s: %d > %d remaining budget", rel, size, budget)
                continue
            parts.append(section)
            budget -= size
    if not parts:
        return ""
    joined = "\n\n---\n\n".join(parts)
    return f'<system-reminder data-role="memory">\n{header}{joined}\n</system-reminder>'


# --------------------------------------------------------------------------- #
# inject_memory_messages / inject_memory
# --------------------------------------------------------------------------- #

def inject_memory_messages(
    input_json_text: str | list | dict,
    memory_dir: str | os.PathLike | None = None,
    *,
    query: str | None = None,
    include_files: bool = True,
    relevant: bool = False,
    llm_url: str | None = None,
    llm_model: str | None = None,
    llm_key: str | None = None,
    position: str = "first",
    max_index_lines: int = MAX_INDEX_LINES,
    max_chars: int = MAX_INJECT_CHARS,
    max_tokens: int | None = None,
    timeout: int = 120,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_backoff: float = DEFAULT_RETRY_BACKOFF,
    stats: dict | None = None,
    wrap: bool = True,
    legacy: bool = False,
    neutralize: bool = True,
) -> tuple[list | dict, list[dict]]:
    """Inject memory into a message body and return (body, injection report)."""
    if isinstance(input_json_text, (bytes, bytearray)):
        input_json_text = bytes(input_json_text).decode("utf-8", errors="replace")
    if isinstance(input_json_text, str):
        try:
            data = json.loads(input_json_text)
        except Exception as exc:
            raise ValueError(f"input_json_text is not valid JSON: {exc}") from exc
    else:
        data = copy.deepcopy(input_json_text)
    if isinstance(data, dict):
        container = data
        messages = data.get("messages")
        if not isinstance(messages, list):
            raise ValueError("input JSON object must contain a 'messages' array")
    elif isinstance(data, list):
        container = None
        messages = data
    else:
        raise ValueError("input_json_text must be a JSON array or an object with 'messages'")

    user_query = query or extract_last_user_query(messages)
    report: list[dict] = []

    if first_user_contains_role(messages, "memory"):
        report.append({"position": position, "skipped": "first user already has data-role=memory"})
    else:
        reminder = get_memory(
            memory_dir,
            include_files=include_files,
            max_index_lines=max_index_lines,
            max_chars=max_chars,
            max_tokens=max_tokens,
            timeout=timeout,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
            stats=stats,
            wrap=wrap,
            legacy=legacy,
        )
        inserted = add_system_reminder(messages, reminder, position, neutralize=neutralize)
        report.append({"position": position, "inserted": inserted, "chars": len(reminder)})

    if relevant and user_query:
        block = build_relevant_memories_block(
            memory_dir, user_query, llm_url or "", llm_model or "", llm_key or "",
            max_chars=max_chars, max_tokens=max_tokens, timeout=timeout,
            max_retries=max_retries, retry_backoff=retry_backoff, stats=stats,
        )
        inserted = bool(block) and add_system_reminder(messages, block, "last", neutralize=neutralize)
        report.append({"position": "last", "inserted": inserted, "chars": len(block)})

    if container is not None:
        container["messages"] = messages
        return container, report
    return messages, report


def inject_memory(
    input_json_text: str | list | dict,
    memory_dir: str | os.PathLike | None = None,
    *,
    query: str | None = None,
    include_files: bool = True,
    relevant: bool = False,
    llm_url: str | None = None,
    llm_model: str | None = None,
    llm_key: str | None = None,
    position: str = "first",
    max_index_lines: int = MAX_INDEX_LINES,
    max_chars: int = MAX_INJECT_CHARS,
    max_tokens: int | None = None,
    timeout: int = 120,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_backoff: float = DEFAULT_RETRY_BACKOFF,
    stats: dict | None = None,
    wrap: bool = True,
    legacy: bool = False,
    neutralize: bool = True,
) -> str:
    """Return the JSON message body with memory reminders injected.

    The typed-memory reminder is unshifted as an ``input_text`` block into
    the first user message, and when ``relevant=True`` selected memories are
    unshifted into the last one.

    ``input_json_text`` accepts either a JSON string, a list of messages, or an
    object with a ``messages`` array (other keys are preserved). The return
    value is always a JSON string ready to send to the LLM.
    """
    body, _ = inject_memory_messages(
        input_json_text, memory_dir, query=query, include_files=include_files,
        relevant=relevant, llm_url=llm_url, llm_model=llm_model, llm_key=llm_key,
        position=position, max_index_lines=max_index_lines, max_chars=max_chars,
        max_tokens=max_tokens, timeout=timeout, max_retries=max_retries,
        retry_backoff=retry_backoff, stats=stats,
        wrap=wrap, legacy=legacy, neutralize=neutralize,
    )
    return json.dumps(body, ensure_ascii=False)
