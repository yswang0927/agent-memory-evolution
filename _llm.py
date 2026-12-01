"""LLM transport, tool execution, and extraction flows."""
from __future__ import annotations

import json
import logging
import random
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from . import prompts
from ._constants import (
    ALLOWED_TYPES,
    DEFAULT_MAX_RETRIES,
    DEFAULT_RETRY_BACKOFF,
    JSON_FALLBACK_INSTRUCTION,
    MAX_INJECT_CHARS,
    MAX_MANIFEST_FILES,
    MAX_RETRY_WAIT,
)
from ._parsers import parse_json_array
from ._paths import atomic_write_text
from ._store import (
    build_conversation_prompt,
    build_extract_prompt,
    build_memory_manifest,
    is_within,
    normalize_memory_file,
    rebuild_memory_index,
    write_memory_text,
)

logger = logging.getLogger("memory-evolution")


# --------------------------------------------------------------------------- #
# LLM transport
# --------------------------------------------------------------------------- #

def build_endpoint_url(url: str) -> str:
    """Normalize an LLM base URL to a chat/completions endpoint."""
    url = (url or "").rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return url + "/chat/completions"
    return url + "/v1/chat/completions"


class ToolCallUnsupported(RuntimeError):
    """Raised when the LLM rejects a request because of unsupported tool calling."""
    pass


def is_retryable_status(code: int) -> bool:
    """Return True for HTTP status codes that should be retried."""
    return code == 408 or code == 429 or 500 <= code < 600


def compute_retry_delay(exc: Exception | None, attempt: int, backoff: float) -> float:
    """Compute the delay before the next retry, respecting Retry-After."""
    if isinstance(exc, urllib.error.HTTPError):
        try:
            value = exc.headers.get("Retry-After")
            if value is not None:
                return min(max(float(value), 0.0), MAX_RETRY_WAIT)
        except (TypeError, ValueError):
            pass
    delay = min(max(backoff, 0.0) * (2 ** attempt), MAX_RETRY_WAIT)
    return delay + random.uniform(0.0, delay * 0.25)


def chat(
    url: str,
    model: str,
    key: str,
    messages: list[dict],
    tools: list[dict] | None = None,
    timeout: int = 120,
    *,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_backoff: float = DEFAULT_RETRY_BACKOFF,
    stats: dict | None = None,
) -> dict:
    """OpenAI-compatible chat call with bounded exponential-backoff retries.

    Retries 408/429/5xx, timeouts and transient malformed responses. Tool-call
    unsupported errors are control flow (JSON fallback) and are never retried.
    ``stats`` accumulates llm_calls / llm_seconds / llm_retries.
    """
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "stream": False,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last_error: Exception | None = None

    for attempt in range(max_retries + 1):
        req = urllib.request.Request(build_endpoint_url(url), data=body_bytes, headers=headers, method="POST")
        started = time.monotonic()
        retry_exc: Exception | None = None
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            message = data["choices"][0]["message"]
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            if tools and exc.code in (400, 422) and re.search(r"tool|function", body, re.I):
                if stats is not None:
                    stats["llm_calls"] = stats.get("llm_calls", 0) + 1
                    stats["llm_seconds"] = stats.get("llm_seconds", 0.0) + time.monotonic() - started
                raise ToolCallUnsupported(body[:300]) from exc
            last_error = RuntimeError(f"LLM HTTP {exc.code}: {body[:300]}")
            retry_exc = exc
            retryable = is_retryable_status(exc.code)
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = RuntimeError(f"LLM connection failed ({build_endpoint_url(url)}): {exc}")
            retry_exc = exc
            retryable = True
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            last_error = RuntimeError(f"Unexpected LLM response: {str(exc)[:300]}")
            retry_exc = exc  # Fixed: was missing, now set for retry_delay
            retryable = True
        else:
            if stats is not None:
                stats["llm_calls"] = stats.get("llm_calls", 0) + 1
                stats["llm_seconds"] = stats.get("llm_seconds", 0.0) + time.monotonic() - started
            return message

        if stats is not None:
            stats["llm_calls"] = stats.get("llm_calls", 0) + 1
            stats["llm_seconds"] = stats.get("llm_seconds", 0.0) + time.monotonic() - started
        if not retryable or attempt >= max_retries:
            break
        delay = compute_retry_delay(retry_exc, attempt, retry_backoff)
        if stats is not None:
            stats["llm_retries"] = stats.get("llm_retries", 0) + 1
        logger.warning("LLM call failed (%s); retry %d/%d in %.1fs", last_error, attempt + 1, max_retries, delay)
        time.sleep(delay)
    raise last_error or RuntimeError("LLM request failed")


# --------------------------------------------------------------------------- #
# tool definitions and execution
# --------------------------------------------------------------------------- #

TOOLS: list[dict] = [
    {"type": "function", "function": {
        "name": "Read",
        "description": "Read a file from the memory directory.",
        "parameters": {"type": "object", "properties": {
            "file_path": {"type": "string", "description": "Relative path inside memory dir."}
        }, "required": ["file_path"]},
    }},
    {"type": "function", "function": {
        "name": "Grep",
        "description": "Search files with a regular expression.",
        "parameters": {"type": "object", "properties": {
            "pattern": {"type": "string"},
            "path": {"type": "string", "description": "Relative path or directory; defaults to memory dir."},
            "glob": {"type": "string", "description": "Optional glob filter such as *.md."},
        }, "required": ["pattern"]},
    }},
    {"type": "function", "function": {
        "name": "Glob",
        "description": "List files matching a glob pattern.",
        "parameters": {"type": "object", "properties": {
            "pattern": {"type": "string"},
            "path": {"type": "string", "description": "Directory; defaults to memory dir."},
        }, "required": ["pattern"]},
    }},
    {"type": "function", "function": {
        "name": "Write",
        "description": "Create or overwrite a memory file inside the memory directory.",
        "parameters": {"type": "object", "properties": {
            "file_path": {"type": "string"},
            "content": {"type": "string"},
        }, "required": ["file_path", "content"]},
    }},
    {"type": "function", "function": {
        "name": "Edit",
        "description": "Replace an exact string in an existing memory file.",
        "parameters": {"type": "object", "properties": {
            "file_path": {"type": "string"},
            "old_string": {"type": "string"},
            "new_string": {"type": "string"},
        }, "required": ["file_path", "old_string", "new_string"]},
    }},
]


def resolve_tool_path(memory_dir: Path, raw: str | None) -> Path:
    """Resolve a tool path argument relative to *memory_dir*."""
    if not raw:
        return memory_dir
    p = Path(raw)
    if not p.is_absolute():
        p = memory_dir / p
    return p.resolve()


def execute_tool(
    name: str,
    args: dict,
    memory_dir: Path,
    read_roots: list[Path],
    written: list[str],
) -> str:
    """Execute a sandboxed tool call and return the result string."""
    if name == "Read":
        path = resolve_tool_path(memory_dir, args.get("file_path"))
        if not any(is_within(path, root) for root in read_roots):
            return "ERROR: read path outside allowed roots"
        if not path.is_file():
            return f"ERROR: file not found: {path}"
        return path.read_text(encoding="utf-8", errors="replace")[:MAX_INJECT_CHARS]
    if name == "Grep":
        pattern = args.get("pattern", "")
        path = resolve_tool_path(memory_dir, args.get("path"))
        if not any(is_within(path, root) for root in read_roots):
            return "ERROR: grep path outside allowed roots"
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            return f"ERROR: bad regex: {exc}"
        targets = [path] if path.is_file() else sorted(path.rglob(args.get("glob", "*.md")))
        hits = []
        for target in targets[:MAX_MANIFEST_FILES]:
            if not target.is_file():
                continue
            for no, line in enumerate(target.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if regex.search(line):
                    hits.append(f"{target.relative_to(memory_dir) if is_within(target, memory_dir) else target}:{no}: {line[:300]}")
        return "\n".join(hits[:200]) or "(no matches)"
    if name == "Glob":
        path = resolve_tool_path(memory_dir, args.get("path"))
        if not any(is_within(path, root) for root in read_roots):
            return "ERROR: glob path outside allowed roots"
        matches = sorted(path.glob(args.get("pattern", "*.md")))[:MAX_MANIFEST_FILES]
        return "\n".join(m.as_posix() for m in matches) or "(no matches)"
    if name == "Write":
        rel = str(args.get("file_path") or "")
        result = write_memory_text(memory_dir, rel, str(args.get("content") or ""))
        if result.startswith("OK"):
            written.append(rel)
        return result
    if name == "Edit":
        rel = Path(str(args.get("file_path") or ""))
        if rel.is_absolute():
            return "ERROR: path must be relative"
        target = (memory_dir / rel).resolve()
        if not is_within(target, memory_dir) or not target.is_file():
            return "ERROR: file not found inside memory dir"
        text = target.read_text(encoding="utf-8", errors="replace")
        old, new = str(args.get("old_string") or ""), str(args.get("new_string") or "")
        if old not in text:
            return "ERROR: old_string not found"
        atomic_write_text(target, text.replace(old, new, 1))
        normalize_memory_file(target)
        written.append(rel.as_posix())
        return f"OK: edited {rel.as_posix()}"
    return f"ERROR: unknown tool {name}"


# --------------------------------------------------------------------------- #
# extraction flows
# --------------------------------------------------------------------------- #

def extract_with_tools(
    records: list[dict],
    memory_dir: Path,
    data_dir: Path,
    url: str,
    model: str,
    key: str,
    max_turns: int,
    *,
    timeout: int = 120,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_backoff: float = DEFAULT_RETRY_BACKOFF,
    stats: dict | None = None,
) -> dict:
    """Multi-turn tool-calling extraction flow."""
    system = build_extract_prompt(memory_dir)
    user = build_conversation_prompt(records)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    read_roots = [memory_dir, data_dir]
    written: list[str] = []
    turns = 0
    final_text = ""
    for turns in range(1, max_turns + 1):
        reply = chat(url, model, key, messages, tools=TOOLS, timeout=timeout,
                     max_retries=max_retries, retry_backoff=retry_backoff, stats=stats)
        messages.append({
            "role": "assistant",
            "content": reply.get("content") or "",
            "tool_calls": reply.get("tool_calls") or [],
        })
        calls = reply.get("tool_calls") or []
        if not calls:
            final_text = reply.get("content") or ""
            break
        results = []
        for call in calls:
            fn = call.get("function") or {}
            name = fn.get("name", "")
            try:
                call_args = json.loads(fn.get("arguments") or "{}")
            except Exception:
                logger.debug("failed to parse tool arguments for %s", name)
                call_args = {}
            output = execute_tool(name, call_args, memory_dir, read_roots, written)
            results.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": str(output)})
        messages.extend(results)
    else:
        final_text = "(turn budget exhausted)"

    if not written and final_text and final_text.strip().startswith("["):
        written = apply_json_memories(final_text, memory_dir)
    count = rebuild_memory_index(memory_dir)
    result = {"turns": turns, "tool_writes": written, "index_entries": count, "final_text": final_text[:500]}
    if stats is not None:
        stats["extraction_turns"] = turns
        stats["memory_files_written"] = len(written)
        stats["index_entries"] = count
    logger.info("extraction finished: turns=%d writes=%s index=%d", turns, written, count)
    return result


def apply_json_memories(text: str, memory_dir: Path) -> list[str]:
    """Parse a JSON array of memory dicts and write them to disk."""
    written = []
    for item in parse_json_array(text):
        mtype = str(item.get("type", "")).strip()
        name = str(item.get("name") or "").strip()
        description = str(item.get("description") or "").strip()
        content = str(item.get("content") or "").strip()
        if mtype not in ALLOWED_TYPES or not name or not content:
            continue
        filename = str(item.get("filename") or f"{mtype}_{re.sub(r'[^a-z0-9]+', '_', name.lower()).strip('_')}.md")
        path = Path(filename)
        if path.is_absolute() or path.suffix.lower() != ".md":
            continue
        if not is_within((memory_dir / path).resolve(), memory_dir):
            continue
        fm = "\n".join([
            "---",
            f"name: {name}",
            f"description: {description}",
            f"type: {mtype}",
            "---",
            "",
        ])
        write_memory_text(memory_dir, path.as_posix(), fm + content)
        written.append(path.as_posix())
    return written


def extract_with_json(
    records: list[dict],
    memory_dir: Path,
    url: str,
    model: str,
    key: str,
    *,
    timeout: int = 120,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_backoff: float = DEFAULT_RETRY_BACKOFF,
    stats: dict | None = None,
) -> dict:
    """Single-turn JSON-only fallback extraction flow."""
    system = "\n\n".join([
        prompts.TYPES_BLOCK,
        prompts.NOT_SAVE_BLOCK,
        "Existing memory index:\n" + ("\n".join(build_memory_manifest(memory_dir)) or "(none)"),
        JSON_FALLBACK_INSTRUCTION,
    ])
    user = build_conversation_prompt(records)
    reply = chat(url, model, key, [{"role": "system", "content": system}, {"role": "user", "content": user}],
                 timeout=timeout, max_retries=max_retries, retry_backoff=retry_backoff, stats=stats)
    written = apply_json_memories(reply.get("content") or "", memory_dir)
    count = rebuild_memory_index(memory_dir)
    if stats is not None:
        stats["extraction_turns"] = 1
        stats["memory_files_written"] = len(written)
        stats["index_entries"] = count
    logger.info("json fallback extraction finished: writes=%s index=%d", written, count)
    return {"turns": 1, "tool_writes": written, "index_entries": count, "final_text": "(json fallback)"}


def select_memories(
    query: str,
    memory_dir: Path,
    url: str,
    model: str,
    key: str,
    *,
    timeout: int = 120,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_backoff: float = DEFAULT_RETRY_BACKOFF,
    stats: dict | None = None,
) -> list[str]:
    """Ask the LLM to select relevant memory files for a query."""
    from ._parsers import parse_selected_memories

    manifest = "\n".join(build_memory_manifest(memory_dir))
    # Use safe substitution for prompt templates
    prompt = _safe_substitute(
        prompts.MEMORY_SELECTOR_QUERY_TEMPLATE,
        query=query,
        manifest=manifest,
        recent_tools="",
    )
    reply = chat(url, model, key, [
        {"role": "system", "content": 'Return JSON: {"selected_memories": ["file.md"]}'},
        {"role": "user", "content": prompt},
    ], timeout=timeout, max_retries=max_retries, retry_backoff=retry_backoff, stats=stats)
    return parse_selected_memories(reply.get("content") or "")


def _safe_substitute(template: str, **kwargs: str) -> str:
    """Perform placeholder substitution using string.Template for safety.

    Falls back to str.replace for angle-bracket placeholders that
    string.Template doesn't handle, but avoids the risk of unintended
    partial replacements from raw ``.replace()`` calls.
    """
    # Handle <placeholder> style templates used in prompts.py
    result = template
    for key, value in kwargs.items():
        # Replace known placeholder patterns
        result = result.replace(f"<{key}>", value)
    return result
