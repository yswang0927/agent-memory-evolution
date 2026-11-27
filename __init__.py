"""
Quick start:
    from memory_evolution import auto_save_memory, inject_memory

    auto_save_memory("./conversations", "http://127.0.0.1:8001/v1", "auto", "sk-...")
    body = inject_memory('[{"role":"user","content":"..."}]')
    # json.loads(body) is ready to POST to the LLM chat/completions endpoint

All prompts are verbatim from the Electron bundle and live in ``prompts.py``.
"""
from .core import (
    auto_save_memory,
    auto_save_memory_async,
    clear_memory,
    clear_memory_async,
    estimate_tokens,
    get_conversation_search_tool_description,
    get_extract_prompt,
    get_import_profile_prompt,
    get_legacy_memory_prompt,
    get_memory,
    get_memory_async,
    import_memory,
    import_memory_async,
    inject_memory,
    inject_memory_async,
    inject_memory_messages,
    add_system_reminder,
    build_relevant_memories_block,
    extract_last_user_query,
    neutralize_reminder_block_content,
    neutralize_reminder_boundary_tags,
    rebuild_memory_index,
    build_extract_prompt,
    build_memory_manifest,
)

__all__ = [
    "auto_save_memory",
    "auto_save_memory_async",
    "get_memory",
    "get_memory_async",
    "inject_memory",
    "inject_memory_async",
    "clear_memory",
    "clear_memory_async",
    "import_memory",
    "import_memory_async",
    "estimate_tokens",
    "inject_memory_messages",
    "add_system_reminder",
    "build_relevant_memories_block",
    "extract_last_user_query",
    "neutralize_reminder_block_content",
    "neutralize_reminder_boundary_tags",
    "get_extract_prompt",
    "build_extract_prompt",
    "build_memory_manifest",
    "rebuild_memory_index",
    "get_conversation_search_tool_description",
    "get_import_profile_prompt",
    "get_legacy_memory_prompt",
]
