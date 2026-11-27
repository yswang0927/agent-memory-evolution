"""Shared constants used across the memory_evolution package."""
from __future__ import annotations

INDEX_NAME = "MEMORY.md"
STATE_NAME = ".memory_evolution_state.json"
ALLOWED_TYPES = {"user", "feedback", "project", "reference"}
MIN_NEW_MESSAGES = 2
MAX_RECORD_MESSAGES = 40
MAX_MANIFEST_FILES = 200
MAX_MANIFEST_BYTES = 4096
MAX_INDEX_LINES = 200
MAX_INJECT_CHARS = 30000
DEFAULT_MAX_TURNS = 5
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BACKOFF = 0.5
MAX_RETRY_WAIT = 30.0
LOCK_TIMEOUT_SECONDS = 30.0
LOCK_STALE_SECONDS = 300.0

# Maximum number of processed message IDs to keep in state.
# When exceeded, the oldest entries are evicted.
MAX_PROCESSED_IDS = 50000

JSON_FALLBACK_INSTRUCTION = """COMPATIBILITY MODE (endpoint has no tool calling):
Return ONE JSON array and nothing else. Each element:
{"filename": "user_role.md", "name": "...", "description": "...", "type": "user|feedback|project|reference", "content": "..."}
Apply the memory types and exclusions above. Check the existing index below and update rather than duplicate.
Return [] if nothing is worth saving.
"""
