"""Unit tests for paths, atomic file locking, token estimation, and memory store."""
from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path

from .._constants import INDEX_NAME, STATE_NAME
from .._paths import (
    atomic_write_text,
    estimate_tokens,
    load_state,
    locked,
    resolve_memory_dir,
    save_state,
)
from .._store import (
    build_conversation_prompt,
    build_extract_prompt,
    build_memory_manifest,
    is_within,
    iter_memory_files,
    normalize_memory_file,
    rebuild_memory_index,
    write_memory_text,
)


class TestPathsAndLock(unittest.TestCase):
    def test_resolve_memory_dir_stateless(self):
        p1 = resolve_memory_dir("/tmp/test_dir_1")
        p2 = resolve_memory_dir("/tmp/test_dir_2")
        self.assertEqual(p1, Path("/tmp/test_dir_1").resolve())
        self.assertEqual(p2, Path("/tmp/test_dir_2").resolve())

    def test_locked_creation_and_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_file = Path(tmp) / "state.json"
            lock_file = Path(tmp) / "state.json.lock"

            self.assertFalse(lock_file.exists())
            with locked(state_file):
                self.assertTrue(lock_file.exists())
                # Verify lock file has PID content
                pid = lock_file.read_text(encoding="utf-8").strip()
                self.assertEqual(pid, str(os.getpid()))
            self.assertFalse(lock_file.exists())

    def test_locked_stale_lock_removal(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_file = Path(tmp) / "state.json"
            lock_file = Path(tmp) / "state.json.lock"

            # Create an artificially old lock file
            lock_file.write_text("99999", encoding="utf-8")
            old_time = time.time() - 400.0  # > LOCK_STALE_SECONDS (300)
            os.utime(lock_file, (old_time, old_time))

            # Acquiring the lock should remove stale lock and succeed
            with locked(state_file):
                self.assertTrue(lock_file.exists())
            self.assertFalse(lock_file.exists())

    def test_estimate_tokens(self):
        self.assertEqual(estimate_tokens(""), 0)
        # English: ~4 chars per token
        tok_en = estimate_tokens("hello world!")
        self.assertTrue(1 <= tok_en <= 4)
        # Chinese: ~1 token per char
        tok_zh = estimate_tokens("你好新世界")
        self.assertTrue(tok_zh >= 5)

    def test_state_persistence_and_eviction(self):
        with tempfile.TemporaryDirectory() as tmp:
            mem_dir = Path(tmp)
            state = load_state(mem_dir)
            self.assertEqual(state["processed"], [])

            # Simulate adding > 50000 entries
            state["processed"] = [f"id-{i}" for i in range(50010)]
            save_state(mem_dir, state)

            loaded = load_state(mem_dir)
            self.assertEqual(len(loaded["processed"]), 50000)
            # Ensure oldest 10 were evicted
            self.assertEqual(loaded["processed"][0], "id-10")

    def test_atomic_write_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "sub" / "file.txt"
            atomic_write_text(target, "hello atomic")
            self.assertEqual(target.read_text(encoding="utf-8"), "hello atomic")
            # Ensure no leftover temp files
            self.assertEqual([p.name for p in target.parent.iterdir()], ["file.txt"])

    def test_auto_save_preserves_processed_order(self):
        import json
        from unittest.mock import patch
        from ..core import auto_save_memory

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            mem_dir = Path(tmp) / "mem"
            data_dir.mkdir()
            (data_dir / "conv.json").write_text(json.dumps({
                "messages": [
                    {"id": "z-first", "role": "user", "content": "hi"},
                    {"id": "a-second", "role": "assistant", "content": "hello"},
                ]
            }), encoding="utf-8")

            with patch("memory_evolution.core.extract_with_tools", return_value={"turns": 1, "tool_writes": [], "index_entries": 0}):
                auto_save_memory(data_dir, "http://mock", "model", "key", memory_dir=mem_dir)

            state = load_state(mem_dir)
            self.assertEqual(state["processed"], ["z-first", "a-second"])


class TestStore(unittest.TestCase):
    def test_is_within(self):
        root = Path("/tmp/memory").resolve()
        sub = root / "topics" / "test.md"
        outside = Path("/tmp/other/test.md").resolve()
        self.assertTrue(is_within(sub, root))
        self.assertFalse(is_within(outside, root))

    def test_write_memory_text_security(self):
        with tempfile.TemporaryDirectory() as tmp:
            mem_dir = Path(tmp)
            # Outside write blocked
            err1 = write_memory_text(mem_dir, "../escape.md", "content")
            self.assertIn("ERROR", err1)
            # Non-md write blocked
            err2 = write_memory_text(mem_dir, "malicious.sh", "content")
            self.assertIn("ERROR", err2)
            # Valid write
            ok = write_memory_text(mem_dir, "topics/user_pref.md", "---\nname: pref\ntype: user\n---\nBody")
            self.assertTrue(ok.startswith("OK"))
            self.assertTrue((mem_dir / "topics/user_pref.md").exists())

    def test_rebuild_memory_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            mem_dir = Path(tmp)
            write_memory_text(mem_dir, "user_role.md", "---\nname: Role\ndescription: Data Scientist\ntype: user\n---\nData")
            write_memory_text(mem_dir, "feedback_db.md", "---\nname: DB Rule\ndescription: No mock in test\ntype: feedback\n---\nRule")

            count = rebuild_memory_index(mem_dir)
            self.assertEqual(count, 2)
            index_text = (mem_dir / INDEX_NAME).read_text(encoding="utf-8")
            self.assertIn("Role", index_text)
            self.assertIn("DB Rule", index_text)
            self.assertIn("Data Scientist", index_text)

    def test_build_extract_prompt_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            mem_dir = Path(tmp)
            write_memory_text(mem_dir, "user_role.md", "---\nname: Role\ndescription: Data Scientist\ntype: user\n---\nData")
            prompt = build_extract_prompt(mem_dir)
            self.assertIn("user_role.md", prompt)
            self.assertIn("Data Scientist", prompt)


if __name__ == "__main__":
    unittest.main()
