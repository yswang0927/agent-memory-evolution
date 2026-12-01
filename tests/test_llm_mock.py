"""Unit tests with mocked LLM transport and tool execution."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from .._constants import INDEX_NAME
from .._llm import (
    ToolCallUnsupported,
    apply_json_memories,
    chat,
    compute_retry_delay,
    execute_tool,
    extract_with_json,
    extract_with_tools,
    is_retryable_status,
    select_memories,
)
from .._store import write_memory_text


class TestLLMTools(unittest.TestCase):
    def test_execute_tool_read_and_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            mem_dir = Path(tmp)
            read_roots = [mem_dir]
            written = []

            # Write tool
            w_res = execute_tool("Write", {"file_path": "user_role.md", "content": "role: engineer"}, mem_dir, read_roots, written)
            self.assertTrue(w_res.startswith("OK"))
            self.assertEqual(written, ["user_role.md"])

            # Read tool
            r_res = execute_tool("Read", {"file_path": "user_role.md"}, mem_dir, read_roots, written)
            self.assertIn("role: engineer", r_res)

            # Edit tool
            e_res = execute_tool("Edit", {"file_path": "user_role.md", "old_string": "engineer", "new_string": "lead engineer"}, mem_dir, read_roots, written)
            self.assertTrue(e_res.startswith("OK"))
            self.assertIn("user_role.md", written)

            # Read again to verify edit
            r_res2 = execute_tool("Read", {"file_path": "user_role.md"}, mem_dir, read_roots, written)
            self.assertIn("lead engineer", r_res2)

            # Edit tool missing string error
            e_err = execute_tool("Edit", {"file_path": "user_role.md", "old_string": "non_existent", "new_string": "x"}, mem_dir, read_roots, written)
            self.assertIn("ERROR: old_string not found", e_err)

    def test_execute_tool_grep_and_glob(self):
        with tempfile.TemporaryDirectory() as tmp:
            mem_dir = Path(tmp)
            read_roots = [mem_dir]
            written = []

            execute_tool("Write", {"file_path": "a.md", "content": "keyword_alpha in a"}, mem_dir, read_roots, written)
            execute_tool("Write", {"file_path": "b.md", "content": "keyword_beta in b"}, mem_dir, read_roots, written)

            # Grep tool
            grep_res = execute_tool("Grep", {"pattern": "keyword_alpha"}, mem_dir, read_roots, written)
            self.assertIn("a.md", grep_res)
            self.assertNotIn("b.md", grep_res)

            # Glob tool
            glob_res = execute_tool("Glob", {"pattern": "*.md"}, mem_dir, read_roots, written)
            self.assertIn("a.md", glob_res)
            self.assertIn("b.md", glob_res)


class TestLLMExtractionFlow(unittest.TestCase):
    @patch("memory_evolution._llm.chat")
    def test_extract_with_tools_mock(self, mock_chat):
        # Turn 1: LLM calls Write tool
        mock_chat.side_effect = [
            {
                "content": "I will save this memory.",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "function": {
                            "name": "Write",
                            "arguments": json.dumps({"file_path": "user_role.md", "content": "data scientist"}),
                        },
                    }
                ],
            },
            # Turn 2: LLM finishes
            {
                "content": "Done updating memories.",
                "tool_calls": [],
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            mem_dir = Path(tmp)
            data_dir = mem_dir
            records = [{"file": "c.md", "messages": [{"role": "user", "content": "I am a data scientist"}]}]

            stats = {}
            res = extract_with_tools(records, mem_dir, data_dir, "http://mock", "model", "key", 5, stats=stats)
            self.assertEqual(res["turns"], 2)
            self.assertEqual(res["tool_writes"], ["user_role.md"])
            self.assertTrue((mem_dir / "user_role.md").exists())
            self.assertTrue((mem_dir / INDEX_NAME).exists())

    @patch("memory_evolution._llm.chat")
    def test_extract_with_json_fallback_mock(self, mock_chat):
        mock_chat.return_value = {
            "content": json.dumps([
                {
                    "filename": "feedback_test.md",
                    "name": "Test Rule",
                    "description": "Always test mocks",
                    "type": "feedback",
                    "content": "Rule: always test mocks\nWhy: safety",
                }
            ])
        }

        with tempfile.TemporaryDirectory() as tmp:
            mem_dir = Path(tmp)
            records = [{"file": "c.md", "messages": [{"role": "user", "content": "always test mocks"}]}]

            stats = {}
            res = extract_with_json(records, mem_dir, "http://mock", "model", "key", stats=stats)
            self.assertEqual(res["turns"], 1)
            self.assertIn("feedback_test.md", res["tool_writes"])
            self.assertTrue((mem_dir / "feedback_test.md").exists())

    @patch("memory_evolution._llm.chat")
    def test_select_memories_mock(self, mock_chat):
        mock_chat.return_value = {
            "content": '{"selected_memories": ["user_role.md", "topics/auth.md"]}'
        }
        with tempfile.TemporaryDirectory() as tmp:
            selected = select_memories("query", Path(tmp), "http://mock", "model", "key")
            self.assertEqual(selected, ["user_role.md", "topics/auth.md"])

    @patch("memory_evolution._llm.chat")
    def test_extract_with_tools_json_fallback_records_writes(self, mock_chat):
        mock_chat.return_value = {
            "content": json.dumps([
                {
                    "filename": "user_lang.md",
                    "name": "Language",
                    "description": "Prefers Python",
                    "type": "user",
                    "content": "Uses Python 3.12",
                }
            ]),
            "tool_calls": [],
        }
        with tempfile.TemporaryDirectory() as tmp:
            mem_dir = Path(tmp)
            records = [{"file": "c.md", "messages": [{"role": "user", "content": "I use Python 3.12"}]}]
            res = extract_with_tools(records, mem_dir, mem_dir, "http://mock", "model", "key", 5)
            self.assertEqual(res["tool_writes"], ["user_lang.md"])
            self.assertTrue((mem_dir / "user_lang.md").exists())


if __name__ == "__main__":
    unittest.main()
