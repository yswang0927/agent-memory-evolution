"""Unit tests for conversation parsers and scan_records."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from memory_evolution._parsers import (
    clean_content,
    clean_scalar,
    message_id,
    normalize_json_message,
    parse_frontmatter,
    parse_gateway_markdown,
    parse_json_array,
    parse_json_messages,
    parse_json_source,
    parse_json_value,
    parse_selected_memories,
    parse_source,
    scan_records,
)

REAL_KB_DIR = Path("/home/xk/.ai-gateway/kb")


class TestParsers(unittest.TestCase):
    def test_clean_scalar(self):
        self.assertEqual(clean_scalar("'hello'"), "hello")
        self.assertEqual(clean_scalar('"hello"'), "hello")
        self.assertEqual(clean_scalar("  'nested ''single''' "), "nested 'single'")
        self.assertEqual(clean_scalar('  "with \\n newline" '), "with \n newline")
        self.assertEqual(clean_scalar("plain"), "plain")

    def test_clean_content(self):
        raw = "line 1\\\n  line 2"
        self.assertEqual(clean_content(raw), "line 1line 2")
        self.assertEqual(clean_content("    indented line"), "indented line")

    def test_parse_frontmatter(self):
        text = "---\nname: my_memory\ntype: user\ndescription: test description\n---\nBody line 1\nBody line 2"
        meta, body = parse_frontmatter(text)
        self.assertEqual(meta.get("name"), "my_memory")
        self.assertEqual(meta.get("type"), "user")
        self.assertEqual(meta.get("description"), "test description")
        self.assertEqual(body, ["Body line 1", "Body line 2"])

    def test_parse_frontmatter_no_fences(self):
        meta, body = parse_frontmatter("Just text without frontmatter")
        self.assertEqual(meta, {})
        self.assertEqual(body, ["Just text without frontmatter"])

    def test_normalize_json_message(self):
        valid = {"role": "user", "content": "hi", "id": "msg-1"}
        self.assertEqual(normalize_json_message(valid), {"role": "user", "content": "hi", "id": "msg-1"})
        invalid = {"foo": "bar"}
        self.assertIsNone(normalize_json_message(invalid))

    def test_parse_json_messages(self):
        data = {
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi"},
            ]
        }
        msgs = parse_json_messages(data)
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["role"], "user")
        self.assertEqual(msgs[1]["content"], "hi")

    def test_parse_json_source(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tmp:
            json.dump({
                "conversation_id": "conv-100",
                "messages": [{"role": "user", "content": "test"}]
            }, tmp)
            tmp_path = Path(tmp.name)
        try:
            records = parse_json_source(tmp_path)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["id"], "conv-100")
            self.assertEqual(len(records[0]["messages"]), 1)
        finally:
            tmp_path.unlink()

    def test_parse_json_value_and_array(self):
        # Plain json
        self.assertEqual(parse_json_value('{"a": 1}'), {"a": 1})
        # Fenced json
        self.assertEqual(parse_json_value('```json\n[{"name": "test"}]\n```'), [{"name": "test"}])
        # Wrapped with conversational text
        text = "Here is the response:\n```json\n[{\"name\": \"item1\", \"content\": \"c1\"}]\n```\nHope it helps!"
        arr = parse_json_array(text)
        self.assertEqual(len(arr), 1)
        self.assertEqual(arr[0]["name"], "item1")

    def test_parse_selected_memories(self):
        # Object format
        res1 = parse_selected_memories('{"selected_memories": ["user_role.md", "feedback.md"]}')
        self.assertEqual(res1, ["user_role.md", "feedback.md"])
        # Bare array of strings
        res2 = parse_selected_memories('["topics/a.md", "b.md"]')
        self.assertEqual(res2, ["topics/a.md", "b.md"])
        # Array of objects with file/path keys
        res3 = parse_selected_memories('[{"file": "a.md"}, {"path": "b.md"}]')
        self.assertEqual(res3, ["a.md", "b.md"])
        # Empty / NO_EXTRACTION_NEEDED
        self.assertEqual(parse_selected_memories("NO_EXTRACTION_NEEDED"), [])

    def test_real_kb_file_parsing(self):
        """Test parsing against real files in /home/xk/.ai-gateway/kb/ if available."""
        if not REAL_KB_DIR.is_dir():
            self.skipTest("Real KB directory not found")
        kb_files = list(REAL_KB_DIR.glob("*/*.md"))
        if not kb_files:
            self.skipTest("No KB markdown files found")

        sample = kb_files[0]
        records = parse_source(sample)
        self.assertTrue(len(records) >= 1)
        rec = records[0]
        self.assertTrue("messages" in rec)
        self.assertTrue(len(rec["messages"]) >= 1)
        # Check first message format
        first_msg = rec["messages"][0]
        self.assertIn("role", first_msg)
        self.assertIn("content", first_msg)

    def test_scan_records_skips_hidden_and_node_modules(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir) / "data"
            base.mkdir()
            mem = Path(tmp_dir) / "mem"
            mem.mkdir()

            # Normal file
            (base / "conv.json").write_text(json.dumps({
                "messages": [{"role": "user", "content": "1"}, {"role": "assistant", "content": "2"}]
            }))
            # Nested in .git
            git_dir = base / ".git" / "logs"
            git_dir.mkdir(parents=True)
            (git_dir / "head.json").write_text(json.dumps({
                "messages": [{"role": "user", "content": "skip"}]
            }))
            # Nested in node_modules
            nm_dir = base / "node_modules" / "sub"
            nm_dir.mkdir(parents=True)
            (nm_dir / "pkg.json").write_text(json.dumps({
                "messages": [{"role": "user", "content": "skip"}]
            }))

            records = scan_records(base, mem, {}, min_new_messages=2, max_records=10)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["file"], str(base / "conv.json"))


if __name__ == "__main__":
    unittest.main()
