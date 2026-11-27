"""End-to-End integration tests using real /home/xk/.ai-gateway/kb/ data and DeepSeek LLM.

Generated memory files are saved in `tests/memory_output/` for user inspection.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from memory_evolution import (
    auto_save_memory,
    auto_save_memory_async,
    clear_memory,
    get_memory,
    get_memory_async,
    import_memory,
    inject_memory,
    inject_memory_async,
)

REAL_KB_ROOT = Path("/home/xk/.ai-gateway/kb")
DEFAULT_LLM_URL = os.environ.get("MEMORY_EVOLUTION_LLM_URL", "https://api.deepseek.com/v1")
DEFAULT_LLM_KEY = os.environ.get("MEMORY_EVOLUTION_LLM_KEY", "sk-6089e4a74fbc45d49c4ce323284172b0")
DEFAULT_LLM_MODEL = os.environ.get("MEMORY_EVOLUTION_LLM_MODEL", "deepseek-flash")
MEMORY_OUTPUT_DIR = Path(__file__).parent / "memory_output"


class TestIntegrationKB(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not REAL_KB_ROOT.is_dir():
            raise unittest.SkipTest(f"KB directory {REAL_KB_ROOT} not found")
        # Find a subfolder that has markdown files
        cls.target_kb_dir = None
        for sub in sorted(REAL_KB_ROOT.iterdir()):
            if sub.is_dir() and list(sub.glob("*.md")):
                cls.target_kb_dir = sub
                break
        if not cls.target_kb_dir:
            raise unittest.SkipTest(f"No subdirectories with *.md found in {REAL_KB_ROOT}")

        # Initialize tests/memory_output directory (clearing stale files from prior test runs)
        cls.memory_dir = MEMORY_OUTPUT_DIR
        if cls.memory_dir.exists():
            shutil.rmtree(cls.memory_dir)
        cls.memory_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[Test Setup] Output directory for generated memories: {cls.memory_dir.resolve()}")

    def tearDown(self):
        # Intentionally preserve self.memory_dir so the user can inspect the generated files
        pass

    def test_e2e_auto_save_and_incremental(self):
        """Test scanning real KB files and saving memory incrementally into tests/memory_output."""
        with tempfile.TemporaryDirectory() as input_tmp:
            input_dir = Path(input_tmp)
            # Copy up to 2 real KB markdown files for testing
            kb_files = sorted(self.target_kb_dir.glob("*.md"))[:2]
            for f in kb_files:
                shutil.copy2(f, input_dir / f.name)

            print(f"\n[E2E] Running auto_save_memory on {len(kb_files)} copied KB files from: {self.target_kb_dir}")
            res1 = auto_save_memory(
                data_dir=input_dir,
                llm_url=DEFAULT_LLM_URL,
                llm_model=DEFAULT_LLM_MODEL,
                llm_key=DEFAULT_LLM_KEY,
                memory_dir=self.memory_dir,
                max_records=5,
                min_new_messages=1,
                timeout=60,
            )
            self.assertIn("records_processed", res1)
            self.assertEqual(res1["records_processed"], len(kb_files))
            print(f"[E2E] First run processed {res1['records_processed']} records, written files: {res1['tool_writes']}")
            print(f"[E2E] Memory files now in {self.memory_dir}: {[p.name for p in self.memory_dir.glob('*.md')]}")

            # Second run: incremental verification (should process 0 new records since all input files are processed)
            res2 = auto_save_memory(
                data_dir=input_dir,
                llm_url=DEFAULT_LLM_URL,
                llm_model=DEFAULT_LLM_MODEL,
                llm_key=DEFAULT_LLM_KEY,
                memory_dir=self.memory_dir,
                max_records=5,
                min_new_messages=1,
                timeout=60,
            )
            self.assertEqual(res2["records_processed"], 0)
            self.assertEqual(res2["message"], "no new records")
            print("[E2E] Incremental run verified: 0 new records processed.")

    def test_e2e_import_and_clear(self):
        """Test import_memory into tests/memory_output and verify clear_memory on an isolated folder."""
        import_text = (
            "I am a senior backend developer. My team uses Go and PostgreSQL. "
            "Never use ORM in performance-critical services."
        )
        print("\n[E2E] Running import_memory into tests/memory_output...")
        imp_res = import_memory(
            text=import_text,
            llm_url=DEFAULT_LLM_URL,
            llm_model=DEFAULT_LLM_MODEL,
            llm_key=DEFAULT_LLM_KEY,
            memory_dir=self.memory_dir,
        )
        self.assertIn("records_processed", imp_res)
        print(f"[E2E] Import completed, result: {imp_res}")

        # Verify clear_memory on an isolated dummy directory so tests/memory_output is preserved
        with tempfile.TemporaryDirectory() as clear_tmp:
            dummy_mem = Path(clear_tmp)
            (dummy_mem / "dummy_memory.md").write_text("---\nname: temp\ntype: user\n---\nTemp content")
            (dummy_mem / "MEMORY.md").write_text("- [temp](dummy_memory.md)")
            clear_res = clear_memory(dummy_mem)
            self.assertIn("removed", clear_res)
            self.assertEqual(len(list(dummy_mem.glob("*.md"))), 0)
            print("[E2E] clear_memory logic verified on isolated directory.")

    def test_e2e_get_memory_and_injection(self):
        """Test get_memory and inject_memory against tests/memory_output."""
        # Read the current memory block
        mem_text = get_memory(self.memory_dir)
        self.assertIn('<system-reminder data-role="memory">', mem_text)
        print(f"[E2E] get_memory produced prompt block ({len(mem_text)} chars)")

        # Test inject_memory
        raw_req = json.dumps([{"role": "user", "content": "Design a new database schema"}])
        injected_str = inject_memory(raw_req, memory_dir=self.memory_dir)
        parsed = json.loads(injected_str)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["role"], "user")
        self.assertIn('<system-reminder data-role="memory">', parsed[0]["content"][0]["text"])
        print("[E2E] inject_memory successfully injected memory into user request payload.")

    def test_e2e_async_wrappers(self):
        """Test async variants in asyncio loop."""
        async def run_async():
            mem = await get_memory_async(self.memory_dir)
            self.assertIn('<system-reminder data-role="memory">', mem)
            inj = await inject_memory_async('[{"role": "user", "content": "test"}]', memory_dir=self.memory_dir)
            self.assertIn('data-role=\\"memory\\"', inj)

            # Isolated auto_save_memory_async
            with tempfile.TemporaryDirectory() as async_tmp:
                res = await auto_save_memory_async(
                    data_dir=self.target_kb_dir,
                    llm_url=DEFAULT_LLM_URL,
                    llm_model=DEFAULT_LLM_MODEL,
                    llm_key=DEFAULT_LLM_KEY,
                    memory_dir=Path(async_tmp),
                    max_records=1,
                    min_new_messages=1,
                    timeout=60,
                )
                self.assertIn("records_processed", res)

        asyncio.run(run_async())


if __name__ == "__main__":
    unittest.main()
