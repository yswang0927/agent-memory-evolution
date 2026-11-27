"""Command-line wrapper around the public API."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from .core import auto_save_memory, clear_memory, get_memory, import_memory, inject_memory


def _defaults() -> tuple[str, str, str]:
    url = os.environ.get("MEMORY_EVOLUTION_LLM_URL", "")
    key = os.environ.get("MEMORY_EVOLUTION_LLM_KEY", "")
    model = os.environ.get("MEMORY_EVOLUTION_LLM_MODEL", "auto")
    return url, model, key


def main() -> None:
    default_url, default_model, default_key = _defaults()
    parser = argparse.ArgumentParser(prog="python -m agent-memory-evolution")
    sub = parser.add_subparsers(dest="command", required=True)

    p_save = sub.add_parser("save")
    p_save.add_argument("--data-dir", required=True)
    p_save.add_argument("--memory-dir", default=None)
    p_save.add_argument("--url", default=default_url)
    p_save.add_argument("--model", default=default_model)
    p_save.add_argument("--key", default=default_key)
    p_save.add_argument("--limit", type=int, default=5)
    p_save.add_argument("--min-messages", type=int, default=2)
    p_save.add_argument("--no-tools", action="store_true")
    p_save.add_argument("--max-retries", type=int, default=3)

    p_get = sub.add_parser("get")
    p_get.add_argument("--memory-dir", default=None)
    p_get.add_argument("--query", default=None)
    p_get.add_argument("--url", default=default_url)
    p_get.add_argument("--model", default=default_model)
    p_get.add_argument("--key", default=default_key)
    p_get.add_argument("--legacy", action="store_true")
    p_get.add_argument("--raw", action="store_true", help="omit the system-reminder wrapper")
    p_get.add_argument("--out", default=None)

    p_inject = sub.add_parser("inject", help="inject memory into a JSON message body")
    p_inject.add_argument("--input", required=True, help="JSON message body, or '-' for stdin")
    p_inject.add_argument("--memory-dir", default=None)
    p_inject.add_argument("--query", default=None)
    p_inject.add_argument("--relevant", action="store_true")
    p_inject.add_argument("--url", default=default_url)
    p_inject.add_argument("--model", default=default_model)
    p_inject.add_argument("--key", default=default_key)
    p_inject.add_argument("--position", default="first", choices=["first", "last"])
    p_inject.add_argument("--max-tokens", type=int, default=None)
    p_inject.add_argument("--max-retries", type=int, default=3)
    p_inject.add_argument("--out", default=None)

    p_clear = sub.add_parser("clear")
    p_clear.add_argument("--memory-dir", default=None)

    p_import = sub.add_parser("import")
    p_import.add_argument("--text", required=True)
    p_import.add_argument("--memory-dir", default=None)
    p_import.add_argument("--url", default=default_url)
    p_import.add_argument("--model", default=default_model)
    p_import.add_argument("--key", default=default_key)

    args = parser.parse_args()
    if args.command == "save":
        result = auto_save_memory(
            args.data_dir, args.url, args.model, args.key, args.memory_dir,
            max_records=args.limit, min_new_messages=args.min_messages,
            prefer_tools=not args.no_tools, max_retries=args.max_retries,
        )
    elif args.command == "get":
        result = get_memory(
            args.memory_dir, query=args.query,
            llm_url=args.url, llm_model=args.model, llm_key=args.key,
            legacy=args.legacy, wrap=not args.raw,
        )
        if args.out:
            Path(args.out).write_text(result, encoding="utf-8")
            result = {"written": args.out, "chars": len(result)}
        else:
            print(result)
            return
    elif args.command == "inject":
        raw = sys.stdin.read() if args.input == "-" else args.input
        result = inject_memory(
            raw, args.memory_dir, query=args.query, relevant=args.relevant,
            llm_url=args.url, llm_model=args.model, llm_key=args.key,
            position=args.position, max_tokens=args.max_tokens,
            max_retries=args.max_retries,
        )
        if args.out:
            Path(args.out).write_text(result, encoding="utf-8")
            result = {"written": args.out, "chars": len(result)}
        else:
            print(result)
            return
    elif args.command == "clear":
        result = clear_memory(args.memory_dir)
    else:
        result = import_memory(args.text, args.url, args.model, args.key, args.memory_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
