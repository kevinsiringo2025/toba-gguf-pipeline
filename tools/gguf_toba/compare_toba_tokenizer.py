from __future__ import annotations

import argparse
import ast
import json
import subprocess
from pathlib import Path
from typing import Any


def gguf_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_input_path(root: Path, path_value: str) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    for base in (Path.cwd(), root, root.parent):
        candidate = base / path
        if candidate.exists():
            return candidate
    return root / path


def load_expected(path: Path, only: set[str] | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if only is None or row["name"] in only:
                rows.append(row)
    return rows


def run_llama_tokenize(exe: Path, model: Path, text: str) -> list[int]:
    proc = subprocess.run(
        [
            str(exe),
            "--model",
            str(model),
            "--ids",
            "--no-bos",
            "--no-escape",
            "--log-disable",
            "--stdin",
        ],
        input=text,
        text=True,
        encoding="utf-8",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "llama-tokenize failed\n"
            f"command: {exe}\n"
            f"stderr:\n{proc.stderr}\n"
            f"stdout:\n{proc.stdout}"
        )
    try:
        parsed = ast.literal_eval(proc.stdout.strip())
    except (SyntaxError, ValueError) as exc:
        raise RuntimeError(f"cannot parse llama-tokenize output: {proc.stdout!r}") from exc
    if not isinstance(parsed, list):
        raise RuntimeError(f"llama-tokenize did not return a list: {parsed!r}")
    return [int(item) for item in parsed]


def first_diff(left: list[int], right: list[int]) -> int | None:
    for idx, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return idx
    if len(left) != len(right):
        return min(len(left), len(right))
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare TOBA Python tokenizer IDs with llama.cpp tokenizer IDs.")
    parser.add_argument("--model", default="toba-gpt2-engram-llama-f16.gguf")
    parser.add_argument(
        "--llama-tokenize",
        default="runtime/llama.cpp/build/bin/Release/llama-tokenize.exe",
    )
    parser.add_argument("--expected", default="tools/gguf_toba/tokenizer_parity_expected.jsonl")
    parser.add_argument("--only", help="Comma-separated fixture names to run.")
    args = parser.parse_args()

    root = gguf_root()
    model = resolve_input_path(root, args.model)
    exe = resolve_input_path(root, args.llama_tokenize)
    expected_path = resolve_input_path(root, args.expected)
    only = {item.strip() for item in args.only.split(",") if item.strip()} if args.only else None

    rows = load_expected(expected_path, only)
    if not rows:
        raise RuntimeError("no parity rows selected")

    failed = 0
    for row in rows:
        cpp_ids = run_llama_tokenize(exe, model, row["text"])
        py_ids = [int(item) for item in row["ids"]]
        diff_idx = first_diff(py_ids, cpp_ids)
        if diff_idx is None:
            print(f"PASS {row['name']}: {len(py_ids)} tokens")
            continue

        failed += 1
        print(f"FAIL {row['name']}")
        print(f"  text: {row['text']!r}")
        print(f"  python ids: {py_ids}")
        print(f"  c++ ids:    {cpp_ids}")
        print(f"  diff index: {diff_idx}")
        if diff_idx < len(row.get("tokens", [])):
            print(f"  python token at diff: {row['tokens'][diff_idx]!r}")
        break

    if failed:
        return 1

    print(f"All {len(rows)} tokenizer parity cases passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

