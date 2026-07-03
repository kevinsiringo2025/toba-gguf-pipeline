from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any


def gguf_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_local_path(root: Path, path_value: str) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    for base in (Path.cwd(), root, root.parent):
        candidate = base / path
        if candidate.exists():
            return candidate
    return root / path


def load_toba_tokenizer(root: Path) -> Any:
    toba_path = root / "sft" / "toba.py"
    spec = importlib.util.spec_from_file_location("toba_ref", toba_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import tokenizer module: {toba_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TobaTokenizer


def load_model_vocab_size(root: Path) -> tuple[int | None, int | None]:
    config_path = root / "sft" / "config.json"
    if not config_path.exists():
        return None, None
    config = json.loads(config_path.read_text(encoding="utf-8"))
    model_cfg = config.get("model", {})
    vocab_size = model_cfg.get("vocab_size")
    unk_id = model_cfg.get("unk_token_id")
    return (
        int(vocab_size) if vocab_size is not None else None,
        int(unk_id) if unk_id is not None else None,
    )


def clamp_to_model_vocab(ids: list[int], vocab_size: int | None, unk_id: int | None) -> list[int]:
    if vocab_size is None or unk_id is None:
        return ids
    return [token_id if 0 <= token_id < vocab_size else unk_id for token_id in ids]


def main() -> int:
    parser = argparse.ArgumentParser(description="Dump source-of-truth TOBA tokenizer outputs from toba.py.")
    parser.add_argument("--cases", default="tools/gguf_toba/tokenizer_parity_cases.jsonl")
    parser.add_argument("--out", default="tools/gguf_toba/tokenizer_parity_expected.jsonl")
    parser.add_argument(
        "--raw-ids",
        action="store_true",
        help="Do not clamp token IDs beyond model vocab_size back to unk_token_id.",
    )
    args = parser.parse_args()

    root = gguf_root()
    cases_path = resolve_local_path(root, args.cases)
    out_path = resolve_local_path(root, args.out)
    vocab_path = root / "sft" / "toba_vocab_kbbi_2500_new.json"

    TobaTokenizer = load_toba_tokenizer(root)
    tokenizer = TobaTokenizer(vocab=str(vocab_path), preserve_math=True, use_math_tokens=True)
    vocab_size, unk_id = load_model_vocab_size(root)

    with cases_path.open("r", encoding="utf-8") as src, out_path.open("w", encoding="utf-8", newline="\n") as dst:
        for line in src:
            if not line.strip():
                continue
            case = json.loads(line)
            encoded = tokenizer.encode(case["text"])
            raw_ids = [int(token_id) for token_id in encoded["id"]]
            ids = raw_ids if args.raw_ids else clamp_to_model_vocab(raw_ids, vocab_size, unk_id)
            row = {
                "name": case["name"],
                "text": case["text"],
                "tokens": encoded["token"],
                "raw_ids": raw_ids,
                "ids": ids,
                "decoded": tokenizer.decode(ids),
                "decoded_restore_math": tokenizer.decode(ids, restore_math=True),
            }
            dst.write(json.dumps(row, ensure_ascii=False) + "\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
