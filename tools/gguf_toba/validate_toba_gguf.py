from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


GGUF_ROOT = Path(__file__).resolve().parents[2]
GGUF_PY = GGUF_ROOT / "runtime" / "llama.cpp" / "gguf-py"
if str(GGUF_PY) not in sys.path:
    sys.path.insert(0, str(GGUF_PY))

from gguf import GGUFReader  # noqa: E402


REQUIRED_FIELDS = {
    "general.architecture": "toba-gpt2-engram",
    "toba.architecture_family": "gpt2+engram",
}

ALLOWED_RUNTIME_STATUS = {
    "container_only_until_runtime_support_is_added",
    "llama_runtime_backbone_loadable_engram_tensors_preserved",
}

RAW_REQUIRED_TENSORS = (
    "wte.weight",
    "wpe.weight",
    "ln_f.weight",
    "ln_f.bias",
    "lm_head.weight",
    "engram_module.multi_head_embedding.embedding.weight",
)

LLAMA_REQUIRED_TENSORS = (
    "token_embd.weight",
    "position_embd.weight",
    "output_norm.weight",
    "output_norm.bias",
    "output.weight",
    "engram_module.multi_head_embedding.embedding.weight",
)


def resolve_input_path(path_value: str) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    for base in (Path.cwd(), GGUF_ROOT, GGUF_ROOT.parent):
        candidate = base / path
        if candidate.exists():
            return candidate
    return path


def load_inventory(path: Path) -> dict[str, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {row["name"]: row for row in payload["tensors"]}


def field_value(reader: GGUFReader, key: str) -> Any:
    field = reader.get_field(key)
    if field is None:
        return None
    return field.contents()


def int_field(reader: GGUFReader, key: str) -> int | None:
    value = field_value(reader, key)
    return None if value is None else int(value)


def list_field(reader: GGUFReader, key: str) -> list[Any] | None:
    field = reader.get_field(key)
    if field is None:
        return None
    value = field.contents()
    if isinstance(value, list):
        return value
    return list(value)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a TOBA GPT-2+Engram GGUF container.")
    parser.add_argument("--gguf", required=True, help="Path to GGUF file.")
    parser.add_argument("--inventory", help="Optional tensor inventory JSON to compare against.")
    args = parser.parse_args()

    gguf_path = resolve_input_path(args.gguf)
    reader = GGUFReader(str(gguf_path))
    failures: list[str] = []

    for key, expected in REQUIRED_FIELDS.items():
        actual = field_value(reader, key)
        if actual != expected:
            failures.append(f"{key}: expected {expected!r}, got {actual!r}")

    runtime_status = field_value(reader, "toba.runtime_status")
    if runtime_status not in ALLOWED_RUNTIME_STATUS:
        failures.append(
            "toba.runtime_status: expected one of "
            f"{sorted(ALLOWED_RUNTIME_STATUS)!r}, got {runtime_status!r}"
        )

    tensors = {tensor.name: tensor for tensor in reader.tensors}
    layout = field_value(reader, "toba.gguf_layout")
    required_tensors = LLAMA_REQUIRED_TENSORS if layout == "llama-runtime" else RAW_REQUIRED_TENSORS
    for name in required_tensors:
        if name not in tensors:
            failures.append(f"missing required tensor: {name}")

    engram_names = [name for name in tensors if name.startswith("engram_module.")]
    if not engram_names:
        failures.append("missing engram_module.* tensors")

    metadata_tensor_count = field_value(reader, "toba.tensor.count")
    if metadata_tensor_count is not None and int(metadata_tensor_count) != len(reader.tensors):
        failures.append(
            f"toba.tensor.count mismatch: metadata={metadata_tensor_count}, actual={len(reader.tensors)}"
        )

    metadata_engram_count = field_value(reader, "toba.tensor.engram_count")
    if metadata_engram_count is not None and int(metadata_engram_count) != len(engram_names):
        failures.append(
            f"toba.tensor.engram_count mismatch: metadata={metadata_engram_count}, actual={len(engram_names)}"
        )

    max_ngram = int_field(reader, "toba-gpt2-engram.engram_max_ngram")
    n_heads = int_field(reader, "toba-gpt2-engram.engram_n_heads")
    embed_dim = int_field(reader, "toba-gpt2-engram.engram_embed_dim")
    total_heads = int_field(reader, "toba-gpt2-engram.total_heads")
    head_dim = int_field(reader, "toba-gpt2-engram.head_dim")
    hash_multipliers = list_field(reader, "toba-gpt2-engram.hash_multipliers")
    head_vocab_sizes = list_field(reader, "toba-gpt2-engram.head_vocab_sizes")

    if None in (max_ngram, n_heads, embed_dim, total_heads, head_dim):
        failures.append("missing one or more TOBA Engram dimension metadata fields")
    else:
        expected_total_heads = (max_ngram - 1) * n_heads  # type: ignore[operator]
        if total_heads != expected_total_heads:
            failures.append(
                f"toba-gpt2-engram.total_heads mismatch: expected {expected_total_heads}, got {total_heads}"
            )
        if head_dim * n_heads != embed_dim:  # type: ignore[operator]
            failures.append(
                "toba-gpt2-engram.head_dim mismatch: "
                f"head_dim={head_dim}, n_heads={n_heads}, embed_dim={embed_dim}"
            )

    if hash_multipliers is None:
        failures.append("missing metadata: toba-gpt2-engram.hash_multipliers")
    elif max_ngram is not None and len(hash_multipliers) != max_ngram:
        failures.append(
            "toba-gpt2-engram.hash_multipliers length mismatch: "
            f"expected {max_ngram}, got {len(hash_multipliers)}"
        )

    if head_vocab_sizes is None:
        failures.append("missing metadata: toba-gpt2-engram.head_vocab_sizes")
    elif total_heads is not None and len(head_vocab_sizes) != total_heads:
        failures.append(
            "toba-gpt2-engram.head_vocab_sizes length mismatch: "
            f"expected {total_heads}, got {len(head_vocab_sizes)}"
        )

    if args.inventory:
        inventory = load_inventory(resolve_input_path(args.inventory))
        missing_from_gguf = sorted(set(inventory) - set(tensors))
        extra_in_gguf = sorted(set(tensors) - set(inventory))
        if missing_from_gguf:
            failures.append(f"missing tensors from GGUF: {missing_from_gguf[:20]} count={len(missing_from_gguf)}")
        if extra_in_gguf:
            failures.append(f"extra tensors in GGUF: {extra_in_gguf[:20]} count={len(extra_in_gguf)}")

        for name, row in inventory.items():
            tensor = tensors.get(name)
            if tensor is None:
                continue
            expected_shape = list(row["shape"])
            actual_shape = list(tensor.data.shape)
            if expected_shape != actual_shape:
                failures.append(f"shape mismatch {name}: expected {expected_shape}, got {actual_shape}")
                if len(failures) >= 20:
                    break

    print(f"gguf={gguf_path}")
    print(f"fields={len(reader.fields)}")
    print(f"tensors={len(reader.tensors)}")
    print(f"engram_tensors={len(engram_names)}")
    print(f"architecture={field_value(reader, 'general.architecture')}")
    print(f"layout={layout}")

    if failures:
        print("validation=failed")
        for failure in failures:
            print(f"- {failure}")
        return 1

    print("validation=ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

