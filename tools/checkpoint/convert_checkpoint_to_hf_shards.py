#!/usr/bin/env python3
"""
Convert a PyTorch checkpoint (.pt/.pth) into Hugging Face-style sharded safetensors.

Output format:
- model-00001-of-0000N.safetensors
- model-00002-of-0000N.safetensors
- ...
- model.safetensors.index.json
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import torch

try:
    from safetensors.torch import save_file
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Missing dependency: safetensors. Install with `pip install safetensors`."
    ) from exc


STATE_DICT_CANDIDATE_KEYS: Tuple[str, ...] = (
    "model_state_dict",
    "state_dict",
    "model_state",
    "model",
    "module",
)

SIZE_MULTIPLIER = {
    "B": 1,
    "KB": 1024,
    "MB": 1024**2,
    "GB": 1024**3,
    "TB": 1024**4,
}


def parse_size_to_bytes(size_text: str) -> int:
    """
    Parse sizes like: 500MB, 2GB, 5GB.
    """
    pattern = r"^\s*(\d+(?:\.\d+)?)\s*([KMGT]?B)\s*$"
    match = re.match(pattern, size_text.strip().upper())
    if not match:
        raise ValueError(
            f"Invalid size '{size_text}'. Use format like 500MB, 2GB, 5GB."
        )

    value = float(match.group(1))
    unit = match.group(2)
    return int(value * SIZE_MULTIPLIER[unit])


def tensor_nbytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def _looks_like_tensor_state_dict(obj: object) -> bool:
    if not isinstance(obj, dict) or not obj:
        return False
    return all(torch.is_tensor(value) for value in obj.values())


def extract_state_dict(checkpoint_obj: object) -> Dict[str, torch.Tensor]:
    if _looks_like_tensor_state_dict(checkpoint_obj):
        return checkpoint_obj  # type: ignore[return-value]

    if isinstance(checkpoint_obj, dict):
        for key in STATE_DICT_CANDIDATE_KEYS:
            value = checkpoint_obj.get(key)
            if _looks_like_tensor_state_dict(value):
                return value  # type: ignore[return-value]

    raise ValueError(
        "Could not find tensor-only state dict in checkpoint. "
        "Expected one of keys: "
        + ", ".join(STATE_DICT_CANDIDATE_KEYS)
    )


def load_checkpoint_state_dict(checkpoint_path: Path) -> Tuple[Dict[str, torch.Tensor], int]:
    checkpoint_obj = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    raw_state = extract_state_dict(checkpoint_obj)

    tensor_state: Dict[str, torch.Tensor] = {}
    skipped_non_tensor = 0
    for key, value in raw_state.items():
        if torch.is_tensor(value):
            tensor_state[key] = value.detach().cpu().contiguous()
        else:
            skipped_non_tensor += 1

    if not tensor_state:
        raise ValueError("Checkpoint state dict has no tensor values.")

    return tensor_state, skipped_non_tensor


def pack_shards(
    state_dict: Dict[str, torch.Tensor], max_shard_size_bytes: int
) -> List[Dict[str, torch.Tensor]]:
    """
    Greedy shard packing by insertion order.
    """
    shards: List[Dict[str, torch.Tensor]] = []
    current_shard: Dict[str, torch.Tensor] = {}
    current_shard_size = 0

    for key, tensor in state_dict.items():
        this_size = tensor_nbytes(tensor)

        if current_shard and (current_shard_size + this_size > max_shard_size_bytes):
            shards.append(current_shard)
            current_shard = {}
            current_shard_size = 0

        current_shard[key] = tensor
        current_shard_size += this_size

        # If one tensor alone is bigger than max shard size, keep it in a dedicated shard.
        if this_size > max_shard_size_bytes:
            shards.append(current_shard)
            current_shard = {}
            current_shard_size = 0

    if current_shard:
        shards.append(current_shard)

    return shards


def write_shards_and_index(
    shards: List[Dict[str, torch.Tensor]],
    output_dir: Path,
    shard_prefix: str = "model",
    index_filename: str = "model.safetensors.index.json",
) -> Tuple[List[str], int]:
    output_dir.mkdir(parents=True, exist_ok=True)

    total_shards = len(shards)
    shard_filenames: List[str] = []
    weight_map: Dict[str, str] = {}
    total_size = 0

    for shard_index, shard in enumerate(shards, start=1):
        filename = f"{shard_prefix}-{shard_index:05d}-of-{total_shards:05d}.safetensors"
        shard_path = output_dir / filename
        save_file(shard, str(shard_path))
        shard_filenames.append(filename)

        for tensor_name, tensor in shard.items():
            weight_map[tensor_name] = filename
            total_size += tensor_nbytes(tensor)

    index_payload = {
        "metadata": {"total_size": total_size},
        "weight_map": weight_map,
    }
    with (output_dir / index_filename).open("w", encoding="utf-8") as f:
        json.dump(index_payload, f, indent=2, sort_keys=True)

    return shard_filenames, total_size


def copy_side_files(paths: Iterable[str], output_dir: Path) -> List[str]:
    copied: List[str] = []
    for raw_path in paths:
        src = Path(raw_path).expanduser().resolve()
        if not src.exists():
            raise FileNotFoundError(f"Side file not found: {src}")
        dst = output_dir / src.name
        shutil.copy2(src, dst)
        copied.append(src.name)
    return copied


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert .pt checkpoint into HF-style sharded safetensors."
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to checkpoint .pt/.pth (for example checkpoints_b200/best_result.pt).",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory for sharded safetensors output.",
    )
    parser.add_argument(
        "--max-shard-size",
        default="5GB",
        help="Max size per shard (default: 5GB). Example: 2GB, 5GB, 500MB.",
    )
    parser.add_argument(
        "--shard-prefix",
        default="model",
        help="Shard filename prefix (default: model).",
    )
    parser.add_argument(
        "--index-filename",
        default="model.safetensors.index.json",
        help="Index filename (default: model.safetensors.index.json).",
    )
    parser.add_argument(
        "--copy-file",
        action="append",
        default=[],
        help="Optional file to copy into output dir (repeatable).",
    )
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    if not checkpoint_path.exists():
        print(f"ERROR: checkpoint not found: {checkpoint_path}", file=sys.stderr)
        return 1

    try:
        max_shard_size_bytes = parse_size_to_bytes(args.max_shard_size)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"Loading checkpoint: {checkpoint_path}")
    state_dict, skipped_non_tensor = load_checkpoint_state_dict(checkpoint_path)
    tensor_count = len(state_dict)
    print(f"Loaded state_dict tensors: {tensor_count}")
    if skipped_non_tensor:
        print(f"Skipped non-tensor entries: {skipped_non_tensor}")

    shards = pack_shards(state_dict, max_shard_size_bytes=max_shard_size_bytes)
    print(f"Planned shard count: {len(shards)} (max_shard_size={args.max_shard_size})")

    shard_files, total_size = write_shards_and_index(
        shards=shards,
        output_dir=output_dir,
        shard_prefix=args.shard_prefix,
        index_filename=args.index_filename,
    )
    print("Saved shard files:")
    for filename in shard_files:
        print(f"  - {filename}")
    print(f"Saved index file: {args.index_filename}")
    print(f"Total tensor bytes: {total_size}")

    if args.copy_file:
        copied = copy_side_files(args.copy_file, output_dir=output_dir)
        print("Copied side files:")
        for filename in copied:
            print(f"  - {filename}")

    print(f"Done. Output directory: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
