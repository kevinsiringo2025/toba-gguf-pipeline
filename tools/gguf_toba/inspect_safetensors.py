from __future__ import annotations

import argparse
import json
from pathlib import Path

from safetensors import safe_open


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect tensor names, shapes, and dtypes in a safetensors checkpoint."
    )
    parser.add_argument("--model", required=True, help="Path to .safetensors file.")
    parser.add_argument("--out", required=True, help="Path to write JSON inventory.")
    args = parser.parse_args()

    model_path = Path(args.model)
    rows = []

    with safe_open(str(model_path), framework="pt", device="cpu") as f:
        for key in f.keys():
            tensor = f.get_tensor(key)
            rows.append(
                {
                    "name": key,
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype).replace("torch.", ""),
                    "numel": int(tensor.numel()),
                }
            )

    payload = {
        "model": str(model_path),
        "tensor_count": len(rows),
        "engram_tensor_count": sum(
            1 for row in rows if row["name"].startswith("engram_module")
        ),
        "tensors": rows,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {out_path}")
    print(f"tensor_count={payload['tensor_count']}")
    print(f"engram_tensor_count={payload['engram_tensor_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
