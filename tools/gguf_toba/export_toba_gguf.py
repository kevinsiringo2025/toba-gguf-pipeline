from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from safetensors import safe_open


GGUF_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = GGUF_ROOT / "models" / "hf_exports" / "sft"
GGUF_PY = GGUF_ROOT / "runtime" / "llama.cpp" / "gguf-py"
if str(GGUF_PY) not in sys.path:
    sys.path.insert(0, str(GGUF_PY))

from gguf import GGUFValueType, GGUFWriter, LlamaFileType, TokenType  # noqa: E402


STATE_DICT_CANDIDATE_KEYS = (
    "model_state_dict",
    "state_dict",
    "model_state",
    "model",
    "module",
)

REQUIRED_TENSORS = (
    "wte.weight",
    "wpe.weight",
    "ln_f.weight",
    "ln_f.bias",
    "lm_head.weight",
    "engram_module.multi_head_embedding.embedding.weight",
)


TOBA_ARCH = "toba-gpt2-engram"
LAYOUT_RAW = "raw"
LAYOUT_LLAMA = "llama-runtime"
TOBA_TOKENIZER_VERSION = 1
TOBA_SPACE_MARKER = "\u0120"
TOBA_PUNCTUATION_EXTRA = [
    "\u201c",
    "\u201d",
    "\u2018",
    "\u2019",
    "\u00ab",
    "\u00bb",
    "\u2013",
    "\u2014",
    "\u2026",
]
TOBA_SPECIAL_CHAT_TEMPLATE = """{% for message in messages -%}
{%- if message['role'] == 'system' -%}
<|system|>
{{ message['content'] }}
{%- elif message['role'] == 'user' -%}
<|user|>
{{ message['content'] }}
{%- elif message['role'] == 'assistant' -%}
<|assistant|>
{{ message['content'] }}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
<|assistant|>
{%- endif -%}"""
TOBA_SFT_CHAT_TEMPLATE = """{% for message in messages %}{% if message['role'] == 'system' %}{{ 'System: ' + message['content'] + '\\n' }}{% elif message['role'] == 'user' %}{{ 'User: ' + message['content'] + '\\n' }}{% elif message['role'] == 'assistant' %}{{ 'Assistant: ' + message['content'] + '\\n' }}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ 'Assistant:' }}{% endif %}"""


def _looks_like_tensor_state_dict(obj: object) -> bool:
    return isinstance(obj, dict) and bool(obj) and all(torch.is_tensor(v) for v in obj.values())


def extract_state_dict(checkpoint_obj: object) -> dict[str, torch.Tensor]:
    if _looks_like_tensor_state_dict(checkpoint_obj):
        return checkpoint_obj  # type: ignore[return-value]

    if isinstance(checkpoint_obj, dict):
        for key in STATE_DICT_CANDIDATE_KEYS:
            value = checkpoint_obj.get(key)
            if _looks_like_tensor_state_dict(value):
                return value  # type: ignore[return-value]

    raise ValueError(
        "Could not find tensor-only state dict. Expected one of: "
        + ", ".join(STATE_DICT_CANDIDATE_KEYS)
    )


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_input_path(path_value: str) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    for base in (Path.cwd(), GGUF_ROOT, GGUF_ROOT.parent):
        candidate = base / path
        if candidate.exists():
            return candidate
    return path


def resolve_side_file(explicit: str | None, model_dir: Path | None, filename: str) -> Path:
    if explicit:
        path = resolve_input_path(explicit)
    elif model_dir is not None:
        path = model_dir / filename
    else:
        path = DEFAULT_MODEL_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Required side file not found: {path}")
    return path


def tensor_to_numpy(
    tensor: torch.Tensor,
    outtype: str,
    force_f32: bool = False,
) -> tuple[np.ndarray[Any, Any], str | None]:
    tensor = tensor.detach().cpu().contiguous()
    original_dtype = str(tensor.dtype).replace("torch.", "")

    if tensor.dtype == torch.bool:
        return tensor.to(torch.int8).numpy(), original_dtype

    if tensor.is_floating_point():
        if force_f32:
            tensor = tensor.to(torch.float32)
        elif outtype == "f16":
            tensor = tensor.to(torch.float16)
        elif outtype == "f32":
            tensor = tensor.to(torch.float32)
        elif outtype != "preserve":
            raise ValueError(f"Unsupported outtype: {outtype}")

    if tensor.dtype == torch.bfloat16:
        tensor = tensor.to(torch.float32)
        return tensor.numpy(), original_dtype

    return tensor.numpy(), None


def iter_safetensors(model_dir: Path) -> Iterable[tuple[str, torch.Tensor]]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        index = load_json(index_path)
        weight_map = index.get("weight_map", {})
        shards: dict[str, list[str]] = {}
        for name, shard_name in weight_map.items():
            shards.setdefault(shard_name, []).append(name)

        for shard_name in sorted(shards):
            shard_path = model_dir / shard_name
            with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                for name in sorted(shards[shard_name]):
                    yield name, f.get_tensor(name)
        return

    candidates = [
        model_dir / "model.safetensors",
        model_dir / "model-00001-of-00001.safetensors",
    ]
    model_path = next((path for path in candidates if path.exists()), None)
    if model_path is None:
        raise FileNotFoundError(f"No safetensors model found in {model_dir}")

    with safe_open(str(model_path), framework="pt", device="cpu") as f:
        for name in f.keys():
            yield name, f.get_tensor(name)


def iter_pt_checkpoint(checkpoint_path: Path) -> Iterable[tuple[str, torch.Tensor]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = extract_state_dict(checkpoint)
    for name in sorted(state_dict):
        yield name, state_dict[name]


def collect_source_tensor_names(args: argparse.Namespace) -> set[str]:
    if args.model_dir:
        model_dir = Path(args.model_dir)
        index_path = model_dir / "model.safetensors.index.json"
        if index_path.exists():
            return set(load_json(index_path).get("weight_map", {}).keys())
        candidates = [
            model_dir / "model.safetensors",
            model_dir / "model-00001-of-00001.safetensors",
        ]
        model_path = next((path for path in candidates if path.exists()), None)
        if model_path is None:
            raise FileNotFoundError(f"No safetensors model found in {model_dir}")
        with safe_open(
            str(model_path),
            framework="pt",
            device="cpu",
        ) as f:
            return set(f.keys())

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    return set(extract_state_dict(checkpoint).keys())


def vocab_tokens(vocab_payload: dict[str, Any], expected_vocab_size: int) -> list[str]:
    base_vocab = list(vocab_payload.get("vocab", []))
    specials = list(vocab_payload.get("specials", []))
    tokens = base_vocab
    if "<unk>" not in specials:
        tokens = tokens + ["<unk>"]
    tokens = tokens + specials

    if len(tokens) < expected_vocab_size:
        raise ValueError(
            f"Tokenizer size mismatch: built {len(tokens)} tokens, "
            f"config expects {expected_vocab_size}"
        )

    # The current TOBA tokenizer JSON includes two legacy math aliases beyond
    # the trained embedding table. Existing inference maps token IDs >=
    # vocab_size back to <unk>, so tokenizer.ggml.tokens must match the model
    # vocab size while the full JSON is preserved separately in metadata.
    return tokens[:expected_vocab_size]


def token_types(tokens: list[str], model_cfg: dict[str, Any], vocab_payload: dict[str, Any]) -> list[int]:
    types = [int(TokenType.NORMAL)] * len(tokens)
    special_tokens = set(str(token) for token in vocab_payload.get("specials", []))

    for token_id, token in enumerate(tokens):
        if token in special_tokens:
            types[token_id] = int(TokenType.CONTROL)

    for key in ("unk_token_id",):
        token_id = int(model_cfg[key])
        if 0 <= token_id < len(types):
            types[token_id] = int(TokenType.UNKNOWN)
    return types


def is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value == 2:
        return True
    if value % 2 == 0:
        return False
    limit = int(value**0.5) + 1
    for divisor in range(3, limit, 2):
        if value % divisor == 0:
            return False
    return True


def find_next_prime(start: int, seen_primes: set[int]) -> int:
    candidate = start + 1
    while True:
        if is_prime(candidate) and candidate not in seen_primes:
            return candidate
        candidate += 1


def build_engram_hash_metadata(model_cfg: dict[str, Any]) -> dict[str, Any]:
    engram_vocab_size = int(model_cfg["engram_table_size"])
    max_ngram_size = int(model_cfg["engram_max_ngram"])
    n_head_per_ngram = int(model_cfg["engram_n_heads"])
    layer_id = int(model_cfg["engram_layer_index"])
    embed_dim = int(model_cfg["engram_embed_dim"])

    max_long = np.iinfo(np.int64).max
    estimated_vocab = 100000
    m_max = int(max_long // estimated_vocab)
    half_bound = max(1, m_max // 2)
    base_seed = int(10007 * layer_id)

    rng = np.random.default_rng(base_seed)
    multipliers = (
        rng.integers(
            low=0,
            high=half_bound,
            size=(max_ngram_size,),
            dtype=np.int64,
        )
        * 2
        + 1
    ).astype(np.int64)

    seen_primes: set[int] = set()
    head_vocab_sizes: list[int] = []
    for _ngram in range(2, max_ngram_size + 1):
        current_prime_search_start = engram_vocab_size - 1
        for _head in range(n_head_per_ngram):
            found_prime = find_next_prime(current_prime_search_start, seen_primes)
            seen_primes.add(found_prime)
            head_vocab_sizes.append(found_prime)
            current_prime_search_start = found_prime

    return {
        "multipliers": [int(value) for value in multipliers],
        "head_vocab_sizes": head_vocab_sizes,
        "total_heads": (max_ngram_size - 1) * n_head_per_ngram,
        "head_dim": embed_dim // n_head_per_ngram,
    }


def add_config_metadata(
    writer: GGUFWriter,
    config: dict[str, Any],
    vocab_payload: dict[str, Any],
    layout: str,
    chat_template: str | None,
) -> None:
    model_cfg = config["model"]
    generation_cfg = config.get("generation", {})
    runtime_cfg = config.get("runtime", {})
    expected_vocab_size = int(model_cfg["vocab_size"])
    tokens = vocab_tokens(vocab_payload, expected_vocab_size)

    writer.add_name("TOBA GPT-2 Engram")
    writer.add_description("Custom GPT-2-style TOBA model with EngramModule; GGUF container export.")
    writer.add_file_type(int(LlamaFileType.MOSTLY_F16))
    writer.add_uint32("toba.version", 1)
    writer.add_string("toba.gguf_layout", layout)
    writer.add_string("toba.architecture_family", "gpt2+engram")
    writer.add_string(
        "toba.runtime_status",
        "llama_runtime_backbone_loadable_engram_tensors_preserved"
        if layout == LAYOUT_LLAMA
        else "container_only_until_runtime_support_is_added",
    )

    writer.add_uint32("toba-gpt2-engram.vocab_size", int(model_cfg["vocab_size"]))
    writer.add_uint32("toba-gpt2-engram.context_length", int(model_cfg["ctx_len"]))
    writer.add_uint32("toba-gpt2-engram.embedding_length", int(model_cfg["n_emb"]))
    writer.add_uint32("toba-gpt2-engram.block_count", int(model_cfg["n_layers"]))
    writer.add_uint32("toba-gpt2-engram.attention.head_count", int(model_cfg["n_heads"]))
    writer.add_uint32("toba-gpt2-engram.attention.head_count_kv", int(model_cfg["n_heads"]))
    writer.add_uint32("toba-gpt2-engram.feed_forward_length", int(model_cfg["n_emb"]) * 4)
    writer.add_float32("toba-gpt2-engram.attention.layer_norm_epsilon", 1.0e-5)
    writer.add_bool("toba-gpt2-engram.attention.causal", True)
    writer.add_float32("toba-gpt2-engram.dropout", float(model_cfg.get("dropout", 0.0)))

    for key in (
        "unk_token_id",
        "pad_token_id",
        "bos_token_id",
        "eos_token_id",
        "engram_layer_index",
        "engram_table_size",
        "engram_conv_kernel",
        "engram_max_ngram",
        "engram_n_heads",
        "engram_embed_dim",
        "trigram_hidden_dim",
    ):
        writer.add_uint32(f"toba-gpt2-engram.{key}", int(model_cfg[key]))

    for key in ("use_agglutinative", "use_softmax_competition"):
        writer.add_bool(f"toba-gpt2-engram.{key}", bool(model_cfg[key]))

    for key in ("gate_similarity_weight", "gate_init_bias", "scale_init"):
        writer.add_float32(f"toba-gpt2-engram.{key}", float(model_cfg[key]))

    hash_metadata = build_engram_hash_metadata(model_cfg)
    writer.add_key_value(
        "toba-gpt2-engram.hash_multipliers",
        hash_metadata["multipliers"],
        GGUFValueType.ARRAY,
        GGUFValueType.INT64,
    )
    writer.add_key_value(
        "toba-gpt2-engram.head_vocab_sizes",
        hash_metadata["head_vocab_sizes"],
        GGUFValueType.ARRAY,
        GGUFValueType.INT64,
    )
    writer.add_uint32("toba-gpt2-engram.total_heads", int(hash_metadata["total_heads"]))
    writer.add_uint32("toba-gpt2-engram.head_dim", int(hash_metadata["head_dim"]))

    writer.add_string(
        "toba-gpt2-engram.engram_debug_activation_mode",
        str(model_cfg.get("engram_debug_activation_mode", "")),
    )

    for key, value in generation_cfg.items():
        if isinstance(value, bool):
            writer.add_bool(f"toba.generation.{key}", value)
        elif isinstance(value, int):
            writer.add_int32(f"toba.generation.{key}", value)
        elif isinstance(value, float):
            writer.add_float32(f"toba.generation.{key}", value)
        else:
            writer.add_string(f"toba.generation.{key}", str(value))

    for key, value in runtime_cfg.items():
        writer.add_string(f"toba.runtime.{key}", str(value))

    writer.add_tokenizer_model("toba")
    writer.add_tokenizer_pre("toba-nfd-lower-stripaccents-whitespace-punct")
    if chat_template is not None:
        writer.add_chat_template(chat_template)
    writer.add_token_list(tokens)
    writer.add_token_types(token_types(tokens, model_cfg, vocab_payload))
    writer.add_token_type_count(7)
    writer.add_unk_token_id(int(model_cfg["unk_token_id"]))
    writer.add_pad_token_id(int(model_cfg["pad_token_id"]))
    writer.add_bos_token_id(int(model_cfg["bos_token_id"]))
    writer.add_eos_token_id(int(model_cfg["eos_token_id"]))
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)
    writer.add_add_space_prefix(False)
    writer.add_remove_extra_whitespaces(False)

    merge_a: list[str] = []
    merge_b: list[str] = []
    merge_out: list[str] = []
    for merge in vocab_payload.get("merges", []):
        pair, merged = merge
        merge_a.append(str(pair[0]))
        merge_b.append(str(pair[1]))
        merge_out.append(str(merged))

    writer.add_uint32("toba.tokenizer.version", TOBA_TOKENIZER_VERSION)
    writer.add_string("toba.tokenizer.space_marker", TOBA_SPACE_MARKER)
    writer.add_array("toba.tokenizer.punctuation_extra", TOBA_PUNCTUATION_EXTRA)
    writer.add_array("toba.tokenizer.specials", list(vocab_payload.get("specials", [])))
    writer.add_array("toba.tokenizer.merge_a", merge_a)
    writer.add_array("toba.tokenizer.merge_b", merge_b)
    writer.add_array("toba.tokenizer.merge_out", merge_out)
    writer.add_bool("toba.tokenizer.preserve_math", True)
    writer.add_bool("toba.tokenizer.use_math_tokens", True)
    writer.add_string("toba.tokenizer.vocab_json", json.dumps(vocab_payload, ensure_ascii=False, separators=(",", ":")))


def map_llama_runtime_tensor(name: str) -> str | None:
    direct = {
        "wte.weight": "token_embd.weight",
        "wpe.weight": "position_embd.weight",
        "ln_f.weight": "output_norm.weight",
        "ln_f.bias": "output_norm.bias",
        "lm_head.weight": "output.weight",
    }
    if name in direct:
        return direct[name]

    if name.startswith("engram_module."):
        return name

    if ".mha.causal_mask" in name:
        return None

    parts = name.split(".")
    if len(parts) < 4 or parts[0] != "blocks":
        return name

    layer = parts[1]
    rest = ".".join(parts[2:])
    layer_map = {
        "ln_1.weight": f"blk.{layer}.attn_norm.weight",
        "ln_1.bias": f"blk.{layer}.attn_norm.bias",
        "ln_2.weight": f"blk.{layer}.ffn_norm.weight",
        "ln_2.bias": f"blk.{layer}.ffn_norm.bias",
        "mha.q_proj.weight": f"blk.{layer}.attn_q.weight",
        "mha.k_proj.weight": f"blk.{layer}.attn_k.weight",
        "mha.v_proj.weight": f"blk.{layer}.attn_v.weight",
        "mha.out_proj.weight": f"blk.{layer}.attn_output.weight",
        "mha.out_proj.bias": f"blk.{layer}.attn_output.bias",
        "mlp.c_fc.weight": f"blk.{layer}.ffn_up.weight",
        "mlp.c_fc.bias": f"blk.{layer}.ffn_up.bias",
        "mlp.c_proj.weight": f"blk.{layer}.ffn_down.weight",
        "mlp.c_proj.bias": f"blk.{layer}.ffn_down.bias",
    }
    return layer_map.get(rest, name)


def iter_export_tensors(
    iterator: Iterable[tuple[str, torch.Tensor]],
    outtype: str,
    layout: str,
) -> Iterable[tuple[str, np.ndarray[Any, Any], str, str | None]]:
    for source_name, tensor in iterator:
        export_name = source_name
        if layout == LAYOUT_LLAMA:
            mapped_name = map_llama_runtime_tensor(source_name)
            if mapped_name is None:
                continue
            export_name = mapped_name
        force_f32 = layout == LAYOUT_LLAMA and tensor.ndim <= 1 and tensor.is_floating_point()
        array, original_dtype = tensor_to_numpy(tensor, outtype, force_f32=force_f32)
        yield export_name, array, source_name, original_dtype


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export TOBA GPT-2+Engram weights to a custom GGUF container.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model-dir", help="Directory containing safetensors weights and config/vocab files.")
    source.add_argument("--checkpoint", help="Path to a .pt checkpoint such as tensors/model.pt.")
    parser.add_argument("--config", help="Path to config.json. Defaults to model-dir/config.json or models/hf_exports/sft/config.json.")
    parser.add_argument("--vocab", help="Path to toba vocab JSON. Defaults to model-dir/toba_vocab_kbbi_2500_new.json.")
    parser.add_argument("--outfile", required=True, help="Output GGUF path.")
    parser.add_argument("--outtype", choices=("f16", "f32", "preserve"), default="f16")
    parser.add_argument(
        "--layout",
        choices=(LAYOUT_RAW, LAYOUT_LLAMA),
        default=LAYOUT_RAW,
        help="raw preserves PyTorch names; llama-runtime writes canonical llama.cpp tensor names.",
    )
    parser.add_argument(
        "--chat-template",
        choices=("none", "toba-specials", "sft-plain"),
        default="none",
        help="Optional tokenizer.chat_template metadata to embed in the GGUF.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate metadata and tensor names without writing GGUF.")
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    model_dir = resolve_input_path(args.model_dir) if args.model_dir else None
    checkpoint_path = resolve_input_path(args.checkpoint) if args.checkpoint else None
    outfile = Path(args.outfile)
    outfile.parent.mkdir(parents=True, exist_ok=True)

    config_path = resolve_side_file(args.config, model_dir, "config.json")
    vocab_path = resolve_side_file(args.vocab, model_dir, "toba_vocab_kbbi_2500_new.json")
    config = load_json(config_path)
    vocab_payload = load_json(vocab_path)

    source_names = collect_source_tensor_names(args)
    missing = [name for name in REQUIRED_TENSORS if name not in source_names]
    if missing:
        raise ValueError(f"Missing required tensors: {missing}")
    engram_count = sum(1 for name in source_names if name.startswith("engram_module."))
    if engram_count == 0:
        raise ValueError("No engram_module.* tensors found; refusing incomplete export.")

    if args.dry_run:
        print(f"source_tensors={len(source_names)}")
        print(f"engram_tensors={engram_count}")
        print("dry_run=ok")
        return 0

    writer = GGUFWriter(outfile, TOBA_ARCH, use_temp_file=False)
    chat_template = {
        "none": None,
        "toba-specials": TOBA_SPECIAL_CHAT_TEMPLATE,
        "sft-plain": TOBA_SFT_CHAT_TEMPLATE,
    }[args.chat_template]
    add_config_metadata(writer, config, vocab_payload, args.layout, chat_template)

    bool_encoded_names: list[str] = []
    bfloat16_promoted_names: list[str] = []
    tensor_count = 0
    total_bytes = 0

    source_iterator = iter_safetensors(model_dir) if model_dir is not None else iter_pt_checkpoint(checkpoint_path)  # type: ignore[arg-type]
    for name, array, source_name, original_dtype in iter_export_tensors(source_iterator, args.outtype, args.layout):
        if original_dtype == "bool":
            bool_encoded_names.append(source_name)
        elif original_dtype == "bfloat16":
            bfloat16_promoted_names.append(source_name)
        writer.add_tensor_info(name, array.shape, array.dtype, array.nbytes)
        tensor_count += 1
        total_bytes += array.nbytes
        print(f"indexed {tensor_count:04d}: {source_name} -> {name} shape={list(array.shape)} dtype={array.dtype}")

    if bool_encoded_names:
        writer.add_array("toba.tensor.bool_encoded_as_i8", bool_encoded_names)
    if bfloat16_promoted_names:
        writer.add_array("toba.tensor.bfloat16_promoted_to_f32", bfloat16_promoted_names)
    writer.add_uint32("toba.tensor.count", tensor_count)
    writer.add_uint32("toba.tensor.engram_count", engram_count)
    writer.add_uint64("toba.tensor.bytes", total_bytes)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()

    writer.write_ti_data_to_file()
    source_iterator = iter_safetensors(model_dir) if model_dir is not None else iter_pt_checkpoint(checkpoint_path)  # type: ignore[arg-type]
    for index, (name, array, source_name, _original_dtype) in enumerate(
        iter_export_tensors(source_iterator, args.outtype, args.layout),
        start=1,
    ):
        writer.write_tensor_data(array)
        print(f"wrote {index:04d}/{tensor_count:04d}: {source_name} -> {name}")

    writer.close()

    print(f"wrote {outfile}")
    print(f"tensor_count={tensor_count}")
    print(f"engram_count={engram_count}")
    print(f"bool_encoded_as_i8={len(bool_encoded_names)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

