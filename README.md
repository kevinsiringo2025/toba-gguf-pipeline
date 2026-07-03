# TOBA GGUF Pipeline Source Package

This package contains the source code required to convert a TOBA safetensors export into GGUF F16, quantize it to Q4, and run a local inference smoke test with the patched llama.cpp runtime.

## Documentation

- `PIPELINE_README.md` - package layout and pipeline workflow
- `RUNTIME_PATCHES.md` - custom llama.cpp runtime changes
- `requirements.txt` - Python dependencies for the TOBA pipeline tools

## Entry Points

```text
tools/gguf_toba/export_toba_gguf.py
tools/gguf_toba/validate_toba_gguf.py
runtime/llama.cpp/
scripts/run_sft_chat_stateless.ps1
```

Model files are expected to be downloaded separately into `models/hf_exports/sft/`.
## Pipeline Summary

```text
models/hf_exports/sft/
-> tools/gguf_toba/export_toba_gguf.py
-> models/gguf/f16/
-> runtime/llama.cpp/build/bin/Release/llama-quantize.exe
-> models/gguf/q4/
```

For full commands, see `PIPELINE_README.md`.

