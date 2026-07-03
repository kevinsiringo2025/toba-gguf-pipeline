# Pipeline Readme

## Purpose

This package provides the code needed to build a TOBA GGUF runtime artifact from a Hugging Face safetensors export.

The expected flow is:

```text
Hugging Face safetensors
-> GGUF F16
-> GGUF Q4_K_M
-> local inference smoke test
```

## Package Layout

```text
requirements.txt              Python dependencies for pipeline tools
tools/checkpoint/             Optional checkpoint-to-safetensors conversion
tools/gguf_toba/              TOBA GGUF exporter, validator, and tokenizer checks
runtime/llama.cpp/            Patched llama.cpp source tree
templates/                    Chat templates
scripts/                      Local smoke-test helpers
models/hf_exports/sft/        Input safetensors export location
models/gguf/f16/              F16 GGUF output location
models/gguf/q4/               Q4 GGUF output location
```

## Python Dependencies

Install the pipeline dependencies from:

```text
requirements.txt
```

The patched llama.cpp tree also includes its own upstream Python requirements under:

```text
runtime/llama.cpp/requirements.txt
```

## Required Model Export

Place the Hugging Face safetensors export in:

```text
models/hf_exports/sft/
```

The directory should contain either a single weight file:

```text
model.safetensors
```

or sharded weights:

```text
model-00001-of-*.safetensors
model.safetensors.index.json
```

It must also include:

```text
export_config.json
toba_vocab_kbbi_2500_new.json
toba.py
```

## Runtime Build

Build the patched llama.cpp source from:

```text
runtime/llama.cpp/
```

The pipeline expects these tools after build:

```text
runtime/llama.cpp/build/bin/Release/llama-cli.exe
runtime/llama.cpp/build/bin/Release/llama-quantize.exe
```

## Conversion Workflow

Main stages:

```text
1. Export safetensors to F16 GGUF with tools/gguf_toba/export_toba_gguf.py
2. Quantize F16 GGUF to Q4_K_M with llama-quantize
3. Validate the Q4 GGUF with tools/gguf_toba/validate_toba_gguf.py
4. Run a local smoke test with scripts/run_sft_chat_stateless.ps1
```


## Build Artifacts

Export the Hugging Face safetensors model to GGUF F16 with:

```text
python tools/gguf_toba/export_toba_gguf.py ^
  --model-dir models/hf_exports/sft ^
  --config models/hf_exports/sft/export_config.json ^
  --vocab models/hf_exports/sft/toba_vocab_kbbi_2500_new.json ^
  --outfile models/gguf/f16/toba-f16.gguf ^
  --outtype f16 ^
  --layout llama-runtime ^
  --chat-template toba-specials
```

Quantize the F16 GGUF to Q4_K_M with:

```text
runtime/llama.cpp/build/bin/Release/llama-quantize.exe ^
  models/gguf/f16/toba-f16.gguf ^
  models/gguf/q4/toba-Q4_K_M.gguf ^
  Q4_K_M 8
```

Validate the quantized GGUF with:

```text
python tools/gguf_toba/validate_toba_gguf.py ^
  --gguf models/gguf/q4/toba-Q4_K_M.gguf
```
## Runtime Patches

Custom runtime changes are documented in:

```text
RUNTIME_PATCHES.md
```

