# Custom C++ Changes

This package includes a patched `llama.cpp` runtime with custom support for the TOBA GPT-2 Engram architecture.

## Key Files

```text
runtime/llama.cpp/src/toba-engram.cpp
runtime/llama.cpp/src/toba-engram.h
runtime/llama.cpp/src/models/toba-gpt2-engram.cpp
```

These files implement the TOBA Engram runtime path, including token-history hashing, Engram state handling, and the TOBA GPT-2 + Engram forward pass.

## Runtime Integration

The TOBA architecture is registered and wired into llama.cpp through:

```text
runtime/llama.cpp/src/llama-arch.cpp
runtime/llama.cpp/src/llama-arch.h
runtime/llama.cpp/src/llama-hparams.cpp
runtime/llama.cpp/src/llama-hparams.h
runtime/llama.cpp/src/llama-model.cpp
runtime/llama.cpp/src/llama-model.h
runtime/llama.cpp/src/llama-vocab.cpp
runtime/llama.cpp/src/models/models.h
runtime/llama.cpp/src/CMakeLists.txt
```

These changes add the `toba-gpt2-engram` architecture, TOBA metadata loading, tensor mapping for `engram_module.*`, tokenizer support, and model graph selection.

## GGML

The patched `ggml` source is included at:

```text
runtime/llama.cpp/ggml/
```
