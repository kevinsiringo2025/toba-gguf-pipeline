# Convert to Safetensors

Script:
- `convert_checkpoint_to_hf_shards.py`

## Install dependency

```powershell
.\.venv-win\Scripts\python.exe -m pip install safetensors
```

## Example: convert `best_result.pt` to HF-style shards

Run from `D:\Projects\TOBA\HuggingFace_GGUF\gguf_model`:

```powershell
.\.venv-win\Scripts\python.exe .\tools\checkpoint\convert_checkpoint_to_hf_shards.py `
  --checkpoint D:\path\to\best_result.pt `
  --output-dir .\models\hf_exports\sft `
  --max-shard-size 5GB `
  --copy-file .\models\hf_exports\sft\toba_vocab_kbbi_2500_new.json `
  --copy-file .\models\hf_exports\sft\toba.py
```

Output format:
- `model-00001-of-0000N.safetensors`
- `model-00002-of-0000N.safetensors`
- `model.safetensors.index.json`

## Notes

- Keep `config.json`, `toba.py`, and `toba_vocab_kbbi_2500_new.json` in the same output folder before converting to GGUF or uploading to Hugging Face.
- If upload stability is an issue, use smaller shards like `--max-shard-size 2GB`.

