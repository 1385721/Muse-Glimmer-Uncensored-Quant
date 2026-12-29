# Muse Glimmer 1.5 30B — Uncensored MLX Affine 4-bit Quant

OpenUncensored abliterated Muse Glimmer 1.5 30B, converted to MLX Affine 4-bit g64 for Aila `muse_glimmer_mlx4` on Intel Arc A770 16G.

- Base: `OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored` (BF16, abliterated)
- Format: `mlx_affine` 4-bit, `group_size=64`, BF16 scales/biases (Aila native zero-conversion load)
- Output: sharded safetensors + `model.safetensors.index.json`, `config.json`, tokenizer files

## Usage (AilaServer)
```sh
./AilaServer --model <release extract dir> \
  --backend muse_glimmer_mlx4 \
  --dflash2-model <Muse-Glimmer-1.5-30B-INT4-assistant path> \
  --context 16384 --sessions 1
```
Note: `muse_glimmer_mlx4` uses BF16 KV cache resident in VRAM; `--kv-type auto` resolves to `bf16` (int8 is only supported by `qwen4exp_nf4`).

## GitHub Actions
`workflow_dispatch` with `bits=4`, `group_size=64`, `tag=v1-mlx4bit-uncensored`.
Downloads BF16 shards one at a time, quantizes to MLX affine layout matching Aurex `quantize_mlx_affine_host`, uploads directly to Release.
