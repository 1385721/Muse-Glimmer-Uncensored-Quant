# Muse Glimmer 1.5 30B — Uncensored MLX Affine Quant

OpenUncensored abliterated Muse Glimmer 1.5 30B, quantized to MLX Affine for Aila/A770 (16G BAR).

## What this is
- Base: `OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored` (BF16, refusal direction removed)
- Target format: `mlx_affine` (Aila native, zero-conversion load)
- Recommended: **3-bit, group_size=64** → ~11-12G, fits entirely in A770 16G

## Usage (Aila)
```sh
./AilaServer --model ./Muse-Glimmer-1.5-30B-Uncensored-MLX3bit \
  --backend muse_glimmer_mlx4 \
  --dflash2-model <dflash-4bit-path> \
  --context 491520 --kv-type auto --sessions 1
```

## Convert locally
```sh
pip install mlx-lm
mlx_lm.convert --hf-path OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored -q 3 -g 64 --mlx-path output/
```

## GitHub Actions
Push a button → downloads BF16 (sharded) → converts → artifact ready.
Input: `bits` (default 3), `group_size` (default 64).
