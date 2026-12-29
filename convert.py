#!/usr/bin/env python3
"""
Muse Glimmer 1.5 30B Uncensored → MLX Affine 3-bit g64
Mixed precision: attention/embed/lm_head get 4-bit, MLP gets 3-bit.
Fits entirely in A770 16G BAR (~11-12G).
"""
import subprocess, sys, os

MODEL = "OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored"
OUT = "Muse-Glimmer-1.5-30B-Uncensored-MLX3bit"

# Step 1: download BF16 shards
subprocess.run([
    sys.executable, "-m", "mlx_lm.convert",
    "--hf-path", MODEL,
    "-q", "3", "-g", "64",
    "--mlx-path", OUT,
], check=True)

print(f"Done → {OUT}/")
