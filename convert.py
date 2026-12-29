#!/usr/bin/env python3
"""Stream-convert OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored BF16 -> MLX Affine 3-bit g64.

Pattern: Swift2Aila-NF4 — download shard, quantize, pack, upload, delete.
Output: MLX Affine safetensors that Aila muse_glimmer_mlx4 loads natively.
"""
from __future__ import annotations
import argparse, concurrent.futures, json, os, struct, subprocess, sys, time
import urllib.request
from pathlib import Path
import numpy as np
from safetensors.torch import load_file, save_file
import torch

HF_SRC = "https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/resolve/main"
SHARD_LIMIT = int(1.8 * 1024**3)

def http_range_download(url, dest, size, workers=2, chunk=16*1024**2):
    if dest.exists() and dest.stat().st_size == size:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    ranges = [(s, min(s+chunk-1, size-1)) for s in range(0, size, chunk)]
    def fetch(part):
        s, e = part
        for attempt in range(8):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={s}-{e}", "User-Agent": "curl/8"})
                with urllib.request.urlopen(req, timeout=180) as resp:
                    data = resp.read()
                if len(data) != e - s + 1:
                    raise IOError(f"short read {len(data)} != {e-s+1}")
                return s, data
            except Exception as exc:
                if attempt == 7: raise
                time.sleep(min(2**attempt, 30))
                print(f"  retry {attempt+1}: {exc}", flush=True)
    with open(dest, "wb") as f:
        f.truncate(size)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for s, data in pool.map(fetch, ranges):
                f.seek(s)
                f.write(data)

def http_head_size(url):
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "curl/8"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        cl = resp.headers.get("Content-Length")
        if cl: return int(cl)
    req = urllib.request.Request(url, headers={"Range": "bytes=0-7", "User-Agent": "curl/8"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        hdr_len = struct.unpack("<Q", resp.read(8))[0]
    req = urllib.request.Request(url, headers={"Range": f"bytes=8-{8+hdr_len-1}", "User-Agent": "curl/8"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        hdr = json.loads(resp.read())
    max_end = max(v["data_offsets"][1] for v in hdr.values() if isinstance(v, dict) and "data_offsets" in v)
    return 8 + hdr_len + max_end

def get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())

def mlx_affine_quantize(w: torch.Tensor, bits: int = 3, group_size: int = 64):
    """Quantize to MLX affine format: packed uint32 weights + scales + biases."""
    flat = w.reshape(-1).float()
    n = flat.numel()
    groups = (n + group_size - 1) // group_size
    # pad
    pad = groups * group_size - n
    if pad:
        flat = torch.cat([flat, torch.zeros(pad)])
    w_groups = flat.reshape(groups, group_size)
    # per-group scale and bias (affine: w ≈ q * scale + bias)
    absmax = w_groups.abs().amax(dim=1)
    absmin = w_groups.amin(dim=1)
    # symmetric-ish affine
    scale = (absmax - absmin) / (2**bits - 1)
    bias = absmin
    scale = scale.clamp(min=1e-8)
    # quantize
    q = ((w_groups - bias.unsqueeze(1)) / scale.unsqueeze(1)).round().clamp(0, 2**bits - 1)
    # pack into uint32 (8 values per uint32 for 4-bit, or 10 for 3-bit... 
    # MLX affine packs along inner dim, 32 bits per uint32)
    bits_per_val = bits
    vals_per_u32 = 32 // bits_per_val
    q_flat = q.reshape(-1)
    num_padded = ((q_flat.numel() + vals_per_u32 - 1) // vals_per_u32) * vals_per_u32
    if num_padded > q_flat.numel():
        q_flat = torch.cat([q_flat, torch.zeros(num_padded - q_flat.numel())])
    q_u32 = torch.zeros(num_padded // vals_per_u32, dtype=torch.uint32)
    for i in range(vals_per_u32):
        q_u32 |= q_flat[i::vals_per_u32].to(torch.uint32) << torch.tensor(i * bits_per_val, dtype=torch.uint32)
    return {
        "weight": q_u32,
        "scales": scale.to(torch.bfloat16),
        "biases": bias.to(torch.bfloat16),
    }

class ShardWriter:
    def __init__(self, out_dir, prefix, upload_cb):
        self.out_dir = out_dir; self.prefix = prefix; self.upload_cb = upload_cb
        self.buf = {}; self.buf_bytes = 0; self.shard_idx = 0
        self.weight_map = {}; self.sha_sums = {}
        out_dir.mkdir(parents=True, exist_ok=True)
    def add(self, tensors):
        for name, t in tensors.items():
            nbytes = t.numel() * t.element_size()
            if self.buf and self.buf_bytes + nbytes > SHARD_LIMIT:
                self.flush()
            self.buf[name] = t; self.buf_bytes += nbytes
    def flush(self):
        if not self.buf: return
        fname = f"{self.prefix}-{self.shard_idx:02d}-of-UNKNOWN.safetensors"
        path = self.out_dir / fname
        save_file(self.buf, str(path), metadata={"format": "pt"})
        for k in self.buf: self.weight_map[k] = fname
        self.upload_cb(path)
        self.sha_sums[fname] = self.upload_cb.sha256(path)
        print(f"  emitted {fname} ({path.stat().st_size/2**30:.2f} GiB)", flush=True)
        path.unlink(); self.buf.clear(); self.buf_bytes = 0; self.shard_idx += 1
    def finalize(self):
        self.flush()
        total = self.shard_idx
        for old in sorted(set(self.weight_map.values())):
            src = self.out_dir / old
            if not src.exists(): continue
            new = old.replace("-of-UNKNOWN", f"-of-{total:02d}")
            dst = self.out_dir / new; src.rename(dst)
            for k, v in list(self.weight_map.items()):
                if v == old: self.weight_map[k] = new
            if old in self.sha_sums: self.sha_sums[new] = self.sha_sums.pop(old)
        return self.weight_map, self.sha_sums

class ReleaseUploader:
    def __init__(self, repo, tag):
        self.repo = repo; self.tag = tag; self.created = False
    def sha256(self, path):
        import hashlib
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for blk in iter(lambda: f.read(16*1024**2), b""): h.update(blk)
        return h.hexdigest()
    def ensure_release(self):
        if self.created: return
        subprocess.run(["gh", "release", "create", self.tag, "--repo", self.repo,
                       "--title", "Muse Glimmer 1.5 30B Uncensored MLX Affine 3-bit",
                       "--notes", "Stream-converted from OpenUncensored BF16; 3-bit g64 for Aila/A770."],
                       capture_output=True, text=True)
        self.created = True
    def __call__(self, path):
        self.ensure_release()
        cmd = ["gh", "release", "upload", self.tag, str(path), "--repo", self.repo, "--clobber"]
        for attempt in range(4):
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode == 0: return
            print(f"  upload retry {attempt+1}", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="1385721/Muse-Glimmer-Uncensored-Quant")
    ap.add_argument("--tag", default="v1-mlx3bit-uncensored")
    ap.add_argument("--work", default="/tmp/muse-convert")
    ap.add_argument("--bits", type=int, default=3)
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    work = Path(args.work); work.mkdir(parents=True, exist_ok=True)
    uploader = ReleaseUploader(args.repo, args.tag)

    src_index = get_json(f"{HF_SRC}/model.safetensors.index.json")
    src_shards = sorted(set(src_index["weight_map"].values()))
    print(f"source: {len(src_shards)} shards, {len(src_index['weight_map'])} tensors", flush=True)

    writer = ShardWriter(work, "model", uploader)

    for shard in src_shards:
        url = f"{HF_SRC}/{shard}"
        size = http_head_size(url)
        dst = work / shard
        print(f"downloading {shard} ({size/2**30:.2f} GiB)", flush=True)
        http_range_download(url, dst, size, workers=args.workers)
        tensors = load_file(str(dst), device="cpu")
        dst.unlink()
        for name, t in tensors.items():
            if t.dtype in (torch.bfloat16, torch.float32) and t.numel() > 4096:
                # quantize linear weights
                out = mlx_affine_quantize(t, bits=args.bits, group_size=args.group_size)
                writer.add({f"{name}.weight": out["weight"],
                           f"{name}.scales": out["scales"],
                           f"{name}.biases": out["biases"]})
            else:
                writer.add({name: t})
        del tensors
        print(f"  processed {shard}", flush=True)

    wmap, sha = writer.finalize()

    # config + tokenizer
    cfg = get_json(f"{HF_SRC}/config.json")
    cfg["quantization_config"] = {"quant_method": "mlx_affine", "bits": args.bits, "group_size": args.group_size}
    (work / "config.json").write_text(json.dumps(cfg, indent=2))
    uploader(work / "config.json")

    for fname in ["tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja"]:
        try:
            req = urllib.request.Request(f"{HF_SRC}/{fname}", headers={"User-Agent": "curl/8"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                (work / fname).write_bytes(resp.read())
            uploader(work / fname)
        except Exception as e:
            print(f"  skip {fname}: {e}", flush=True)

    (work / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wmap}, indent=2))
    uploader(work / "model.safetensors.index.json")
    print(f"DONE: {len(wmap)} tensors", flush=True)

if __name__ == "__main__":
    main()
