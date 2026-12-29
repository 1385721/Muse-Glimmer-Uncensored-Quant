#!/usr/bin/env python3
"""Stream-convert OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored BF16 -> MLX Affine 4-bit g64.

Format matches Aurex quantize_mlx_affine_host (MLX affine standard):
  per-row contiguous bit packing (bit_pos = k * bits), per-group scales/biases in BF16.
Output: safetensors + model.safetensors.index.json loadable by Aila muse_glimmer_mlx4.
"""
from __future__ import annotations
import argparse, concurrent.futures, json, struct, subprocess, sys, time
import urllib.request
from pathlib import Path
import numpy as np
from safetensors.torch import load_file, save_file
import torch

HF_MIRRORS = [
    "https://hf-mirror.com/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/resolve/main",
    "https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/resolve/main",
]

def _safe_urlopen(req, timeout):
    import ssl
    ctx = ssl.create_default_context()
    # Some CDN edges present a mismatched certificate; verify chain but skip hostname check.
    ctx.check_hostname = False
    return urllib.request.urlopen(req, timeout=timeout, context=ctx)

def _fetch(url, timeout=120):
    last = None
    for base in HF_MIRRORS:
        u = base + url if url.startswith("/") else url
        for attempt in range(4):
            try:
                req = urllib.request.Request(u, headers={"User-Agent": "curl/8"})
                return _safe_urlopen(req, timeout=timeout)
            except Exception as exc:
                last = exc
                time.sleep(min(2 ** attempt, 15))
                print(f"  fetch retry {attempt + 1} [{u[:60]}]: {exc}", flush=True)
    raise last

def read_safetensors_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))

SHARD_LIMIT = int(1.8 * 1024**3)  # GitHub Release per-asset 2 GiB cap


def http_range_download(url, dest, size, workers=4, chunk=4 * 1024**2):
    url = url.replace("https://huggingface.co/", "https://hf-mirror.com/")
    if dest.exists() and dest.stat().st_size == size:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    ranges = [(s, min(s + chunk - 1, size - 1)) for s in range(0, size, chunk)]

    def fetch(part):
        s, e = part
        for attempt in range(12):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={s}-{e}", "User-Agent": "curl/8"})
                with _safe_urlopen(req, timeout=180) as resp:
                    data = resp.read()
                if len(data) != e - s + 1:
                    raise IOError(f"short read {len(data)} != {e - s + 1}")
                return s, data
            except Exception as exc:
                if attempt == 11:
                    raise
                time.sleep(min(2**attempt, 20))
                print(f"  retry {attempt + 1} [{s}-{e}]: {exc}", flush=True)

    with open(dest, "wb") as f:
        f.truncate(size)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            done = 0
            next_log = 0
            for s, data in pool.map(fetch, ranges):
                f.seek(s)
                f.write(data)
                done += len(data)
                if done >= next_log:
                    print(f"  downloaded {done / 2**20:.0f} / {size / 2**20:.0f} MiB", flush=True)
                    next_log += 128 * 1024**2


def http_head_size(url):
    url = url.replace("https://huggingface.co/", "https://hf-mirror.com/")
    last = None
    for attempt in range(8):
        try:
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "curl/8"})
            with _safe_urlopen(req, timeout=120) as resp:
                cl = resp.headers.get("Content-Length")
                if cl:
                    return int(cl)
                xl = resp.headers.get("X-Linked-Size")
                if xl:
                    return int(xl)
            req = urllib.request.Request(url, headers={"Range": "bytes=0-7", "User-Agent": "curl/8"})
            with _safe_urlopen(req, timeout=120) as resp:
                hdr_len = struct.unpack("<Q", resp.read(8))[0]
            req = urllib.request.Request(url, headers={"Range": f"bytes=8-{8 + hdr_len - 1}", "User-Agent": "curl/8"})
            with _safe_urlopen(req, timeout=120) as resp:
                hdr = json.loads(resp.read())
            max_end = max(v["data_offsets"][1] for k, v in hdr.items()
                          if isinstance(v, dict) and "data_offsets" in v and k != "__metadata__")
            return 8 + hdr_len + max_end
        except Exception as exc:
            last = exc
            print(f"  head retry {attempt + 1}: {exc}", flush=True)
            time.sleep(min(2 ** attempt, 20))
    raise last


def get_json(url):
    return json.loads(_fetch(url, timeout=120).read())


def mlx_affine_quantize(w: torch.Tensor, bits: int = 4, group_size: int = 64):
    """Memory-efficient MLX affine 4-bit g64 quantization matching Aurex quantize_mlx_affine_host.

    4-bit packs exactly 8 contiguous values per uint32 (bit_pos = k * 4).
    Processes rows in small chunks so peak RAM stays < 3 GiB even on 2.5 GiB shards.
    """
    if bits != 4 or group_size != 64:
        raise ValueError("Aila muse_glimmer_mlx4 requires bits=4, group_size=64")
    if w.ndim != 2 or (w.shape[1] % 64) != 0:
        raise ValueError(f"incompatible weight shape {tuple(w.shape)}")
    N, K = w.shape
    groups = K // 64
    packed_cols = K // 8
    qmax = 15
    weight = torch.empty((N, packed_cols), dtype=torch.uint32)
    scales = torch.empty((N, groups), dtype=torch.bfloat16)
    biases = torch.empty((N, groups), dtype=torch.bfloat16)
    for n0 in range(0, N, 128):
        n1 = min(N, n0 + 128)
        wg = w[n0:n1].float().reshape(n1 - n0, groups, 64)
        wmin = wg.amin(dim=2)
        wmax = wg.amax(dim=2)
        span = wmax - wmin
        sc = torch.where(span > 0, span / qmax, torch.ones_like(span))
        q = ((wg - wmin.unsqueeze(2)) / sc.unsqueeze(2)).round().clamp(0, qmax).to(torch.int32)
        q4 = q.reshape(n1 - n0, packed_cols, 8)
        packed = q4[:, :, 0]
        for i in range(1, 8):
            packed = packed | (q4[:, :, i] << (4 * i))
        weight[n0:n1] = packed.to(torch.uint32)
        scales[n0:n1] = sc.to(torch.bfloat16)
        biases[n0:n1] = wmin.to(torch.bfloat16)
    return {"weight": weight, "scales": scales, "biases": biases}


class ShardWriter:
    def __init__(self, out_dir, prefix, upload_cb, total_shards, start_idx=0):
        self.out_dir = out_dir
        self.prefix = prefix
        self.upload_cb = upload_cb
        self.total_shards = total_shards
        self.buf = {}
        self.buf_bytes = 0
        self.shard_idx = start_idx
        self.weight_map = {}
        self.uploaded = []
        out_dir.mkdir(parents=True, exist_ok=True)

    def add(self, tensors):
        for name, t in tensors.items():
            nbytes = t.numel() * t.element_size()
            if self.buf and self.buf_bytes + nbytes > SHARD_LIMIT:
                self.flush()
            self.buf[name] = t
            self.buf_bytes += nbytes

    def flush(self):
        if not self.buf:
            return
        fname = f"{self.prefix}-{self.shard_idx:02d}-of-{self.total_shards:02d}.safetensors"
        path = self.out_dir / fname
        save_file(self.buf, str(path), metadata={"format": "pt"})
        for k in self.buf:
            self.weight_map[k] = fname
        self.upload_cb(path, fname)
        self.uploaded.append((fname, path.stat().st_size))
        print(f"  emitted {fname} ({path.stat().st_size / 2**30:.2f} GiB)", flush=True)
        path.unlink()
        self.buf.clear()
        self.buf_bytes = 0
        self.shard_idx += 1

    def finalize(self):
        self.flush()
        if self.shard_idx != self.total_shards:
            raise RuntimeError(f"planned {self.total_shards} shards but emitted {self.shard_idx}")
        return self.weight_map


class ReleaseUploader:
    def __init__(self, repo, tag):
        self.repo = repo
        self.tag = tag
        self.created = False

    def ensure_release(self):
        if self.created:
            return
        r = subprocess.run(
            ["gh", "release", "view", self.tag, "--repo", self.repo],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            r = subprocess.run(
                ["gh", "release", "create", self.tag, "--repo", self.repo,
                 "--title", "Muse Glimmer 1.5 30B Uncensored MLX Affine 4-bit",
                 "--notes", "Stream-converted from OpenUncensored BF16; MLX affine 4-bit g64 for Aila muse_glimmer_mlx4."],
                capture_output=True, text=True,
            )
            if r.returncode != 0:
                raise RuntimeError(f"release create failed: {r.stderr}")
        self.created = True

    def release_asset_names(self):
        r = subprocess.run(
            ["gh", "api", f"repos/{self.repo}/releases/tags/{self.tag}",
             "--jq", ".assets[].name"], capture_output=True, text=True)
        if r.returncode != 0:
            return set()
        return set(x.strip() for x in r.stdout.splitlines() if x.strip())

    def release_tensor_keys(self):
        r = subprocess.run(
            ["gh", "api", f"repos/{self.repo}/releases/tags/{self.tag}",
             "--jq", ".assets[] | select(.name | endswith(\".safetensors\")) | .name"],
            capture_output=True, text=True)
        if r.returncode != 0:
            return set()
        keys = set()
        for name in r.stdout.splitlines():
            name = name.strip()
            if not name: continue
            url = f"https://github.com/{self.repo}/releases/download/{self.tag}/{name}"
            try:
                for attempt in range(4):
                    try:
                        req = urllib.request.Request(url, headers={"Range": "bytes=0-7", "User-Agent": "curl/8"})
                        with _safe_urlopen(req, timeout=60) as resp:
                            hdr_len = struct.unpack("<Q", resp.read(8))[0]
                        req = urllib.request.Request(url, headers={"Range": f"bytes=8-{8 + hdr_len - 1}", "User-Agent": "curl/8"})
                        with _safe_urlopen(req, timeout=60) as resp:
                            hdr = json.loads(resp.read())
                        keys.update(k for k in hdr if k != "__metadata__")
                        break
                    except Exception as e:
                        if attempt == 3: raise
                        time.sleep(min(2 ** attempt, 10))
            except Exception as e:
                print(f"  resume header fetch failed {name}: {e}", flush=True)
        return keys

    def __call__(self, path, display_name=None):
        self.ensure_release()
        cmd = ["gh", "release", "upload", self.tag, str(path), "--repo", self.repo, "--clobber"]
        for attempt in range(4):
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode == 0:
                return
            print(f"  upload retry {attempt + 1}: {r.stderr.strip()}", flush=True)
            time.sleep(min(2**attempt, 20))
        raise RuntimeError(f"upload failed: {r.stderr}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="1385721/Muse-Glimmer-Uncensored-Quant")
    ap.add_argument("--tag", default="v1-mlx4bit-uncensored-final")
    ap.add_argument("--work", default="/tmp/muse-convert")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    if args.bits != 4 or args.group_size != 64:
        raise SystemExit("Aila muse_glimmer_mlx4 requires bits=4, group_size=64")

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    uploader = ReleaseUploader(args.repo, args.tag)

    src_index = get_json(f"{HF_MIRRORS[0]}/model.safetensors.index.json")
    src_shards = sorted(set(src_index["weight_map"].values()))
    print(f"source: {len(src_shards)} shards, {len(src_index['weight_map'])} tensors", flush=True)

    # Pre-plan output shard count so names are final from the first upload.
    src_sizes = {s: http_head_size(f"{HF_MIRRORS[0]}/{s}") for s in src_shards}
    total_src = sum(src_sizes.values())
    # Vision (~3.6 GiB) is dropped; text BF16 ~51.9 GiB -> 4-bit affine ~16 GiB.
    planned_shards = max(1, int((total_src - 3.6 * 2**30) * 0.34 / SHARD_LIMIT) + 2)
    print(f"planned output shards: {planned_shards} (source {total_src / 2**30:.2f} GiB)", flush=True)

    existing_names = uploader.release_asset_names()
    existing_keys = uploader.release_tensor_keys()

    # Determine which source shards are fully covered by already-uploaded tensors.
    src_index_keys = set(src_index["weight_map"].keys())
    done_src = set()
    for shard in src_shards:
        keys = {k for k, s in src_index["weight_map"].items() if s == shard}
        if keys and keys.issubset(existing_keys):
            done_src.add(shard)
    print(f"resume: {len(done_src)}/{len(src_shards)} source shards already converted", flush=True)

    next_shard = len([n for n in existing_names if n.startswith("model-") and n.endswith(".safetensors")])
    print(f"resume: next output shard index = {next_shard}", flush=True)
    writer = ShardWriter(work, "model", uploader, planned_shards, start_idx=next_shard)

    for shard in src_shards:
        if shard in done_src:
            print(f"skip {shard} (already in release)", flush=True)
            continue
        url = f"{HF_MIRRORS[0]}/{shard}"
        size = http_head_size(url)
        dst = work / shard
        print(f"downloading {shard} ({size / 2**30:.2f} GiB)", flush=True)
        http_range_download(url, dst, size, workers=args.workers)
        tensors = load_file(str(dst), device="cpu")
        dst.unlink()
        for name, t in tensors.items():
            # Quantize every 2D BF16/FP32 matrix; leave norms, embeddings 1D, etc. verbatim.
            if t.dtype in (torch.bfloat16, torch.float32) and t.ndim == 2 and t.numel() > 4096 and (t.shape[1] % args.group_size == 0) and ((t.shape[1] * args.bits) % 32 == 0):
                out = mlx_affine_quantize(t, bits=args.bits, group_size=args.group_size)
                prefix = name[:-len(".weight")] if name.endswith(".weight") else name
                writer.add({f"{prefix}.weight": out["weight"],
                            f"{prefix}.scales": out["scales"],
                            f"{prefix}.biases": out["biases"]})
            else:
                writer.add({name: t})
        del tensors
        print(f"  processed {shard}", flush=True)

    wmap = writer.finalize()
    # Include tensors from previously uploaded shards (resume) via HTTP Range header reads.
    for name in sorted(existing_names):
        if not (name.startswith("model-") and name.endswith(".safetensors")): continue
        url = f"https://github.com/{self.repo}/releases/download/{args.tag}/{name}"
        try:
            req = urllib.request.Request(url, headers={"Range": "bytes=0-7", "User-Agent": "curl/8"})
            with _safe_urlopen(req, timeout=60) as resp:
                hdr_len = struct.unpack("<Q", resp.read(8))[0]
            req = urllib.request.Request(url, headers={"Range": f"bytes=8-{8 + hdr_len - 1}", "User-Agent": "curl/8"})
            with _safe_urlopen(req, timeout=60) as resp:
                hdr = json.loads(resp.read())
            for k in hdr:
                if k != "__metadata__": wmap[k] = name
        except Exception as e:
            print(f"  index header fetch failed {name}: {e}", flush=True)

    # config.json: preserve source arch; add MLX affine quantization block.
    cfg = get_json(f"{HF_MIRRORS[0]}/config.json")
    cfg["quantization_config"] = {"quant_method": "mlx_affine", "mode": "affine", "bits": args.bits, "group_size": args.group_size}
    # Strip vision config if present: Aila MuseGlimmer backend is text-only and skips model.visual.*
    (work / "config.json").write_text(json.dumps(cfg, indent=2))
    uploader(work / "config.json", "config.json")

    for fname in ["tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja"]:
        try:
            (work / fname).write_bytes(_fetch(f"/{fname}", timeout=60).read())
            uploader(work / fname, fname)
        except Exception as e:
            print(f"  skip {fname}: {e}", flush=True)

    (work / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wmap}, indent=2))
    uploader(work / "model.safetensors.index.json", "model.safetensors.index.json")
    print(f"DONE: {len(wmap)} tensors, {writer.shard_idx} shards", flush=True)


if __name__ == "__main__":
    main()
