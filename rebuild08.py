#!/usr/bin/env python3
"""Rebuild model-08-of-11.safetensors from source shards 11/12 for missing text tensors."""
from __future__ import annotations
import json, os, ssl, struct, subprocess, time, urllib.request
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file, save_file

REPO = "1385721/Muse-Glimmer-Uncensored-Quant"
TAG = "v1-mlx4bit-uncensored-final"
SRC = "https://hf-mirror.com/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/resolve/main"
REL = f"https://github.com/{REPO}/releases/download/{TAG}"
WORK = Path("/tmp/muse-rebuild08")
WORK.mkdir(parents=True, exist_ok=True)
CTX = ssl.create_default_context()
CTX.check_hostname = False


def fetch(url, timeout=180, retries=6):
    last = None
    for a in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "curl/8"}), timeout=timeout, context=CTX) as r:
                return r.read()
        except Exception as e:
            last = e
            print(f"  fetch retry {a+1}: {e}", flush=True)
            time.sleep(min(2 ** a, 15))
    raise last


def range_fetch(url, s, e, timeout=180, retries=6):
    last = None
    for a in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={s}-{e}", "User-Agent": "curl/8"})
            with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
                data = r.read()
            if len(data) != e - s + 1:
                raise IOError(f"short read {len(data)}")
            return data
        except Exception as e:
            last = e
            print(f"  range retry {a+1} [{s}-{e}]: {e}", flush=True)
            time.sleep(min(2 ** a, 15))
    raise last


def header(url):
    n = struct.unpack("<Q", range_fetch(url, 0, 7, timeout=60))[0]
    return json.loads(range_fetch(url, 8, 8 + n - 1, timeout=60))


def mlx_affine_quantize(w, bits=4, group_size=64):
    if w.ndim != 2 or (w.shape[1] % 64):
        return None
    N, K = w.shape
    groups, packed_cols = K // 64, K // 8
    weight = torch.empty((N, packed_cols), dtype=torch.uint32)
    scales = torch.empty((N, groups), dtype=torch.bfloat16)
    biases = torch.empty((N, groups), dtype=torch.bfloat16)
    for n0 in range(0, N, 128):
        n1 = min(N, n0 + 128)
        wg = w[n0:n1].float().reshape(n1 - n0, groups, 64)
        wmin, wmax = wg.amin(dim=2), wg.amax(dim=2)
        span = wmax - wmin
        sc = torch.where(span > 0, span / 15.0, torch.ones_like(span))
        q = ((wg - wmin.unsqueeze(2)) / sc.unsqueeze(2)).round().clamp(0, 15).to(torch.int32)
        q4 = q.reshape(n1 - n0, packed_cols, 8)
        packed = q4[:, :, 0]
        for i in range(1, 8):
            packed = packed | (q4[:, :, i] << (4 * i))
        weight[n0:n1] = packed.to(torch.uint32)
        scales[n0:n1] = sc.to(torch.bfloat16)
        biases[n0:n1] = wmin.to(torch.bfloat16)
    return {"weight": weight, "scales": scales, "biases": biases}


def main():
    # 1. Current release shards (00..07) + index
    assets = subprocess.run(["gh", "release", "view", TAG, "--repo", REPO, "--json", "assets", "--jq", ".assets[].name"],
                            capture_output=True, text=True, check=True).stdout.splitlines()
    shards = sorted(a.strip() for a in assets if a.startswith("model-") and a.endswith(".safetensors"))
    print("existing shards:", shards, flush=True)
    idx = json.loads(fetch(f"{REL}/model.safetensors.index.json", timeout=60))
    wmap = idx["weight_map"]
    print("index tensors:", len(wmap), flush=True)

    # 2. Source text tensors that are missing from existing shards
    src_idx = json.loads(fetch(f"{SRC}/model.safetensors.index.json", timeout=60))["weight_map"]
    vis = {k for k in src_idx if ".visual." in k or "vision" in k.lower()}
    text = set(src_idx) - vis
    have_names = set(wmap)
    missing = set()
    for k in text:
        if k in have_names:
            missing.add(k)
        elif k.endswith(".weight") and not any(k + s in have_names for s in (".scales", ".biases")):
            missing.add(k)
    if not missing:
        raise RuntimeError("no missing tensors detected; refusing to write empty shard")
    print("missing source tensors:", len(missing), flush=True)
    for k in sorted(missing):
        print("  ", k, "<==", src_idx[k], flush=True)

    # 3. Download only needed source shards, extract missing tensors, quantize
    out = {}
    for shard in sorted({src_idx[k] for k in missing}):
        url = f"{SRC}/{shard}"
        h = header(url)
        data_off = 8 + struct.unpack("<Q", range_fetch(url, 0, 7, timeout=60))[0]
        wanted = {k: v for k, v in h.items() if k in missing}
        spans = sorted((v["data_offsets"][0], v["data_offsets"][1]) for v in wanted.values())
        groups = []
        for s, e in spans:
            if groups and s == groups[-1][1]:
                groups[-1] = (groups[-1][0], e)
            else:
                groups.append((s, e))
        blob = b"".join(range_fetch(url, data_off + s, data_off + e - 1) for s, e in groups)
        for k, v in wanted.items():
            s, e = v["data_offsets"]
            buf = blob[s - groups[0][0]: e - groups[0][0]]
            t = torch.frombuffer(bytearray(buf), dtype=torch.bfloat16).reshape(v["shape"]).clone()
            q = mlx_affine_quantize(t)
            if q is not None:
                prefix = k[:-7]
                for suf, qt in q.items():
                    out[prefix + "." + suf] = qt
            else:
                out[k] = t
            print(f"  rebuilt {k} {tuple(t.shape)} -> {list(out.keys())[-1]}", flush=True)
        del blob

    # 4. Save and upload model-08-of-11.safetensors
    name = "model-08-of-11.safetensors"
    path = WORK / name
    save_file(out, str(path), metadata={"format": "pt"})
    print(f"saved {name}: {len(out)} tensors, {path.stat().st_size} bytes", flush=True)
    subprocess.run(["gh", "release", "upload", TAG, str(path), "--repo", REPO], check=True)
    print("uploaded", name, flush=True)

    # 5. Update index
    for k in out:
        wmap[k] = name
    idx["weight_map"] = {k: wmap[k] for k in sorted(wmap)}
    (WORK / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2))
    subprocess.run(["gh", "release", "delete-asset", TAG, "model.safetensors.index.json", "--repo", REPO, "--yes"], check=True)
    subprocess.run(["gh", "release", "upload", TAG, str(WORK / "model.safetensors.index.json"), "--repo", REPO], check=True)
    print(f"DONE: {len(wmap)} tensors, {len(set(wmap.values()))} shards", flush=True)


if __name__ == "__main__":
    main()
