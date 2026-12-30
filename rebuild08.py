#!/usr/bin/env python3
"""Rebuild model-08-of-11.safetensors from source shards 11/12 for layers 50/51 text tensors."""
from __future__ import annotations
import json, os, ssl, struct, subprocess, time, urllib.request
from pathlib import Path
import torch
from safetensors.torch import save_file

REPO = "1385721/Muse-Glimmer-Uncensored-Quant"
TAG = "v1-mlx4bit-uncensored-final"
SRC = "https://hf-mirror.com/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/resolve/main"
WORK = Path("/tmp/muse-rebuild08")
WORK.mkdir(parents=True, exist_ok=True)
CTX = ssl.create_default_context()
CTX.check_hostname = False

EXPECTED_SHARDS = [f"model-{i:02d}-of-11.safetensors" for i in range(9)]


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
    # Authoritative wmap via gh api (GitHub Release CDN can serve stale bytes).
    aid = subprocess.run(
        ["gh", "api", f"repos/{REPO}/releases/tags/{TAG}",
         "--jq", '.assets[] | select(.name=="model.safetensors.index.json") | .id'],
        capture_output=True, text=True, check=True).stdout.strip()
    idx_bytes = subprocess.run(
        ["gh", "api", f"repos/{REPO}/releases/assets/{aid}", "-H", "Accept: application/octet-stream"],
        capture_output=True, check=True).stdout
    idx = json.loads(idx_bytes)
    (WORK / "model.safetensors.index.json").write_bytes(idx_bytes)
    wmap = {k: v for k, v in idx["weight_map"].items()
            if v in EXPECTED_SHARDS and v != "model-08-of-11.safetensors"}
    print("index tensors (excluding model-08):", len(wmap), flush=True)
    # Determine missing source text tensors from actual headers of shards 00..07.
    src_idx = json.loads(fetch(f"{SRC}/model.safetensors.index.json", timeout=60))["weight_map"]
    vis = {k for k in src_idx if ".visual." in k or "vision" in k.lower()}
    text = set(src_idx) - vis
    have = set(wmap)
    for shard in EXPECTED_SHARDS[:-1]:
        url = f"https://github.com/{REPO}/releases/download/{TAG}/{shard}"
        h = header(url)
        have.update(k for k in h if k != "__metadata__")
    missing = {k for k in text
               if k not in have and not (k.endswith(".weight") and (k + ".scales") in have)}
    print("missing source tensors:", len(missing), flush=True)
    if not missing:
        raise RuntimeError("no missing tensors; refusing to write empty shard")
    for k in sorted(missing):
        print("  ", k, "<==", src_idx[k], flush=True)
    assert len(missing) == 21, f"expected 21 missing tensors, got {len(missing)}"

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
        del blob
        print(f"  processed {shard}: {len(wanted)} tensors", flush=True)

    assert len(out) == 49, f"expected 49 output tensors, got {len(out)}"
    name = "model-08-of-11.safetensors"
    path = WORK / name
    save_file(out, str(path), metadata={"format": "pt"})
    print(f"saved {name}: {len(out)} tensors, {path.stat().st_size} bytes", flush=True)
    subprocess.run(["gh", "release", "upload", TAG, str(path), "--repo", REPO], check=True)
    print("uploaded", name, flush=True)

    for k in out:
        wmap[k] = name
    idx["weight_map"] = {k: wmap[k] for k in sorted(wmap)}
    (WORK / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2))
    subprocess.run(["gh", "release", "delete-asset", TAG, "model.safetensors.index.json", "--repo", REPO, "--yes"], check=True)
    subprocess.run(["gh", "release", "upload", TAG, str(WORK / "model.safetensors.index.json"), "--repo", REPO], check=True)
    print(f"DONE: {len(wmap)} tensors, {len(set(wmap.values()))} shards", flush=True)


if __name__ == "__main__":
    main()
