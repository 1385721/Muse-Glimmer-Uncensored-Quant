#!/usr/bin/env python3
"""Finalize v1-mlx4bit-uncensored-final in-place: drop vision from model-08, upload config/tokenizer/index."""
from __future__ import annotations
import json, os, ssl, struct, subprocess, sys, time, urllib.request
from pathlib import Path

REPO = os.environ.get("REPO", "1385721/Muse-Glimmer-Uncensored-Quant")
TAG = os.environ.get("TAG", "v1-mlx4bit-uncensored-final")
SRC_BASE = "https://hf-mirror.com/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/resolve/main"
REL_BASE = f"https://github.com/{REPO}/releases/download/{TAG}"
WORK = Path("/tmp/muse-finalize")
WORK.mkdir(parents=True, exist_ok=True)
CTX = ssl.create_default_context()
CTX.check_hostname = False


def fetch(url, timeout=180, retries=5):
    last = None
    for a in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
            with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
                return r.read()
        except Exception as e:
            last = e
            print(f"  fetch retry {a+1} [{url[:70]}]: {e}", flush=True)
            time.sleep(min(2 ** a, 15))
    raise last


def range_fetch(url, start, end, timeout=180, retries=6):
    last = None
    for a in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "curl/8"})
            with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
                data = r.read()
            if len(data) != end - start + 1:
                raise IOError(f"short read {len(data)} != {end - start + 1}")
            return data
        except Exception as e:
            last = e
            print(f"  range retry {a+1} [{start}-{end}]: {e}", flush=True)
            time.sleep(min(2 ** a, 15))
    raise last


def read_header(url):
    n = struct.unpack("<Q", range_fetch(url, 0, 7, timeout=60))[0]
    return json.loads(range_fetch(url, 8, 8 + n - 1, timeout=60))


def upload(path, name):
    # gh release upload --clobber silently creates '<name>.new' on some gh versions;
    # delete the existing asset explicitly before uploading.
    subprocess.run(["gh", "release", "delete-asset", TAG, name, "--repo", REPO, "--yes"],
                   capture_output=True, text=True)
    cmd = ["gh", "release", "upload", TAG, str(path), "--repo", REPO]
    for a in range(4):
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0:
            print(f"  uploaded {name} ({path.stat().st_size} bytes)", flush=True)
            return
        print(f"  upload retry {a+1} [{name}]: {r.stderr.strip()}", flush=True)
        time.sleep(min(2 ** a, 20))
    raise RuntimeError(f"upload failed: {name}: {r.stderr}")


def main():
    r = subprocess.run(["gh", "release", "view", TAG, "--repo", REPO,
                        "--json", "assets", "--jq", ".assets[].name"],
                       capture_output=True, text=True, check=True)
    assets = sorted(x.strip() for x in r.stdout.splitlines() if x.strip())
    shards = [a for a in assets if a.startswith("model-") and a.endswith(".safetensors")]
    print(f"release assets: {len(shards)} shards", flush=True)

    # 1. Read headers of all existing shards to build exact weight_map.
    wmap = {}
    for name in shards:
        h = read_header(f"{REL_BASE}/{name}")
        for k in h:
            if k != "__metadata__":
                if k in wmap:
                    raise RuntimeError(f"duplicate tensor {k} in {wmap[k]} and {name}")
                wmap[k] = name
        print(f"  header {name}: {len(h) - ('__metadata__' in h)} tensors", flush=True)

    # 2. Verify text completeness against source index (2D matrices are quantized 1->3).
    src = json.loads(fetch(f"{SRC_BASE}/model.safetensors.index.json", timeout=60))
    vis_src = {k for k in src["weight_map"] if ".visual." in k or "vision" in k.lower()}
    text_src = set(src["weight_map"]) - vis_src
    vis_rel = {k for k in wmap if ".visual." in k or "vision" in k.lower()}
    text_rel = set(wmap) - vis_rel
    # Every source text tensor must be present either verbatim or as .weight/.scales/.biases.
    remapped = set()
    for k in text_src:
        if k in text_rel:
            remapped.add(k)
        elif all(k + s in text_rel for s in (".weight", ".scales", ".biases")):
            remapped.add(k)
    missing = text_src - remapped
    if missing:
        raise RuntimeError(f"missing text tensors: {sorted(missing)[:10]}")
    print(f"text tensors: {len(text_rel)} (source {len(text_src)}), vision to strip: {len(vis_rel)}", flush=True)

    # 3. Rewrite any shard containing vision tensors by copying only text tensor byte ranges.
    dirty = sorted({wmap[k] for k in vis_rel})
    print(f"shards to rewrite: {dirty}", flush=True)
    for name in dirty:
        url = f"{REL_BASE}/{name}"
        h = read_header(url)
        data_offset = 8 + struct.unpack("<Q", range_fetch(url, 0, 7, timeout=60))[0]
        keep = {k: v for k, v in h.items() if k != "__metadata__" and k not in vis_rel}
        spans = sorted((v["data_offsets"][0], v["data_offsets"][1]) for v in keep.values())
        # Coalesce contiguous byte ranges into as few Range requests as possible.
        groups = []
        for s, e in spans:
            if groups and s == groups[-1][1]:
                groups[-1] = (groups[-1][0], e)
            else:
                groups.append((s, e))
        out = WORK / name
        new_off = 0
        new_hdr = {}
        with open(out, "wb") as f:
            for s, e in groups:
                blob = range_fetch(url, data_offset + s, data_offset + e - 1)
                f.write(blob)
            for k, v in sorted(keep.items()):
                s, e = v["data_offsets"]
                new_hdr[k] = dict(v, data_offsets=[new_off, new_off + (e - s)])
                new_off += e - s
        new_hdr["__metadata__"] = {"format": "pt"}
        hdr_bytes = json.dumps(new_hdr, separators=(",", ":")).encode("utf-8")
        if len(hdr_bytes) % 8:
            hdr_bytes += b" " * (8 - len(hdr_bytes) % 8)
        final = WORK / (name + ".new")
        with open(final, "wb") as f:
            f.write(struct.pack("<Q", len(hdr_bytes)))
            f.write(hdr_bytes)
            f.write(out.read_bytes())
        out.unlink()
        print(f"  rewrote {name}: {len(keep)} tensors, {final.stat().st_size} bytes", flush=True)
        upload(final, name)
        final.unlink()
        for k in keep:
            wmap[k] = name
    # Remove vision keys from wmap
    wmap = {k: v for k, v in wmap.items() if k not in vis_rel}

    # 4. config.json: preserve source arch, add mlx_affine block, strip vision config.
    cfg = json.loads(fetch(f"{SRC_BASE}/config.json", timeout=60))
    cfg.pop("vision_config", None)
    cfg["quantization_config"] = {
        "quant_method": "mlx_affine", "mode": "affine", "bits": 4, "group_size": 64
    }
    (WORK / "config.json").write_text(json.dumps(cfg, indent=2))
    upload(WORK / "config.json", "config.json")

    # 5. tokenizer files
    for fname in ["tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja"]:
        (WORK / fname).write_bytes(fetch(f"{SRC_BASE}/{fname}", timeout=180))
        upload(WORK / fname, fname)

    # 6. index
    idx = {"metadata": {}, "weight_map": {k: wmap[k] for k in sorted(wmap)}}
    (WORK / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2))
    upload(WORK / "model.safetensors.index.json", "model.safetensors.index.json")
    print(f"DONE: {len(wmap)} tensors across {len(set(wmap.values()))} shards", flush=True)


if __name__ == "__main__":
    main()
