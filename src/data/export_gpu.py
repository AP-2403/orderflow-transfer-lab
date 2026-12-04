"""Bundle the minimum a GPU run needs, with a manifest that pins the data version.

Training reads only token / liq / venue / level / starts. The 134 GB of intermediate
parquet stays local; the bundle is ~5 GB compressed, which fits a Kaggle dataset or
a Drive mount comfortably.

The manifest is the point. A result computed on Colab is only usable if it can be
tied back to the exact tokenizer edges, universe and config that produced its inputs
— otherwise a rerun months later silently compares against different bins. Every
file is SHA-256'd and the tokenizer edges are embedded verbatim, so the notebook can
assert it received what it expects before spending GPU time.
"""
from __future__ import annotations

import argparse, hashlib, json, pathlib, shutil, tarfile
import numpy as np, yaml
from src.data.common import REPO


def _sha(p, buf=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(buf), b""):
            h.update(b)
    return h.hexdigest()


def main(train_cfg="configs/train_full.yaml", out="export/gpu_bundle",
         splits=("train", "val", "test"), compress=True):
    cfg = yaml.safe_load(open(REPO / train_cfg))
    packed = REPO / cfg["paths"]["packed"]
    od = REPO / out
    if od.exists():
        shutil.rmtree(od)
    (od / "packed").mkdir(parents=True)

    files, tot = [], 0
    for split in splits:
        # Enumerate what is ON DISK, not what the config lists. The recalibrated
        # stream is packed as a pseudo-venue `okx_recal`, which appears in no config
        # venue list -- driving this loop from `eval_venues` silently shipped a bundle
        # without it, and A1..A4 would have failed on the GPU with the data missing.
        sdir = packed / split
        if not sdir.exists():
            continue
        for venue in sorted(d.name for d in sdir.iterdir() if d.is_dir()):
            src = sdir / venue
            dst = od / "packed" / split / venue
            dst.mkdir(parents=True)
            for k in ("token", "liq", "venue", "level", "starts"):   # seq not needed
                f = src / f"{k}.npy"
                if not f.exists():
                    continue
                a = np.load(f, mmap_mode="r")
                np.save(dst / f"{k}.npy", np.ascontiguousarray(a))
                sz = (dst / f"{k}.npy").stat().st_size
                tot += sz
                files.append({"path": f"packed/{split}/{venue}/{k}.npy",
                              "bytes": sz, "sha256": _sha(dst / f"{k}.npy"),
                              "dtype": str(a.dtype), "shape": list(a.shape)})
            print(f"  {split:5}/{venue:8} exported")

    # everything needed to prove the inputs are the ones we think they are
    dcfg = yaml.safe_load(open(REPO / cfg["data_config"]))
    edges = {}
    tokdir = REPO / dcfg["paths"]["processed"] / "tokenizer"
    for f in tokdir.glob("edges_*.json"):
        edges[f.stem] = json.loads(f.read_text())
    man = {
        "train_config": cfg, "data_config": dcfg,
        "universe": yaml.safe_load(open(REPO / "configs/universe.yaml")),
        "tokenizer_edges": edges,
        "files": files,
        "total_bytes": tot,
        "note": "Training reads token/liq/venue/level/starts only. `seq` is derivable "
                "from `starts` and is omitted. Verify sha256 before use.",
    }
    (od / "MANIFEST.json").write_text(json.dumps(man, indent=1))
    for f in ("src", "configs"):
        shutil.copytree(REPO / f, od / f, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__"))
    print(f"\n  bundle {tot/1e9:.2f} GB uncompressed, {len(files)} arrays")

    if compress:
        tarp = REPO / f"{out}.tar.zst"
        try:
            import subprocess
            subprocess.run(["tar", "--zstd", "-cf", str(tarp), "-C", str(od.parent),
                            od.name], check=True)
            print(f"  compressed -> {tarp.relative_to(REPO)} "
                  f"({tarp.stat().st_size/1e9:.2f} GB)")
        except Exception as e:
            tarp = REPO / f"{out}.tar.gz"
            with tarfile.open(tarp, "w:gz") as t:
                t.add(od, arcname=od.name)
            print(f"  zstd unavailable ({e}); gzip -> {tarp.relative_to(REPO)} "
                  f"({tarp.stat().st_size/1e9:.2f} GB)")
    return man


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_full.yaml")
    ap.add_argument("--out", default="export/gpu_bundle")
    ap.add_argument("--no-compress", action="store_true")
    a = ap.parse_args()
    main(a.config, a.out, compress=not a.no_compress)
