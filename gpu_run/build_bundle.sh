#!/bin/bash
# Build the ~5 GB upload bundle. Run on the LOCAL machine, once.
#
# Produces packed arrays under BOTH tokenisations, named as the driver expects:
#   packed/{split}/binance        source-edge tokens        -> A-in, A0 reference
#   packed/{split}/okx            source-edge tokens        -> A0
#   packed/{split}/okx_recal      target-recalibrated       -> A1..A4
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python

echo "[1/3] pack the recalibrated OKX stream"
$PY - <<'PYX'
import yaml, pathlib, shutil, sys
sys.path.insert(0,'.')
from src.data.common import load_config, REPO
from src.train.pack import pack_split
cfg_t = yaml.safe_load(open("configs/train_full.yaml"))
cfg_t["sequences_dir"] = "sequences_recal"          # <- the recalibrated stream
cfg_d = load_config(cfg_t["data_config"])
out = REPO/"data/processed_full/packed"
for split in ("train","val","test"):
    dst = out/split/"okx_recal"
    if (dst/"token.npy").exists():
        print(f"  {split}/okx_recal cached"); continue
    r = pack_split(cfg_d, cfg_t, split, "okx", out)      # writes {split}/okx
    shutil.move(str(out/split/"okx"), str(dst))          # ...then rename
    print(f"  {split}/okx_recal {r['events']:,} events")
PYX

echo "[2/3] re-pack the source-edge OKX stream (the rename above moved it)"
$PY -m src.train.pack --config configs/train_full.yaml

echo "[3/3] export bundle"
$PY -m src.data.export_gpu --config configs/train_full.yaml --out export/week5_bundle
cp -r gpu_run export/week5_bundle/ 2>/dev/null || true
cp -r tests   export/week5_bundle/ 2>/dev/null || true
echo
echo "Upload the produced export/week5_bundle.tar.*  as a Kaggle Dataset named 'orderflow-week5-data'."
