#!/bin/bash
# Week-4 full-universe processing chain. Unattended; each stage is idempotent
# (skips outputs that already exist), so re-running after an interruption resumes.
set -u
cd "$(dirname "$0")"
PY=.venv/bin/python
C=configs/data_full.yaml
log(){ echo "[$(date -u +%H:%M:%S)] $*"; }

log "STAGE 1/6 normalize"
$PY -m src.data.normalize --config $C || { log "normalize FAILED"; exit 1; }
log "STAGE 2/6 halflife calibration (rule fixed; measurement over 60 symbols)"
$PY -m src.data.midprice --config $C --calibrate || { log "calibrate FAILED"; exit 1; }
log "STAGE 3/6 midprice"
$PY -m src.data.midprice --config $C || { log "midprice FAILED"; exit 1; }
log "STAGE 4/6 features"
$PY -m src.data.features --config $C || { log "features FAILED"; exit 1; }
log "STAGE 5/6 tokenize (refit edges: source venue, 30-day window, 60 symbols)"
$PY -m src.data.tokenize --config $C --refit || { log "tokenize FAILED"; exit 1; }
log "STAGE 6/6 sequence"
$PY -m src.data.sequence --config $C || { log "sequence FAILED"; exit 1; }
log "PIPELINE COMPLETE"
