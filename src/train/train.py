"""Week-3 S->S training: the B-flat path (single softmax over 16,384, flat CE).

The model is scored on exactly the positions the controls are scored on — targets
at offset >= 2 from a sequence start, so a trigram has a full context there. Any
other choice would flatter one side of the gate.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from src.data.common import REPO
from src.model.transformer import ModelConfig, build_model
from src.train.pack import load_split

MIN_TARGET_OFFSET = 2      # must match src/eval/controls.valid_positions(..., order=2)


def run_dir_name(cfg: dict) -> str:
    """Single definition of a run's output directory, shared by train and eval."""
    return cfg.get("run_name") or f"A-in_{cfg['model_variant']}"


def seq_index(starts: np.ndarray) -> np.ndarray:
    """(start, length) for every packed sequence."""
    s = np.asarray(starts)
    return np.stack([s[:-1], np.diff(s)], axis=1)


class Batcher:
    def __init__(self, d, ctx, batch, seed=0, shuffle=True):
        self.d, self.ctx, self.batch, self.shuffle = d, ctx, batch, shuffle
        self.idx = seq_index(d["starts"])
        self.idx = self.idx[self.idx[:, 1] >= MIN_TARGET_OFFSET + 1]
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return math.ceil(len(self.idx) / self.batch)

    def epoch(self):
        order = (self.rng.permutation(len(self.idx)) if self.shuffle
                 else np.arange(len(self.idx)))
        for i in range(0, len(order), self.batch):
            yield self._make(order[i:i + self.batch])

    def _make(self, rows):
        sel = self.idx[rows]
        L = int(sel[:, 1].max())
        B = len(sel)
        tok = np.zeros((B, L), dtype=np.int64)
        liq = np.zeros((B, L), dtype=np.int64)
        ven = np.zeros((B, L), dtype=np.int64)
        lvl = np.zeros((B, L), dtype=np.int64)
        valid = np.zeros((B, L), dtype=bool)      # marks real (non-pad) positions
        for b, (s, n) in enumerate(sel):
            sl = slice(int(s), int(s) + int(n))
            tok[b, :n] = self.d["token"][sl]
            liq[b, :n] = self.d["liq"][sl]
            ven[b, :n] = self.d["venue"][sl]
            lvl[b, :n] = self.d["level"][sl]
            valid[b, :n] = True
        # inputs are positions 0..L-2, targets 1..L-1
        x = {k: torch.from_numpy(v[:, :-1]) for k, v in
             (("tok", tok), ("liq", liq), ("ven", ven), ("lvl", lvl))}
        y = torch.from_numpy(tok[:, 1:])
        # target at absolute offset j (=column index+1) is scored iff j >= 2
        m = valid[:, 1:].copy()
        m[:, :MIN_TARGET_OFFSET - 1] = False
        return x, y, torch.from_numpy(m)


def batch_nll(model, x, y, m, chunk_rows: int = 4096):
    """Summed NLL over masked targets, in nats.

    The vocab projection happens INSIDE the chunk loop: gathering the masked hidden
    states first (d_model wide) and projecting a chunk at a time keeps peak memory
    at chunk_rows x 16384 instead of B*T x 16384. At B=8, T=1023 that is the
    difference between ~0.13 GB and ~0.5 GB per copy — and on an 8 GB box the
    larger form spends most of its time in the allocator rather than in matmul.
    """
    h = model.forward_hidden(x["tok"], x["liq"], x["ven"], x["lvl"])
    d = h.shape[-1]
    idx = torch.nonzero(m.reshape(-1), as_tuple=True)[0]
    hs = h.view(-1, d).index_select(0, idx)          # (n_masked, d_model)
    ts = y.reshape(-1).index_select(0, idx)
    tot = h.new_zeros(())
    for i in range(0, len(idx), chunk_rows):
        sl = slice(i, i + chunk_rows)
        tot = tot + F.cross_entropy(model.head(hs[sl]), ts[sl], reduction="sum")
    return tot, int(len(idx))


@torch.no_grad()
def evaluate(model, batcher, max_batches=None):
    model.eval()
    tot, n = 0.0, 0
    for i, (x, y, m) in enumerate(batcher.epoch()):
        if max_batches and i >= max_batches:
            break
        if not m.any():
            continue
        s, c = batch_nll(model, x, y, m)
        tot += float(s)
        n += c
    model.train()
    return tot / max(n, 1), n


def _save_resume(run_dir, model, opt, step, best, mc, o):
    """Full training state, written atomically.

    Colab and Kaggle cap a session at 12 h and a single Week-5 seed exceeds that on
    anything below an A100, so a run MUST be able to continue in a new session.
    Weights alone are not enough: resuming without the optimiser moments restarts
    Adam's second-moment estimate from zero and produces a visible loss spike, and
    resuming without the RNG state changes the data order, so the run is no longer
    the one that was started. Both are saved.
    """
    tmp = run_dir / "resume.pt.tmp"
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                "step": step, "best": best, "cfg": mc, "optim": o,
                "torch_rng": torch.get_rng_state(),
                "numpy_rng": np.random.get_state()}, tmp)
    tmp.replace(run_dir / "resume.pt")


def _try_resume(run_dir, model, opt, mc):
    f = run_dir / "resume.pt"
    if not f.exists():
        return 0, float("inf")
    ck = torch.load(f, map_location="cpu")
    if ck.get("cfg") != mc:
        print(f"[train] resume.pt exists but its model config differs; ignoring it")
        return 0, float("inf")
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
    torch.set_rng_state(ck["torch_rng"]); np.random.set_state(ck["numpy_rng"])
    print(f"[train] RESUMED from step {ck['step']} (best val {ck['best']:.4f})")
    return int(ck["step"]), float(ck["best"])


def main(cfg_path="configs/train_dev.yaml", benchmark_only=False):
    cfg = yaml.safe_load(open(REPO / cfg_path))
    torch.manual_seed(cfg["optim"]["seed"])
    np.random.seed(cfg["optim"]["seed"])
    torch.set_num_threads(6)

    variant = cfg["model_variant"]
    mc = dict(cfg["models"][variant])
    mcfg = ModelConfig(**mc)
    model = build_model(mcfg)
    print(f"[train] variant={variant}")
    print(model.param_report())

    venue = cfg["train_venue"]
    tr = load_split(cfg, "train", venue, mmap=False)
    va = load_split(cfg, "val", venue, mmap=False)
    o = cfg["optim"]
    btr = Batcher(tr, mcfg.ctx, o["batch_sequences"], seed=o["seed"])
    bva = Batcher(va, mcfg.ctx, o["batch_sequences"], seed=0, shuffle=False)
    print(f"[train] train {len(tr['token']):,} events / {len(btr.idx):,} sequences; "
          f"val {len(va['token']):,} events")

    if benchmark_only:
        opt = torch.optim.AdamW(model.parameters(), lr=o["lr"])
        it = btr.epoch()
        for _ in range(2):
            x, y, m = next(it)
            s, c = batch_nll(model, x, y, m)
            (s / c).backward(); opt.step(); opt.zero_grad()
        t0, nev = time.time(), 0
        for _ in range(6):
            x, y, m = next(it)
            s, c = batch_nll(model, x, y, m)
            (s / c).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), o["grad_clip"])
            opt.step(); opt.zero_grad()
            nev += c
        dt = time.time() - t0
        eps = nev / dt
        n_par = model.n_params()
        print(f"\n[bench] {eps:,.0f} target-events/s  ({dt/6:.2f}s per step of "
              f"{o['batch_sequences']} sequences)")
        print(f"[bench] one pass over {len(tr['token']):,} train events would take "
              f"{len(tr['token'])/eps/3600:.1f} h")
        print(f"[bench] effective {6*n_par*eps/1e9:.1f} GFLOP/s "
              f"(6*N*tokens/s, N={n_par:,})")
        return

    steps_per_epoch = len(btr)
    max_steps = o["max_steps"] or steps_per_epoch
    opt = torch.optim.AdamW(model.parameters(), lr=o["lr"],
                            betas=tuple(o["betas"]), weight_decay=o["weight_decay"])
    warm = o["warmup_steps"]

    # Cosine with a CONSTANT-LR TAIL. Week 3's schedule annealed to exactly zero at
    # the final step, which mechanically flattens the loss curve at precisely the
    # point where the plateau-vs-descending reading is taken — the instrument was
    # blunted where it had to be sharpest. Here the cosine runs down to
    # `lr_floor_frac` x peak over the first (1 - tail_frac) of post-warmup steps and
    # then holds, so the terminal slope is measured with the learning rate still
    # material. Instrumentation, not tuning: peak lr, warmup rule, optimiser and
    # everything else are unchanged.
    tail_frac = float(o.get("const_lr_tail_frac", 0.0))
    floor_frac = float(o.get("lr_floor_frac", 0.0))
    tail_start = max_steps - int(round(tail_frac * max_steps))

    def lr_at(s):
        if s < warm:
            return o["lr"] * (s + 1) / warm
        if s >= tail_start:
            return o["lr"] * floor_frac
        span = max(1, tail_start - warm)
        p = min((s - warm) / span, 1.0)
        cos = 0.5 * (1 + math.cos(math.pi * p))
        return o["lr"] * (floor_frac + (1.0 - floor_frac) * cos)

    # Output directory keys on `run_name` when present, falling back to the model
    # variant. The fallback is what let the full-epoch debug run overwrite the
    # Week-3 checkpoint: two configs shared `model_variant: dev_small`, so they
    # resolved to the same directory and the second run's first eval clobbered the
    # first run's weights. Set `run_name` in any config that reuses a variant.
    run_dir = REPO / cfg["paths"]["runs"] / run_dir_name(cfg)
    run_dir.mkdir(parents=True, exist_ok=True)
    step, best = _try_resume(run_dir, model, opt, mc)
    hist, t0 = [], time.time()
    resumed_from = step
    budget = o["max_minutes"] * 60
    stop = False

    skip = step
    while not stop:
        for x, y, m in btr.epoch():
            if skip > 0:            # replay the sampler to the resumed position
                skip -= 1
                continue
            if not m.any():
                continue
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            s, c = batch_nll(model, x, y, m)
            loss = s / c
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), o["grad_clip"])
            opt.step(); opt.zero_grad(set_to_none=True)
            step += 1
            el = time.time() - t0

            if step % 25 == 0:
                print(f"  step {step:5d}/{max_steps}  train_nll {float(loss):.4f}  "
                      f"lr {lr_at(step):.2e}  gnorm {float(gn):.2f}  "
                      f"{el/60:.1f}m", flush=True)
            if step % int(o.get("ckpt_every", 250)) == 0:
                _save_resume(run_dir, model, opt, step, best, mc, o)
            if step % o["eval_every"] == 0 or step == max_steps:
                vnll, vn = evaluate(model, bva, o["eval_batches"])
                hist.append({"step": step, "train_nll": float(loss),
                             "val_nll": vnll, "elapsed_s": el})
                print(f"  * step {step:5d}  VAL nll {vnll:.4f} over {vn:,} targets",
                      flush=True)
                if vnll < best:
                    best = vnll
                    torch.save({"model": model.state_dict(), "cfg": mc,
                                "step": step, "val_nll": vnll}, run_dir / "best.pt")
            if step >= max_steps or el > budget:
                stop = True
                break
        if step >= max_steps:
            break

    el = time.time() - t0
    vnll, _ = evaluate(model, bva, o["eval_batches"])
    hist.append({"step": step, "train_nll": float(loss), "val_nll": vnll, "elapsed_s": el})
    if vnll < best:
        best = vnll
        torch.save({"model": model.state_dict(), "cfg": mc, "step": step,
                    "val_nll": vnll}, run_dir / "best.pt")
    (run_dir / "history.json").write_text(json.dumps({
        "variant": variant, "config": mc, "optim": o,
        "steps": step, "resumed_from": resumed_from,
        "epochs_equiv": step / steps_per_epoch,
        "elapsed_s": el, "best_val_nll": best,
        "params": model.n_params(), "history": hist}, indent=1))
    print(f"\n[train] done: {step} steps ({step/steps_per_epoch:.2f} epochs), "
          f"{el/60:.1f} min, best val nll {best:.4f}")
    print(f"[train] -> {run_dir.relative_to(REPO)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_dev.yaml")
    ap.add_argument("--benchmark", action="store_true")
    a = ap.parse_args()
    main(a.config, a.benchmark)
