"""Week-5 driver. The notebook calls into this; all logic lives here.

ONE-SHOT DESIGN. There is no second attempt, so the ordering is: prove everything
cheap before spending anything expensive, checkpoint after every unit, and write
results incrementally so a disconnect costs one unit rather than the run.

Stage order and why:
  0 environment   — wrong torch/GPU is a 10-second failure, not an hour-long one
  1 data          — SHA-256 the bundle; a silent data mismatch is unrecoverable later
  2 correctness   — the 30 CPU tests (causality, freeze, control normalisation).
                    A wiring bug found here costs seconds; found after training it
                    costs the whole run.
  3 calibrate     — measure real throughput, then PLAN what fits the time budget.
                    All prior estimates were CPU-extrapolated and carry +-50%.
  4 controls      — C1..C4, cheap, and they define the bar everything is read against
  5 A-in          — source model; every adaptation condition depends on it
  6 A0..A4        — per seed, checkpointed, results appended after each
  7 report        — statistics, figures, manifest

Every stage is idempotent: re-running skips work whose output already exists.
"""
from __future__ import annotations

import hashlib, json, os, pathlib, platform, subprocess, sys, time
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
REPO = ROOT.parent if (ROOT.parent / "src").exists() else ROOT
sys.path.insert(0, str(REPO))

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
STATE = OUT / "state.json"


# ----------------------------------------------------------------- state
def _state():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def mark(stage, payload=None):
    s = _state(); s[stage] = {"done": True, "at": time.strftime("%F %T"), **(payload or {})}
    STATE.write_text(json.dumps(s, indent=1)); return s


def done(stage):
    return _state().get(stage, {}).get("done", False)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------- 0 environment
def stage_env():
    import torch
    info = {"python": platform.python_version(), "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info |= {"gpu": p.name, "vram_gb": round(p.total_memory / 1e9, 1),
                 "capability": f"{p.major}.{p.minor}",
                 "bf16": torch.cuda.is_bf16_supported()}
    for k, v in info.items():
        log(f"  {k}: {v}")
    assert info["cuda_available"], "NO GPU VISIBLE — stop, this run needs one"
    if not info.get("bf16"):
        log("  ! bf16 unsupported; will use fp16 with a grad scaler")
    mark("env", info)
    return info


# ----------------------------------------------------------------- 1 data
def stage_data(bundle: pathlib.Path, quick=True):
    man = json.loads((bundle / "MANIFEST.json").read_text())
    files = man["files"]
    check = files if not quick else files[:8]
    bad = []
    for f in check:
        p = bundle / f["path"]
        if not p.exists():
            bad.append(f"MISSING {f['path']}"); continue
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 22), b""):
                h.update(b)
        if h.hexdigest() != f["sha256"]:
            bad.append(f"CHECKSUM {f['path']}")
    assert not bad, f"BUNDLE CORRUPT: {bad[:5]}"
    missing = [f["path"] for f in files if not (bundle / f["path"]).exists()]
    assert not missing, f"BUNDLE INCOMPLETE, {len(missing)} arrays missing: {missing[:5]}"
    log(f"  {len(files)} arrays present, {len(check)} checksummed, "
        f"{man['total_bytes']/1e9:.2f} GB")
    log(f"  universe {len(man['universe']['symbols'])} symbols, "
        f"tokenizers: {list(man['tokenizer_edges'])}")
    mark("data", {"arrays": len(files), "gb": man["total_bytes"] / 1e9})
    return man


# ----------------------------------------------------------------- 2 correctness
def stage_tests():
    r = subprocess.run([sys.executable, "-m", "tests.test_model"],
                       cwd=REPO, capture_output=True, text=True)
    tail = r.stdout.strip().splitlines()[-3:]
    for t in tail:
        log("  " + t)
    assert r.returncode == 0, "CORRECTNESS TESTS FAILED — do not spend GPU time\n" + r.stdout[-2000:]
    mark("tests", {"returncode": 0})


# ----------------------------------------------------------------- 3 calibrate
def stage_calibrate(cfg, batch=32):
    """Measure real tokens/s, then say what actually fits the time budget."""
    import torch, copy
    from src.model.transformer import ModelConfig, build_model
    from src.train.train import Batcher, batch_nll
    from src.train.pack import load_split
    dev = "cuda"
    mc = dict(cfg["models"][cfg["model_variant"]])
    m = build_model(ModelConfig(**mc)).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    tr = load_split(cfg, "train", cfg["train_venue"])
    b = Batcher(tr, mc["ctx"], batch, seed=0)
    it = b.epoch()
    amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    n_ev = 0
    for i, (x, y, mk) in enumerate(it):
        if i >= 8:
            break
        x = {k: v.to(dev) for k, v in x.items()}; y = y.to(dev); mk = mk.to(dev)
        with torch.autocast("cuda", dtype=amp):
            s, c = batch_nll(m, x, y, mk)
        (s / c).backward(); opt.step(); opt.zero_grad(set_to_none=True)
        if i == 2:                      # discard warmup
            torch.cuda.synchronize(); t0 = time.time(); n_ev = 0
        if i > 2:
            n_ev += c
    torch.cuda.synchronize()
    eps = n_ev / (time.time() - t0)
    del m, opt; torch.cuda.empty_cache()
    log(f"  {eps:,.0f} target-events/s at batch {batch} ({amp})")
    mark("calibrate", {"events_per_s": eps, "batch": batch, "amp": str(amp)})
    return eps


def plan(eps, cfg, budget_h, seeds_wanted=5):
    """What fits. Reports honestly rather than silently truncating."""
    from src.train.pack import load_split
    n_src = len(load_split(cfg, "train", cfg["train_venue"])["token"])
    n_tgt = len(load_split(cfg, "train", "okx")["token"])
    h = lambda n: n / eps / 3600
    per_seed = h(n_src) + 0.6 * h(n_tgt) + h(n_tgt) + h(n_tgt)   # A-in + A2 + A3 + A4
    fits = int(budget_h // per_seed) if per_seed > 0 else 0
    log(f"  one epoch: A-in {h(n_src):.2f} h | A2 {0.6*h(n_tgt):.2f} | "
        f"A3 {h(n_tgt):.2f} | A4 {h(n_tgt):.2f}")
    log(f"  per seed {per_seed:.2f} h -> {seeds_wanted} seeds = {seeds_wanted*per_seed:.2f} h")
    log(f"  budget {budget_h} h fits {fits} seed(s)")
    if fits < seeds_wanted:
        log(f"  ! BUDGET SHORT. PRE-REGISTRATION: seeds are non-negotiable; PLAN.md says")
        log(f"    cut the UNIVERSE before cutting seeds. Options, in the plan's order:")
        log(f"      a) subsample symbols to ~{max(10, int(60*fits/seeds_wanted))} "
            f"(keeps {seeds_wanted} seeds)")
        log(f"      b) fewer training tokens per condition (state it as a deviation)")
        log(f"      c) accept {fits} seed(s) and report CIs as unavailable")
    return {"per_seed_h": per_seed, "seeds_that_fit": fits,
            "src_events": n_src, "tgt_events": n_tgt}


# ----------------------------------------------------------------- 4 controls
def stage_controls(cfg, target="okx"):
    """C1..C4 on the target test split. Cheap, CPU-side, and they define the bar."""
    import json as _j
    from src.eval.controls import InterpolatedTrigram, Unigram, valid_positions
    from src.train.pack import load_split
    f = OUT / f"controls_{target}.json"
    if f.exists():
        log("  cached"); return _j.loads(f.read_text())
    add_k = float(cfg["controls"]["unigram_add_k"])
    S = cfg["train_venue"]
    trS = load_split(cfg, "train", S, mmap=False)
    trT = load_split(cfg, "train", target, mmap=False)
    vaT = load_split(cfg, "val", target, mmap=False)
    evT = load_split(cfg, "test", target, mmap=False)
    pos = valid_positions(evT["starts"], len(evT["token"]), 2)
    tgt = evT["token"][pos].astype(np.int64)
    out = {"C1_unigram_S": Unigram(trS["token"], add_k).nll(tgt),
           "C2_unigram_T_oracle": Unigram(evT["token"][pos], add_k).nll(tgt),
           "uniform": float(np.log(16384)), "scored": int(len(pos))}
    t = InterpolatedTrigram(trS["token"], trS["starts"], add_k)
    t.fit_lambdas(vaT["token"], vaT["starts"])
    out["C4_trigram_S"] = t.nll(evT["token"], evT["starts"])
    out["trigram_lambdas"] = [float(x) for x in t.lam]
    for k, v in out.items():
        if isinstance(v, float):
            log(f"  {k}: {v:.4f}")
    f.write_text(_j.dumps(out, indent=1)); mark(f"controls_{target}")
    return out


# ----------------------------------------------------------------- train core
def _amp():
    import torch
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def train_gpu(model, trainable, data, steps, seed, lr, batch, ckpt_path,
              warm_frac=0.1, log_every=200, val=None, eval_every=1000):
    """Train on GPU with resume. `ckpt_path` is written every `log_every*5` steps."""
    import torch, math
    from src.train.train import Batcher, batch_nll
    dev = "cuda"; amp = _amp()
    model = model.to(dev)
    ps = [p for n, p in model.named_parameters() if n in set(trainable)]
    if not ps:
        return model, 0, []
    opt = torch.optim.AdamW(ps, lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.cuda.amp.GradScaler(enabled=(amp == torch.float16))
    step, hist = 0, []
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        step = ck["step"]; hist = ck.get("hist", [])
        torch.set_rng_state(ck["torch_rng"].cpu()); np.random.set_state(ck["np_rng"])
        log(f"    resumed at step {step}")
    warm = max(1, int(warm_frac * steps))
    b = Batcher(data, 1024, batch, seed=seed)
    skip = step; model.train(); t0 = time.time()
    while step < steps:
        for x, y, mk in b.epoch():
            if skip > 0:
                skip -= 1; continue
            if step >= steps:
                break
            lr_t = lr * ((step + 1) / warm if step < warm else
                         0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(
                             (step - warm) / max(1, steps - warm), 1.0))))
            for g in opt.param_groups:
                g["lr"] = lr_t
            x = {k: v.to(dev, non_blocking=True) for k, v in x.items()}
            y = y.to(dev, non_blocking=True); mk = mk.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=amp):
                s, c = batch_nll(model, x, y, mk)
            loss = s / c
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(ps, 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % log_every == 0:
                log(f"    step {step}/{steps} loss {float(loss):.4f} lr {lr_t:.2e} "
                    f"{(time.time()-t0)/60:.1f}m")
            if step % (log_every * 5) == 0:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                            "step": step, "hist": hist,
                            "torch_rng": torch.get_rng_state(),
                            "np_rng": np.random.get_state()}, ckpt_path)
            if val is not None and step % eval_every == 0:
                v, _ = eval_gpu(model, val, batch)
                hist.append({"step": step, "val": v}); log(f"    * val {v:.4f}")
                model.train()
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                "hist": hist, "torch_rng": torch.get_rng_state(),
                "np_rng": np.random.get_state()}, ckpt_path)
    return model, step, hist


def eval_gpu(model, data, batch=32):
    import torch
    from src.train.train import Batcher, batch_nll
    dev = "cuda"; amp = _amp()
    model.eval()
    b = Batcher(data, 1024, batch, seed=0, shuffle=False)
    tot = n = 0
    with torch.no_grad():
        for x, y, mk in b.epoch():
            if not mk.any():
                continue
            x = {k: v.to(dev, non_blocking=True) for k, v in x.items()}
            y = y.to(dev, non_blocking=True); mk = mk.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=amp):
                s, c = batch_nll(model, x, y, mk)
            tot += float(s); n += c
    return tot / max(n, 1), n


# ----------------------------------------------------------------- work queue
def work_units(seeds):
    """The run decomposed into independently-resumable units.

    Segmentation is the point. Kaggle caps a session at ~12 h and a free account at
    30 GPU-h/week, so the run has to survive being stopped and picked up later —
    possibly on a DIFFERENT ACCOUNT, which means state must travel as a dataset
    rather than living in /kaggle/working.

    A-in is per seed and every adaptation condition for that seed depends on it, so
    it is queued first. A0/A1 are eval-only and cost minutes.
    """
    q = []
    for s in seeds:
        q.append({"id": f"Ain_s{s}", "kind": "train_src", "seed": s})
        for c in ("A0", "A1"):
            q.append({"id": f"{c}_s{s}", "kind": "eval_only", "cond": c, "seed": s})
        for c in ("A2", "A3", "A4"):
            q.append({"id": f"{c}_s{s}", "kind": "train_adapt", "cond": c, "seed": s})
    return q


def run_queue(cfg, seeds, session_budget_h, steps_src, steps_adapt, batch,
              target="okx", reserve_min=25):
    """Execute units until the session budget is nearly spent, then stop cleanly.

    `reserve_min` is held back so the final checkpoint + state write always complete.
    Kaggle kills the VM at the cap with no grace period; a run that uses every last
    minute loses the checkpoint it was about to write.
    """
    import torch
    from src.model.transformer import ModelConfig, build_model
    from src.train.adapt import build_for_condition, tokenizer_for, verify_freeze, summarise
    from src.train.pack import load_split

    ck_dir = OUT / "ckpt"; ck_dir.mkdir(exist_ok=True)
    res_f = OUT / "units.json"
    results = json.loads(res_f.read_text()) if res_f.exists() else {}
    mc = dict(cfg["models"][cfg["model_variant"]])
    S = cfg["train_venue"]
    lr = float(cfg["optim"]["lr"])
    t_start = time.time()
    budget_s = session_budget_h * 3600 - reserve_min * 60

    data = {}
    def D(split, venue):
        if (split, venue) not in data:
            data[(split, venue)] = load_split(cfg, split, venue, mmap=True)
        return data[(split, venue)]

    q = work_units(seeds)
    todo = [u for u in q if u["id"] not in results]
    log(f"  {len(results)}/{len(q)} units already complete; {len(todo)} remaining")

    for u in todo:
        left = budget_s - (time.time() - t_start)
        if left < 600:
            log(f"  SESSION BUDGET REACHED — stopping cleanly before '{u['id']}'")
            break
        log(f"  --- unit {u['id']} ({left/3600:.2f} h left in session) ---")
        seed = u["seed"]
        torch.manual_seed(seed); np.random.seed(seed)

        if u["kind"] == "train_src":
            m = build_model(ModelConfig(**mc))
            m, st, hist = train_gpu(m, [n for n, _ in m.named_parameters()],
                                    D("train", S), steps_src, seed, lr, batch,
                                    ck_dir / f"{u['id']}.pt", val=D("val", S))
            nll, n = eval_gpu(m, D("test", S), batch)
            results[u["id"]] = {"kind": "A-in", "seed": seed, "nll_S_test": nll,
                                "steps": st, "history": hist}
            del m; torch.cuda.empty_cache()

        elif u["kind"] == "eval_only":
            src_ck = ck_dir / f"Ain_s{seed}.pt"
            if not src_ck.exists():
                log(f"    skip: A-in for seed {seed} not trained yet"); continue
            ck = {"model": torch.load(src_ck, map_location="cpu")["model"]}
            m, tr = build_for_condition(u["cond"], ck, ModelConfig(**mc),
                                        bool(cfg.get("a2_train_layernorm", False)))
            verify_freeze(m, u["cond"], tr)
            ev = D("test", target) if u["cond"] == "A0" else D("test", target + "_recal")
            nll, n = eval_gpu(m.to("cuda"), ev, batch)
            results[u["id"]] = {"kind": u["cond"], "seed": seed, "nll": nll,
                                "trainable": summarise(m, tr)["params_trainable"],
                                "tokenizer": tokenizer_for(u["cond"]), "scored": n}
            del m; torch.cuda.empty_cache()

        else:                                   # train_adapt: A2 / A3 / A4
            src_ck = ck_dir / f"Ain_s{seed}.pt"
            if u["cond"] != "A4" and not src_ck.exists():
                log(f"    skip: A-in for seed {seed} not trained yet"); continue
            ck = None if u["cond"] == "A4" else {
                "model": torch.load(src_ck, map_location="cpu")["model"]}
            m, tr = build_for_condition(u["cond"], ck, ModelConfig(**mc),
                                        bool(cfg.get("a2_train_layernorm", False)))
            verify_freeze(m, u["cond"], tr)
            m, st, hist = train_gpu(m, tr, D("train", target + "_recal"),
                                    steps_adapt, seed, lr, batch,
                                    ck_dir / f"{u['id']}.pt",
                                    val=D("val", target + "_recal"))
            nll, n = eval_gpu(m, D("test", target + "_recal"), batch)
            results[u["id"]] = {"kind": u["cond"], "seed": seed, "nll": nll,
                                "trainable": summarise(m, tr)["params_trainable"],
                                "tokenizer": tokenizer_for(u["cond"]),
                                "steps": st, "history": hist, "scored": n}
            del m; torch.cuda.empty_cache()

        # A completed A2/A3/A4 checkpoint is dead weight: its NLL is recorded and
        # nothing loads it again. A-in checkpoints MUST survive — every adaptation
        # condition for that seed initialises from them. Kaggle caps /kaggle/working
        # at 20 GB and the whole state is re-uploaded at every handoff, so keeping
        # all 30 (~12.7 GB at 60.55M params) would make each handoff slow and put the
        # run near the cap for no benefit.
        if u["kind"] == "train_adapt":
            cp = ck_dir / f"{u['id']}.pt"
            if cp.exists():
                cp.unlink()
        res_f.write_text(json.dumps(results, indent=1))   # after EVERY unit
        log(f"    done -> {results[u['id']].get('nll', results[u['id']].get('nll_S_test')):.4f}")

    remaining = [u["id"] for u in q if u["id"] not in results]
    log(f"\n  session end: {len(results)}/{len(q)} units complete")
    if remaining:
        log(f"  REMAINING ({len(remaining)}): {', '.join(remaining[:8])}"
            + (" ..." if len(remaining) > 8 else ""))
        log("  -> save /kaggle/working as a new dataset version and continue in the")
        log("     next session (any account) with that dataset mounted as input.")
    else:
        log("  ALL UNITS COMPLETE — run stage_report()")
    return results, remaining


# ----------------------------------------------------------------- 7 report
def stage_report(cfg, controls, target="okx"):
    """Headline table, rho_repr with its components, and the statistics."""
    import pandas as pd
    res = json.loads((OUT / "units.json").read_text())
    rows = [{"seed": v["seed"], "cond": v["kind"], "nll": v.get("nll", v.get("nll_S_test")),
             "entropy_norm": v.get("nll", v.get("nll_S_test")) - controls["C2_unigram_T_oracle"]}
            for v in res.values()]
    df = pd.DataFrame(rows)
    piv = df[df.cond.isin(["A0", "A2", "A4"])].pivot(index="seed", columns="cond", values="nll")

    out = {"per_condition": df.groupby("cond")[["nll", "entropy_norm"]].mean().to_dict(),
           "controls": controls}
    if {"A0", "A2", "A4"} <= set(piv.columns):
        d_repr = piv["A0"] - piv["A2"]
        d_tot = piv["A0"] - piv["A4"]
        rho = d_repr / d_tot
        # RAW COMPONENTS beside the ratio: the pilot showed rho is an UNBOUNDED ratio
        # whose denominator can be small, zero or negative. H1's "rho > 0.5" assumes
        # 0<=rho<=1, which only holds when A4 is genuinely well-trained and worse than
        # A0. Reporting the components makes a degenerate denominator visible.
        boot = [np.mean(np.random.default_rng(i).choice(rho.values, len(rho)))
                for i in range(2000)]
        out["H1"] = {"delta_repr_per_seed": d_repr.tolist(),
                     "delta_total_per_seed": d_tot.tolist(),
                     "rho_repr_per_seed": rho.tolist(),
                     "rho_repr_mean": float(rho.mean()),
                     "rho_repr_ci95": [float(np.percentile(boot, 2.5)),
                                       float(np.percentile(boot, 97.5))],
                     "denominator_degenerate": bool((d_tot <= 0).any()),
                     "WARNING": ("Delta_total <= 0 for at least one seed: rho is not a "
                                 "fraction and must not be read as one"
                                 if (d_tot <= 0).any() else "")}
    (OUT / "week5_report.json").write_text(json.dumps(out, indent=1))
    print(df.groupby("cond")[["nll", "entropy_norm"]].mean().to_string())
    if "H1" in out:
        h = out["H1"]
        print(f"\n  Delta_repr  {[round(x,4) for x in h['delta_repr_per_seed']]}")
        print(f"  Delta_total {[round(x,4) for x in h['delta_total_per_seed']]}")
        print(f"  rho_repr    {h['rho_repr_mean']:.4f}  CI95 "
              f"[{h['rho_repr_ci95'][0]:.4f}, {h['rho_repr_ci95'][1]:.4f}]")
        if h["WARNING"]:
            print(f"  !! {h['WARNING']}")
    return out
