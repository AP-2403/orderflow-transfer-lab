"""A-matrix pilot: A0-A4 + C1-C4 on 3 symbols x 2 seeds (PLAN.md Week 4).

PLUMBING SHAKEOUT, NOT A RESULT. The purpose is to prove the machinery runs end to
end and produces well-formed numbers before Week 5 commits 5 seeds across 60
symbols. Three symbols and two seeds cannot support an inference about H1, and
`rho_repr` is reported here only so the arithmetic path is exercised. It carries a
CI so its width speaks for itself, and it must not be read as an early signal.

Assembles packed arrays for the pilot symbols directly from the tokenised parquet,
under BOTH tokenisations:
    tokens/       source edges           -> A0
    tokens_recal/ target-recalibrated    -> A1..A4
Going through sequence.py + pack.py for the whole universe twice would cost hours
and produce 28 GB for a 3-symbol experiment.
"""
from __future__ import annotations

import argparse, json, math, time
import numpy as np, pandas as pd, torch, yaml

from src.data.common import REPO, load_config, path
from src.eval.controls import InterpolatedTrigram, Unigram, valid_positions
from src.eval.position import EDGES, controls_by_position, model_by_position
from src.model.transformer import ModelConfig, build_model
from src.train.adapt import build_for_condition, summarise, verify_freeze, tokenizer_for
from src.train.train import Batcher, batch_nll

CTX = 1024


def _dates(cfg_t, key):
    import datetime as dt
    a, b = [dt.date.fromisoformat(x) for x in cfg_t["split"][key]]
    return [(a + dt.timedelta(days=i)).isoformat() for i in range((b - a).days + 1)]


def assemble(cfg_d, cfg_t, split, venue, symbols, tok_dir):
    """Packed arrays for `symbols` from processed/<tok_dir>/, chunked into CTX."""
    keep = set(_dates(cfg_t, split))
    toks, liqs, vens, lvls, starts, n = [], [], [], [], [], 0
    for a in symbols:
        for d in sorted(keep):
            f = path(cfg_d, "processed", tok_dir, venue, a, f"{d}.parquet")
            if not f.exists():
                continue
            t = pd.read_parquet(f, columns=["token", "i_liq", "i_venue", "i_level"])
            k = len(t)
            if k < 2:
                continue
            tk = t["token"].to_numpy("int16"); lq = t["i_liq"].to_numpy("int8")
            vn = t["i_venue"].to_numpy("int8"); lv = t["i_level"].to_numpy("int8")
            for s0 in range(0, k, CTX):
                s1 = min(s0 + CTX, k)
                if s1 - s0 < 2:
                    continue
                starts.append(n); n += s1 - s0
                toks.append(tk[s0:s1]); liqs.append(lq[s0:s1])
                vens.append(vn[s0:s1]); lvls.append(lv[s0:s1])
    if not toks:
        raise RuntimeError(f"no data: {split}/{venue}/{tok_dir}")
    starts.append(n)
    return {"token": np.concatenate(toks), "liq": np.concatenate(liqs),
            "venue": np.concatenate(vens), "level": np.concatenate(lvls),
            "seq": np.zeros(n, dtype="int32"),
            "starts": np.asarray(starts, dtype="int64")}


@torch.no_grad()
def eval_nll(model, d, batch=16):
    model.eval()
    b = Batcher(d, CTX, batch, seed=0, shuffle=False)
    tot = nn = 0.0
    for x, y, m in b.epoch():
        if not m.any():
            continue
        s, c = batch_nll(model, x, y, m)
        tot += float(s); nn += c
    return tot / max(nn, 1), int(nn)


def train_some(model, trainable, d, steps, seed, lr=3e-4, batch=8, warm=None):
    """Short optimisation over the trainable set. Plumbing budget, not convergence."""
    ps = [p for n, p in model.named_parameters() if n in set(trainable)]
    if not ps:
        return 0
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(ps, lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    warm = warm if warm is not None else max(1, steps // 10)
    b = Batcher(d, CTX, batch, seed=seed)
    model.train(); i = 0
    while i < steps:
        for x, y, m in b.epoch():
            if i >= steps:
                break
            if not m.any():
                continue
            for g in opt.param_groups:
                g["lr"] = lr * ((i + 1) / warm if i < warm else
                                0.5 * (1 + math.cos(math.pi * (i - warm) / max(1, steps - warm))))
            s, c = batch_nll(model, x, y, m)
            (s / c).backward()
            torch.nn.utils.clip_grad_norm_(ps, 1.0)
            opt.step(); opt.zero_grad(set_to_none=True); i += 1
    return i


def main(cfg_path="configs/train_full.yaml", symbols=("SHIB", "SCR", "LSK"),
         seeds=(1337, 1338), src_steps=150, adapt_steps=80, variant="dev_small"):
    cfg_t = yaml.safe_load(open(REPO / cfg_path))
    cfg_d = load_config(cfg_t["data_config"])
    torch.set_num_threads(6)
    S, T = cfg_t["train_venue"], "okx"
    mc = dict(cfg_t["models"][variant]); mcfg = ModelConfig(**mc)
    add_k = float(cfg_t["controls"]["unigram_add_k"])
    symbols = list(symbols)

    print(f"[pilot] symbols={symbols} seeds={list(seeds)} variant={variant} "
          f"(PLUMBING ONLY)")
    print("[pilot] assembling packed arrays (both tokenisations)...")
    D = {}
    for split in ("train", "val", "test"):
        D[("S", split, "tok")] = assemble(cfg_d, cfg_t, split, S, symbols, "tokens")
        D[("T", split, "tok")] = assemble(cfg_d, cfg_t, split, T, symbols, "tokens")
        D[("T", split, "rec")] = assemble(cfg_d, cfg_t, split, T, symbols, "tokens_recal")
    for k, v in D.items():
        print(f"    {k}: {len(v['token']):>10,} events {len(v['starts'])-1:>7,} seqs")

    # ---- controls on the TARGET test split, under the recalibrated tokenizer ----
    trT, vaT, evT = D[("T","train","rec")], D[("T","val","rec")], D[("T","test","rec")]
    trS = D[("S","train","tok")]
    pos = valid_positions(evT["starts"], len(evT["token"]), 2)
    tgt = evT["token"][pos].astype(np.int64)
    C1 = Unigram(trS["token"], add_k).nll(tgt)               # unigram_S -> T
    C2 = Unigram(evT["token"][pos], add_k).nll(tgt)          # oracle marginals on T
    c4m = InterpolatedTrigram(trS["token"], trS["starts"], add_k)
    c4m.fit_lambdas(vaT["token"], vaT["starts"]); C4 = c4m.nll(evT["token"], evT["starts"])
    print(f"\n[pilot] controls on T=okx test: C1 {C1:.4f}  C2 {C2:.4f}  C4 {C4:.4f}")

    rows = []
    for seed in seeds:
        t0 = time.time()
        print(f"\n[pilot] === seed {seed} ===")
        # source model: train on S with the SOURCE tokenizer
        src_model = build_model(mcfg)
        train_some(src_model, [n for n, _ in src_model.named_parameters()],
                   D[("S","train","tok")], src_steps, seed)
        ck = {"model": src_model.state_dict(), "cfg": mc}
        a_in, _ = eval_nll(src_model, D[("S","test","tok")])
        print(f"  A-in (S->S, source tokenizer)  {a_in:.4f}")

        for cond in ("A0", "A1", "A2", "A3", "A4"):
            tokd = tokenizer_for(cond)                        # A0: tokens, else recal
            key = "tok" if tokd == "tokens" else "rec"
            model, trainable = build_for_condition(
                cond, None if cond == "A4" else ck, mcfg,
                a2_train_layernorm=bool(cfg_t.get("a2_train_layernorm", False)))
            verify_freeze(model, cond, trainable)
            s = summarise(model, trainable)
            steps = 0
            if cond in ("A2", "A3", "A4"):
                steps = train_some(model, trainable, D[("T","train",key)],
                                   adapt_steps, seed)
            nll, n = eval_nll(model, D[("T","test",key)])
            rows.append({"seed": seed, "cond": cond, "tokenizer": tokd,
                         "nll": nll, "entropy_norm": nll - C2, "scored": n,
                         "steps": steps, "trainable": s["params_trainable"]})
            print(f"  {cond}  {tokd:12} nll {nll:.4f}  entnorm {nll-C2:+.4f}  "
                  f"trainable {s['params_trainable']:>10,}  steps {steps}")
        print(f"  seed {seed} took {(time.time()-t0)/60:.1f} min")

    df = pd.DataFrame(rows)
    piv = df.pivot(index="seed", columns="cond", values="nll")
    rho = ((piv["A0"] - piv["A2"]) / (piv["A0"] - piv["A4"])).values
    out = {
        "PLUMBING_ONLY": True,
        "symbols": symbols, "seeds": list(seeds), "variant": variant,
        "src_steps": src_steps, "adapt_steps": adapt_steps,
        "controls_target_test": {"C1": C1, "C2": C2, "C4": C4},
        "rows": rows,
        "rho_repr_per_seed": [float(x) for x in rho],
        "rho_repr_mean": float(np.mean(rho)),
        "rho_repr_halfwidth_2seed": float(abs(rho[0] - rho[1]) / 2) if len(rho) > 1 else None,
    }
    d = REPO / cfg_t["paths"]["runs"]; d.mkdir(parents=True, exist_ok=True)
    (d / "pilot_A_matrix.json").write_text(json.dumps(out, indent=1))

    print("\n" + "=" * 72)
    print("A-MATRIX PILOT — PLUMBING SHAKEOUT (not a result)".center(72))
    print("=" * 72)
    print(df.groupby("cond")[["nll", "entropy_norm"]].mean().to_string())
    print(f"\n  rho_repr per seed: {[round(float(x),4) for x in rho]}")
    print(f"  mean {np.mean(rho):.4f}  half-range {abs(rho[0]-rho[1])/2:.4f}  (2 seeds)")
    print("  NOT an H1 signal: 3 symbols, 2 seeds, and a plumbing-scale optimisation")
    print(f"\n  -> {(d/'pilot_A_matrix.json').relative_to(REPO)}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_full.yaml")
    ap.add_argument("--symbols", default="SHIB,SCR,LSK")
    ap.add_argument("--seeds", default="1337,1338")
    ap.add_argument("--src-steps", type=int, default=150)
    ap.add_argument("--adapt-steps", type=int, default=80)
    a = ap.parse_args()
    main(a.config, tuple(a.symbols.split(",")),
         tuple(int(s) for s in a.seeds.split(",")), a.src_steps, a.adapt_steps)
