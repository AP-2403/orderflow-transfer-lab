"""Chart palette + a Python port of the data-viz ordinal palette validator.

The reference validator ships as JS (`scripts/validate_palette.js`) and there is no
JS runtime in this environment, so the checks are reimplemented here rather than
skipped. Thresholds, the Machado-Oliveira-Fernandes (2009) CVD matrices and the
OKLab conversion are transcribed from that script so the two agree.

Liquidity tier is an ORDERED variable (low < medium < high), so it takes a one-hue
sequential ramp, not categorical hues — categorical checks would fail a correct
ramp by design. Venue is unordered and takes categorical slots 1-2.
"""
from __future__ import annotations

import math

# --- reference palette (blue ramp), see references/palette.md -------------------
BLUE = {100: "#cde2fb", 150: "#b7d3f6", 200: "#9ec5f4", 250: "#86b6ef", 300: "#6da7ec",
        350: "#5598e7", 400: "#3987e5", 450: "#2a78d6", 500: "#256abf", 550: "#1c5cab",
        600: "#184f95", 650: "#104281", 700: "#0d366b"}

# Ordinal ramp for the three liquidity tiers. On a light surface the lightest step
# must be no lighter than step 250 (the documented 2:1 floor), hence 250/450/650.
TIER_RAMP = {"low": BLUE[250], "medium": BLUE[450], "high": BLUE[650]}
TIER_ORDER = ["low", "medium", "high"]

# Venue is unordered -> categorical slots 1 and 2 (blue, orange).
VENUE_COLORS = {"binance": "#2a78d6", "okx": "#eb6834"}

SURFACE_LIGHT = "#ffffff"          # paper/PDF surface
INK = {"primary": "#0b0b0b", "secondary": "#52514e", "muted": "#8a8985",
       "grid": "#e4e3df"}

ORDINAL_MIN_DL = 0.06
ORDINAL_LIGHT_FLOOR = 2.0
CHROMA_FLOOR = 0.10
BAND = {"light": (0.43, 0.77), "dark": (0.48, 0.67)}
CVD_TARGET, CVD_FLOOR, NORMAL_FLOOR, CONTRAST_MIN = 8.0, 6.0, 15.0, 3.0

MACHADO = {
    "protan": [[0.152286, 1.052583, -0.204868],
               [0.114503, 0.786281, 0.099216],
               [-0.003882, -0.048116, 1.051998]],
    "deutan": [[0.367322, 0.860646, -0.227968],
               [0.280085, 0.672501, 0.047413],
               [-0.011820, 0.042940, 0.968881]],
    "tritan": [[1.255528, -0.076749, -0.178779],
               [-0.078411, 0.930809, 0.147602],
               [0.004733, 0.691367, 0.303900]],
}


def _hex2srgb(h):
    h = h.strip().lstrip("#")
    return [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]


def _s2lin(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _lin(h):
    return [_s2lin(c) for c in _hex2srgb(h)]


def _rel_lum(h):
    r, g, b = _lin(h)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a, b):
    hi, lo = sorted([_rel_lum(a), _rel_lum(b)], reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def _oklab_from_lin(rgb):
    r, g, b = rgb
    l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)
    m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3)
    s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    return (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
            1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s)


def oklch(h):
    L, a, b = _oklab_from_lin(_lin(h))
    return L, math.hypot(a, b)


def okhue(h):
    _, a, b = _oklab_from_lin(_lin(h))
    return (math.degrees(math.atan2(b, a)) % 360 + 360) % 360


def _simulate(h, kind):
    r, g, b = _lin(h)
    M = MACHADO[kind]
    return [min(1.0, max(0.0, M[i][0] * r + M[i][1] * g + M[i][2] * b)) for i in range(3)]


def delta_e(h1, h2, kind=None):
    a = _oklab_from_lin(_simulate(h1, kind) if kind else _lin(h1))
    b = _oklab_from_lin(_simulate(h2, kind) if kind else _lin(h2))
    return 100 * math.dist(a, b)


def validate_ordinal(palette, surface=SURFACE_LIGHT, mode="light"):
    rep, ok = [], True
    Ls = [oklch(c)[0] for c in palette]

    order = sorted(range(len(Ls)), key=lambda i: Ls[i])
    mono = order == list(range(len(Ls))) or order == list(reversed(range(len(Ls))))
    ok &= mono
    rep.append(("Lightness monotone", mono,
                "steps read light->dark" if mono else f"out of order: {[round(l,3) for l in Ls]}"))

    gaps = [abs(Ls[i + 1] - Ls[i]) for i in range(len(Ls) - 1)]
    thin = [(palette[i], palette[i + 1], round(g, 3))
            for i, g in enumerate(gaps) if g < ORDINAL_MIN_DL]
    ok &= not thin
    rep.append(("Adjacent dL", not thin,
                f"all gaps >= {ORDINAL_MIN_DL} (min {min(gaps):.3f})" if not thin
                else f"steps too close: {thin}"))

    by_l = sorted(palette, key=lambda c: oklch(c)[0])
    lightest = by_l[-1] if mode == "light" else by_l[0]
    cr = contrast(lightest, surface)
    ok &= cr >= ORDINAL_LIGHT_FLOOR
    rep.append(("Light-end contrast", cr >= ORDINAL_LIGHT_FLOOR,
                f"{lightest} at {cr:.2f}:1 vs surface (floor {ORDINAL_LIGHT_FLOOR})"))

    hues = [okhue(c) for c in palette]
    spread = max(hues) - min(hues)
    if spread > 180:
        spread = 360 - spread
    one = spread <= 40
    ok &= one
    rep.append(("Single hue", one, f"hue spread {spread:.0f}deg"))
    return rep, ok


def validate_categorical(palette, surface=SURFACE_LIGHT, mode="light", pairs="adjacent"):
    rep, ok = [], True
    lo, hi = BAND[mode]
    off = [(c, round(oklch(c)[0], 3)) for c in palette if not (lo <= oklch(c)[0] <= hi)]
    ok &= not off
    rep.append(("Lightness band", not off,
                f"all inside L {lo}-{hi}" if not off else f"outside: {off}"))

    lowc = [(c, round(oklch(c)[1], 3)) for c in palette if oklch(c)[1] < CHROMA_FLOOR]
    ok &= not lowc
    rep.append(("Chroma floor", not lowc,
                f"all >= {CHROMA_FLOOR}" if not lowc else f"below floor: {lowc}"))

    n = len(palette)
    pl = ([(i, j) for i in range(n) for j in range(i + 1, n)] if pairs == "all"
          else [(i, i + 1) for i in range(n - 1)])
    worst = min(((delta_e(palette[i], palette[j], k), k, palette[i], palette[j])
                 for k in ("protan", "deutan") for i, j in pl), default=(99, "", "", ""))
    state = "pass" if worst[0] >= CVD_TARGET else ("floor" if worst[0] >= CVD_FLOOR else "fail")
    ok &= state != "fail"
    rep.append(("CVD separation", state,
                f"worst {pairs} {worst[2]}<->{worst[3]} dE {worst[0]:.1f} ({worst[1]})"))

    nw = min(((delta_e(palette[i], palette[j]), palette[i], palette[j]) for i, j in pl),
             default=(99, "", ""))
    ok &= nw[0] >= NORMAL_FLOOR
    rep.append(("Normal-vision floor", nw[0] >= NORMAL_FLOOR,
                f"worst {pairs} {nw[1]}<->{nw[2]} dE {nw[0]:.1f} (floor {NORMAL_FLOOR})"))

    low = [(c, round(contrast(c, surface), 2)) for c in palette
           if contrast(c, surface) < CONTRAST_MIN]
    rep.append(("Contrast vs surface", "relief" if low else "pass",
                f"all >= {CONTRAST_MIN}:1" if not low else f"relief required: {low}"))
    return rep, ok


if __name__ == "__main__":
    print(f"surface = {SURFACE_LIGHT} (paper/PDF)\n")
    print("ORDINAL ramp — liquidity tier (low/medium/high):")
    ramp = [TIER_RAMP[t] for t in TIER_ORDER]
    print(f"  {ramp}")
    rep, ok = validate_ordinal(ramp)
    for name, st, detail in rep:
        print(f"  [{'PASS' if st is True else ('FAIL' if st is False else st.upper()):4}] "
              f"{name:22} {detail}")
    print(f"  => {'OK' if ok else 'FAILED'}\n")

    print("CATEGORICAL — venue (binance/okx), slots 1-2:")
    cat = [VENUE_COLORS["binance"], VENUE_COLORS["okx"]]
    print(f"  {cat}")
    rep2, ok2 = validate_categorical(cat, pairs="all")
    for name, st, detail in rep2:
        print(f"  [{'PASS' if st is True else ('FAIL' if st is False else st.upper()):4}] "
              f"{name:22} {detail}")
    print(f"  => {'OK' if ok2 else 'FAILED'}")
    raise SystemExit(0 if (ok and ok2) else 1)
