"""Python port of the dataviz skill's palette validator.

The skill ships `scripts/validate_palette.js` and is emphatic that the colour
checks are computed, not eyeballed. No node runtime is available here, so the
same maths is reproduced: OKLab dE (x100), Machado-Oliveira-Fernandes (2009)
severity-1.0 CVD simulation, WCAG contrast, and the ordinal-ramp checks. Constants
are copied from the reference implementation.

Run: .venv/bin/python -m src.figures.palette_check
"""
from __future__ import annotations

import itertools
import math

CHROMA_FLOOR = 0.10
CVD_TARGET, CVD_FLOOR = 8.0, 6.0
NORMAL_FLOOR = 15.0
CONTRAST_MIN = 3.0
ORDINAL_MIN_DL = 0.06
ORDINAL_LIGHT_FLOOR = 2.0
SURFACE = {"light": "#fcfcfb", "dark": "#1a1a19"}

MACHADO = {
    "protan": ((0.152286, 1.052583, -0.204868),
               (0.114503, 0.786281, 0.099216),
               (-0.003882, -0.048116, 1.051998)),
    "deutan": ((0.367322, 0.860646, -0.227968),
               (0.280085, 0.672501, 0.047413),
               (-0.011820, 0.042940, 0.968881)),
    "tritan": ((1.255528, -0.076749, -0.178779),
               (-0.078411, 0.930809, 0.147602),
               (0.004733, 0.691367, 0.303900)),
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


def _simulate(h, kind):
    r, g, b = _lin(h)
    M = MACHADO[kind]
    return [min(1.0, max(0.0, M[i][0] * r + M[i][1] * g + M[i][2] * b)) for i in range(3)]


def delta_e(h1, h2, kind=None):
    a = _oklab_from_lin(_simulate(h1, kind) if kind else _lin(h1))
    b = _oklab_from_lin(_simulate(h2, kind) if kind else _lin(h2))
    return 100 * math.dist(a, b)


def validate_categorical(pal, mode="light", pairs="all"):
    surf = SURFACE[mode]
    idx = (list(itertools.combinations(range(len(pal)), 2)) if pairs == "all"
           else [(i, i + 1) for i in range(len(pal) - 1)])
    rows, ok = [], True

    lowc = [(c, round(oklch(c)[1], 3)) for c in pal if oklch(c)[1] < CHROMA_FLOOR]
    ok &= not lowc
    rows.append(("Chroma floor", not lowc, "all >= 0.10" if not lowc else f"too grey: {lowc}"))

    worst_cvd, worst_pair = 99.0, None
    for kind in ("protan", "deutan"):
        for i, j in idx:
            d = delta_e(pal[i], pal[j], kind)
            if d < worst_cvd:
                worst_cvd, worst_pair = d, (pal[i], pal[j], kind)
    cvd_ok = worst_cvd >= CVD_TARGET
    band = worst_cvd >= CVD_FLOOR
    ok &= band
    rows.append((f"CVD separation ({pairs} pairs)", cvd_ok,
                 f"worst dE {worst_cvd:.1f} {worst_pair[0]}<->{worst_pair[1]} ({worst_pair[2]})"
                 + ("" if cvd_ok else f" — {'FLOOR BAND, needs secondary encoding' if band else 'BELOW FLOOR'}")))

    worst_n = min(delta_e(pal[i], pal[j]) for i, j in idx)
    n_ok = worst_n >= NORMAL_FLOOR
    ok &= n_ok
    rows.append(("Normal-vision floor", n_ok, f"worst dE {worst_n:.1f} (>= {NORMAL_FLOOR})"))

    low = [(c, round(contrast(c, surf), 2)) for c in pal if contrast(c, surf) < CONTRAST_MIN]
    rows.append(("Contrast vs surface", not low,
                 "all >= 3:1" if not low else f"RELIEF RULE (labels/table required): {low}"))
    return ok, rows


def validate_ordinal(pal, mode="light"):
    surf = SURFACE[mode]
    Ls = [oklch(c)[0] for c in pal]
    rows, ok = [], True

    order = sorted(range(len(Ls)), key=lambda i: Ls[i])
    mono = order == list(range(len(Ls))) or order == list(reversed(range(len(Ls))))
    ok &= mono
    rows.append(("Lightness monotone", mono,
                 "steps read light->dark" if mono else f"out of order: {[round(l,3) for l in Ls]}"))

    gaps = [abs(Ls[i + 1] - Ls[i]) for i in range(len(Ls) - 1)]
    thin = [(pal[i], pal[i + 1], round(g, 3)) for i, g in enumerate(gaps) if g < ORDINAL_MIN_DL]
    ok &= not thin
    rows.append(("Adjacent dL", not thin,
                 f"all gaps >= {ORDINAL_MIN_DL} (min {min(gaps):.3f})" if not thin else f"too close: {thin}"))

    lightest = max(pal, key=lambda c: oklch(c)[0])
    c = contrast(lightest, surf)
    lok = c >= ORDINAL_LIGHT_FLOOR
    ok &= lok
    rows.append(("Lightest step vs surface", lok, f"{lightest} contrast {c:.2f} (>= {ORDINAL_LIGHT_FLOOR})"))

    hues = []
    for h in pal:
        L, a, b = _oklab_from_lin(_lin(h))
        hues.append(math.degrees(math.atan2(b, a)) % 360)
    spread = max(hues) - min(hues)
    hok = spread <= 40
    ok &= hok
    rows.append(("Single hue", hok, f"hue spread {spread:.1f} deg"))
    return ok, rows


# ---- the two palettes this project's figures use ----------------------------
TIER_RAMP = ["#86b6ef", "#2a78d6", "#104281"]     # low, medium, high (ordinal)
VENUE_PAIR = ["#2a78d6", "#eb6834"]               # binance, okx (categorical slots 1,2)
INK = {"primary": "#0b0b0b", "secondary": "#52514e", "muted": "#8a8880",
       "grid": "#e4e3df", "surface": "#fcfcfb"}


def main():
    allok = True
    print("ORDINAL tier ramp (liquidity is ordered: low < medium < high)")
    ok, rows = validate_ordinal(TIER_RAMP, "light")
    allok &= ok
    for n, p, d in rows:
        print(f"  [{'PASS' if p else 'FAIL'}] {n:26} {d}")

    print("\nCATEGORICAL venue pair, all-pairs")
    ok, rows = validate_categorical(VENUE_PAIR, "light", "all")
    allok &= ok
    for n, p, d in rows:
        print(f"  [{'PASS' if p else 'FAIL'}] {n:26} {d}")

    print(f"\n{'ALL CHECKS PASS' if allok else 'FAILURES PRESENT'}")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())
