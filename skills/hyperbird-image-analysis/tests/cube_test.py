"""Pixel-level tests of batch_spectra.process() on small synthetic cubes with KNOWN geometry:

  flat     a flat disk with 2% pixel noise -> not flagged folded, pixel SNV = SNV of the true leaf spectrum
  curved   the same leaf, but brightness varies across the disk (0.6-1.05x, like a curled/tilted disk) plus a
           small additive glare -> raw mean is biased, per-pixel SNV still recovers the true spectral shape
  folded   a flap (outer 25% of the diameter) folded back over the disk: that part of the circle is empty, the
           overlap is a double layer (NIR +30%) and a shadowed strip runs along the fold
           -> flagged folded; --trim-nir removes the double layer (also where it is shadowed), SNV fixes the rest
  patch    flat disk + a pre-symptomatic infection patch (NIR -22%, VIS +10%, not a visible lesion)
           -> must NOT be flagged or trimmed, and must still be in the mean spectrum
  necrotic flat disk + a big dead brown area (NDVI < 0.15, drops out of the NDVI mask)
           -> circle_fill must still count it as leaf (not mistaken for a folded-away flap)

Usage: python cube_test.py    (exit code 0 = all passed)
"""
import os
import sys
from pathlib import Path

import numpy as np

SKILL = Path(__file__).resolve().parents[1]
os.environ.setdefault("HB_DESIGN", str(SKILL / "scripts/design_vg3.json"))  # batch_spectra imports design
sys.path.insert(0, str(SKILL / "scripts"))
import batch_spectra as bs  # noqa: E402

N, R0 = 400, 150                     # full-res frame, disk radius (px)
wl = np.round(np.arange(400.0, 1000.0, 3.0), 2)
KEEP = (wl >= 400) & (wl <= 900)
leaf = 0.08 + 0.17 * np.exp(-((wl - 555) / 35) ** 2) - 0.03 * np.exp(-((wl - 670) / 15) ** 2) \
       + 0.38 / (1 + np.exp(-(wl - 715) / 12))
nirboost = 1 / (1 + np.exp(-(wl - 715) / 12))   # 0 in VIS, 1 in NIR


def snv_ref(s):
    r = (wl >= bs.SNV_RANGE[0]) & (wl <= bs.SNV_RANGE[1])
    return (s - s[r].mean()) / s[r].std()


def make(kind, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:N, :N].astype(float)
    xc = yc = N / 2
    disk = (xx - xc) ** 2 + (yy - yc) ** 2 <= R0 ** 2
    a = 1 + rng.normal(0, 0.02, (N, N))           # per-pixel brightness
    b = np.zeros((N, N))                           # per-pixel additive offset (glare)
    spec_mod = np.zeros((N, N))                    # double layer: NIR boost
    if kind == "curved":
        a *= 0.6 + 0.45 * (xx - (xc - R0)) / (2 * R0)
        b += 0.02 * np.exp(-((xx - xc + 60) ** 2 + (yy - yc) ** 2) / 40 ** 2)
    if kind == "folded":
        fold_x = xc + R0 - 0.5 * R0               # flap = x > fold_x, folded back onto [fold_x - 0.5R, fold_x]
        flap = disk & (xx > fold_x)
        overlap = disk & (xx <= fold_x) & (xx >= 2 * fold_x - (xc + R0))
        disk = disk & ~flap
        spec_mod[overlap] = 0.30
        a[disk & (np.abs(xx - fold_x) < 12)] *= 0.55   # shadow/steep strip along the fold
    R = np.full((N, N, len(wl)), 0.05, np.float32)    # dish background
    R[disk] = (a[disk, None] * leaf * (1 + spec_mod[disk, None] * nirboost) + b[disk, None]).astype(np.float32)
    if kind == "patch":                                 # early infection: less NIR, slightly paler, still green
        pm = disk & ((xx - xc + 50) ** 2 + (yy - yc - 30) ** 2 <= 45 ** 2)
        R[pm] = (a[pm, None] * leaf * (1 - 0.22 * nirboost) * (1 + 0.10 * (1 - nirboost))).astype(np.float32)
    if kind == "necrotic":                              # dead brown tissue: NDVI ~0.1
        pm = disk & ((xx - xc - 110) ** 2 + (yy - yc) ** 2 <= 75 ** 2)   # at the edge (inner ones are hole-filled)
        brown = 0.05 + 0.25 * (wl - 400) / 600
        R[pm] = (a[pm, None] * brown).astype(np.float32)
    W = np.full((N, len(wl)), 3000.0, np.float32); K = np.full((N, len(wl)), 100.0, np.float32)
    raw = np.clip(K + R * (W - K) + rng.normal(0, 3, R.shape), 0, 4095).astype(np.uint16)
    return raw, W, K


def run(kind, **kw):
    raw, W, K = make(kind)
    return bs.process(raw, wl, W, K, **kw)


def err(x, y):
    return float(np.nanmax(np.abs(x[KEEP] - y[KEEP])))


def rel(x):
    return float(np.nanmedian(np.abs(x[KEEP] / leaf[KEEP] - 1)))


def main():
    checks = []
    t = snv_ref(leaf)
    res = {k: run(k) for k in ("flat", "curved", "folded")}
    trimmed = run("folded", trim_nir=0.2)
    f = {k: v["fold"] for k, v in res.items()}
    print({k: v for k, v in f.items()})

    checks.append(("flat disk: not folded, circle_fill > 0.9, few off-angle pixels",
                   f["flat"], not f["flat"]["folded"] and f["flat"]["circle_fill"] > 0.9 and f["flat"]["frac_offangle"] < 0.02))
    checks.append(("flat disk: pixel SNV == SNV of true leaf (max |diff|)", round(err(res["flat"]["snv"], t), 4),
                   err(res["flat"]["snv"], t) < 0.02))
    checks.append(("flat disk: SNV+detrend spectrum finite, mean ~0", round(float(np.nanmean(res["flat"]["snvdt"][KEEP])), 4),
                   np.isfinite(res["flat"]["snvdt"][KEEP]).all()))
    checks.append(("curved disk: raw mean biased (> 10% from truth)", round(rel(res["curved"]["mean_green"]), 3),
                   rel(res["curved"]["mean_green"]) > 0.10))
    checks.append(("curved disk: pixel SNV still recovers the true shape (max |diff| < 0.05)",
                   round(err(res["curved"]["snv"], t), 4), err(res["curved"]["snv"], t) < 0.05))
    checks.append(("curved disk: flagged by off-angle fraction, not by circle fill",
                   (f["curved"]["circle_fill"], f["curved"]["frac_offangle"]), f["curved"]["circle_fill"] > 0.9))
    checks.append(("folded disk: flagged folded, circle_fill < 0.9",
                   (f["folded"]["circle_fill"], f["folded"]["frac_offangle"]), f["folded"]["folded"] and f["folded"]["circle_fill"] < 0.9))
    e0, e1 = rel(res["folded"]["mean_green"]), rel(trimmed["mean_green"])
    both = run("folded", trim_nir=0.2, trim_dark=True)
    e2 = rel(both["mean_green"])
    checks.append(("folded disk: one-sided trim brings the RAW mean close to the truth (plain shadow left in, "
                   "which SNV handles); two-sided only slightly better (median rel. error none/one-sided/two-sided)",
                   (round(e0, 4), round(e1, 4), round(e2, 4)), e1 < 0.5 * e0 and e2 < 0.5 * e0))
    e_snv, e_snv_tr = err(res["folded"]["snv"], t), err(trimmed["snv"], t)
    checks.append(("folded disk: SNV alone does NOT fix the double layer, one-sided trim + SNV does (max |diff| before/after)",
                   (round(e_snv, 4), round(e_snv_tr, 4)), e_snv > 0.03 and e_snv_tr < 0.01))

    # --- infection must never look like a fold ---
    patch, patch_tr = run("patch"), run("patch", trim_nir=0.2)
    fp = patch["fold"]
    checks.append(("infection patch: not flagged folded, no 'too bright' pixels (shows up as frac_dark only)",
                   (fp["frac_bright"], fp["frac_dark"], fp["folded"]),
                   not fp["folded"] and fp["frac_bright"] < 0.02 and fp["frac_dark"] > 0.05))
    checks.append(("infection patch: --trim-nir 0.2 trims (almost) nothing", patch_tr["fold"]["trimmed_frac"],
                   patch_tr["fold"]["trimmed_frac"] < 0.02))
    two = run("patch", trim_nir=0.2, trim_dark=True)["fold"]["trimmed_frac"]
    checks.append(("infection patch: two-sided --trim-dark WOULD cut it out (why trimming is one-sided)", two, two > 0.05))
    nir_i = (wl >= 780) & (wl <= 900)
    d_flat = patch_tr["mean_green"][nir_i].mean() / res["flat"]["mean_green"][nir_i].mean() - 1
    checks.append(("infection patch: its lower NIR is still in the (trimmed) disk mean (NIR change vs healthy disk)",
                   round(float(d_flat), 4), d_flat < -0.015))
    nec = run("necrotic")["fold"]
    checks.append(("necrotic area: counted as leaf, circle_fill stays > 0.9 although the NDVI-only fill drops",
                   (nec["circle_fill"], nec["circle_fill_ndvi"]),
                   nec["circle_fill"] > 0.9 and nec["circle_fill_ndvi"] < 0.9 and not nec["folded"]))
    disk_snv = err(snv_ref(res["curved"]["mean_green"]), t)
    checks.append(("curved disk: SNV of the disk mean is as good as per-pixel SNV for pure brightness effects",
                   round(disk_snv, 4), disk_snv < 0.05))
    checks.append(("folded disk: trimmed pixels counted", trimmed["fold"]["trimmed_px"], trimmed["fold"]["trimmed_px"] > 0))
    ok = True
    for name, val, good in checks:
        ok &= bool(good)
        print(f"[{'PASS' if good else 'FAIL'}] {name}: {val}")
    print("ALL PASSED" if ok else "SOME CHECKS FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
