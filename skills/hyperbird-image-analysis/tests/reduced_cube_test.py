"""Reduced cubes and the proposed batch options, tested on synthetic cubes against the REAL batch_spectra.process():

  1  settings_sensitivity (emulation from the reduced cube) == process() run with that setting on the full cube,
     for edge-shrink 0.05, edge-shrink 0.05 + trim-nir 0.2, and --bg-fix: mean spectrum (10 nm bands) and fold numbers
  2  --also-shrink: the second spectrum of one pass == a separate pass with that edge-shrink
  3  --bg-fix: a dish-like hole inside the disk outline is removed; a dead brown area is kept

Usage: python reduced_cube_test.py    (exit code 0 = all passed)
"""
import json, os, sys, tempfile
from pathlib import Path
import numpy as np

SKILL = Path(__file__).resolve().parents[1]
os.environ.setdefault("HB_DESIGN", str(SKILL / "scripts/design_vg3.json"))
sys.path.insert(0, str(SKILL / "scripts")); sys.path.insert(0, str(SKILL / "tests"))
import batch_spectra as bs  # noqa: E402
import pixel_export as pe  # noqa: E402
import settings_sensitivity as ss  # noqa: E402
import cube_test as ct  # noqa: E402

wl = ct.wl; N = ct.N
dish = 0.05 * (1 + 0.9 * ct.nirboost)             # a dish / agar that is not spectrally flat: NDVI about 0.3


def make_hole(kind):
    """flat disk on the non-flat dish, with a hole (dish shows through) or nothing; 'necrotic' from cube_test on the same dish."""
    raw, W, K = ct.make("necrotic" if kind == "necrotic" else "flat")
    R = (raw.astype(np.float32) - K) / (W - K)
    yy, xx = np.mgrid[:N, :N].astype(float)
    outside = (xx - N / 2) ** 2 + (yy - N / 2) ** 2 > ct.R0 ** 2
    R[outside] = dish
    if kind == "hole":
        R[(xx - N / 2 - 40) ** 2 + (yy - N / 2 + 20) ** 2 <= 38 ** 2] = dish
    return np.clip(K + R * (W - K), 0, 4095).astype(np.uint16), W, K


def emulate(raw, W, K, sets, tmp, key="f__x"):
    base = bs.process(raw, wl, W, K)
    gb, db, lb, cb = base["masks_bin"]
    for d in ("masks", "cubes", "px"): (tmp / d).mkdir(exist_ok=True)
    np.savez_compressed(tmp / "masks" / f"{key}.npz", bin=bs.BIN, shape_bin=np.array(db.shape), disk=np.packbits(db), lesion=np.packbits(lb),
                        green=np.packbits(gb), core=np.packbits(cb), ndvi_bin=base["ndvi_bin"].astype(np.float16))
    (tmp / "cubes" / f"{key}.json").write_text(json.dumps(dict(circle=base["circle"], folded=bool(base["fold"]["folded"]))))
    pe.load_refs = lambda *a, **k: (W, K, None); pe.open_mm = lambda hdr, raw_=None: (raw, wl); pe.REFS = {"f": ("w.hdr", "k.hdr")}
    pe.export(tmp, "f", "x", tmp, tmp / "px" / f"{key}.npz", 2)
    rec, spec, wl10 = ss.one((key, tmp, tmp / "px", sets))
    assert spec is not None, rec
    return rec, spec, wl10


def bins(v, wl10):
    return np.array([np.nanmean(v[(wl >= c - 5) & (wl < c + 5)]) for c in wl10])


def main():
    checks = []
    sets = [(0.0, 0.0, False), (0.05, 0.0, False), (0.05, 0.2, False)]
    for kind in ("flat", "curved", "folded"):
        raw, W, K = ct.make(kind)
        with tempfile.TemporaryDirectory() as t:
            rec, spec, wl10 = emulate(raw, W, K, sets, Path(t))
        for k, (es, tr, _) in enumerate(sets):
            ref = bs.process(raw, wl, W, K, es, tr)
            d = float(np.nanmax(np.abs(spec[k] / bins(ref["mean"], wl10) - 1)))
            checks.append((f"{kind}: reduced cube == process(edge_shrink={es}, trim_nir={tr}), max rel diff of the mean spectrum", f"{100 * d:.4f} %", d < 2e-3))
            fb, tf = ref["fold"]["frac_bright"], ref["fold"]["trimmed_frac"]
            checks.append((f"{kind}: bright share and trimmed share agree ({es}, {tr})", (round(rec[f"s{k}_frac_bright"], 4), fb, round(rec[f"s{k}_trimmed_frac"], 4), tf),
                           abs(rec[f"s{k}_frac_bright"] - fb) < 0.01 and abs(rec[f"s{k}_trimmed_frac"] - tf) < 0.01))
        checks.append((f"{kind}: fold flag from the reduced cube == batch flag", (rec["s0_folded"], rec["batch_folded"]), rec["s0_folded"] == rec["batch_folded"]))
    raw, W, K = ct.make("flat")
    one = bs.process(raw, wl, W, K, 0.0, also_shrink=0.05)["mean_also_shrink"]; two = bs.process(raw, wl, W, K, 0.05)["mean"]
    checks.append(("--also-shrink 0.05 in one pass == separate pass with --edge-shrink 0.05", float(np.nanmax(np.abs(one - two))), np.allclose(one, two, equal_nan=True)))
    raw, W, K = make_hole("hole"); a = bs.process(raw, wl, W, K); b = bs.process(raw, wl, W, K, bg_fix=3)
    ndvi = lambda m: (m[bs.nearest(wl, 800)] - m[bs.nearest(wl, 670)]) / (m[bs.nearest(wl, 800)] + m[bs.nearest(wl, 670)])
    raw0, W0, K0 = make_hole("none"); clean = bs.process(raw0, wl, W0, K0)
    checks.append(("dish-like hole inside the outline: without --bg-fix it stays in the disk mask and lowers NDVI of the mean", (round(ndvi(a["mean"]), 4), round(ndvi(clean["mean"]), 4)),
                   ndvi(a["mean"]) < ndvi(clean["mean"]) - 0.005))
    checks.append(("--bg-fix removes the hole: dish pixels found, NDVI of the mean back to the clean disk's", (b["fold"]["dish_px"], round(ndvi(b["mean"]), 4), round(ndvi(clean["mean"]), 4)),
                   b["fold"]["dish_px"] > 0 and abs(ndvi(b["mean"]) - ndvi(clean["mean"])) < 0.004))
    with tempfile.TemporaryDirectory() as t:
        rec, spec, wl10 = emulate(raw, W, K, [(0.0, 0.0, False), (0.0, 0.0, 3)], Path(t))
    d = float(np.nanmax(np.abs(spec[1] / bins(b["mean"], wl10) - 1)))
    checks.append(("--bg-fix from the reduced cube == process(bg_fix=3)", f"{100 * d:.4f} %", d < 2e-3))
    rawn, Wn, Kn = make_hole("necrotic"); n = bs.process(rawn, wl, Wn, Kn, bg_fix=3)
    checks.append(("--bg-fix keeps dead brown tissue (no dish pixels removed)", n["fold"]["dish_px"], n["fold"]["dish_px"] == 0))
    b2 = bs.process(raw, wl, W, K, bg_fix=2); b3 = bs.process(raw, wl, W, K, bg_fix=3); n3 = bs.process(rawn, wl, Wn, Kn, bg_fix=3)
    checks.append(("--bg-fix 3 (rule 3): removes the dish-like hole as rule 2 does (px rule 2, rule 3), keeps dead brown tissue", (b2["fold"]["dish_px"], b3["fold"]["dish_px"], n3["fold"]["dish_px"]), b3["fold"]["dish_px"] > 0.9 * b2["fold"]["dish_px"] > 0 and n3["fold"]["dish_px"] == 0))
    checks.append(("--bg-fix on a clean flat disk removes nothing", bs.process(raw0, wl, W0, K0, bg_fix=3)["fold"]["dish_px"], bs.process(raw0, wl, W0, K0, bg_fix=3)["fold"]["dish_px"] == 0))
    bad = 0
    for name, val, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {val}"); bad += not ok
    print("ALL PASSED" if not bad else f"{bad} FAILED"); sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
