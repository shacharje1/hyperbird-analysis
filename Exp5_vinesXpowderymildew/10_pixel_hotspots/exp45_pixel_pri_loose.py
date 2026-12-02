"""LOOSE OFF-ANGLE variant: off-angle = NIR plateau (780-900 nm) > 40% from the disk median (batch masks use 20%).

Pixel-by-pixel PRI / PRIn (and a few companions) inside each disk, from the raw cubes: within-disk spread and local hotspots.

For each cube (chosen dpi, one experiment):
  calibration as stage 4: reflectance = (raw - black) / (white - black), cached refs from batch_v1/refs
  bands: 531, 570, 635, 670, 685, 700, 800, 815, 835 nm, each the mean over +-5 nm; binned 2 x 2 (BIN2)
  area: batch_v1 mask disk, minus lesion, minus off-angle (curled) pixels, inside the core; eroded 2 binned-4 px
  per pixel: PRI = (R570-R531)/(R570+R531) (pipeline sign, PRI570); NDVI; RDVI = (R800-R670)/sqrt(R800+R670); PRIn = PRI / (RDVI * R700/R670);
             NIR = R800; redtrough = (R685-R635)/50*100 (red-trough slope, %/100 nm); nirslope = (R835-R815)/20*100
  per feature, per disk: mean, sd, MAD, skew, percentiles 1/5/25/50/75/95/99
  hotspots: residual = value - local mean (masked Gaussian, sigma 8 binned px ~ leaf-scale gradients removed);
            robust SD s = 1.4826 x MAD(residual); low = residual < -3 s, high = residual > +3 s;
            frac_low/high = share of area pixels; n_low/n_high = clusters >= 3 px per 10,000 area px
Out: OUT/json/<key>.json (one per cube, resumable), OUT/maps/<key>.npz (PRI, PRIn at binned 4, float16)
Usage: exp45_pixel_pri.py EXP DATA_ROOT BATCH_DIR OUT DPI[,DPI...] [WORKERS]
"""
import json
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage, stats
from spectral.io import envi

EXP, ROOT, BATCH, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
DPI = [int(x) for x in sys.argv[5].split(",")]
WORKERS = int(sys.argv[6]) if len(sys.argv) > 6 else 4
BANDS = [531, 570, 635, 670, 685, 700, 800, 815, 835]
B2 = 2; CHUNK = 40; SIG = 8.0; HALF = 5; OFF_THR = 0.40
FEATS = ["PRI", "PRIn", "NDVI", "NIR", "redtrough", "nirslope"]


def unpack(z, k, shape):
    return np.unpackbits(z[k])[: shape[0] * shape[1]].reshape(shape).astype(bool)


def one(args):
    folder, name = args
    key = f"{folder.replace('/', '__')}__{name}"
    jp = OUT / "json" / f"{key}.json"
    if jp.exists():
        return key, "skip"
    try:
        t0 = time.time()
        z = np.load(BATCH / "masks" / f"{key}.npz")
        sh = tuple(z["shape_bin"])
        area = unpack(z, "disk", sh) & ~unpack(z, "lesion", sh)
        if "core" in z.files: area &= unpack(z, "core", sh)
        area = ndimage.binary_erosion(area, iterations=2)
        if area.sum() < 500:
            jp.write_text(json.dumps(dict(folder=folder, name=name, error="small area"))); return key, "small"
        r = np.load(BATCH / "refs" / f"{folder.replace('/', '__')}.npz"); W, K = r["W"], r["K"]
        hdr = ROOT / folder / f"{name}.hdr"
        if not hdr.exists():
            hdr = sorted((ROOT / folder).glob("*.hdr"))[0]
        img = envi.open(str(hdr), image=str(ROOT / folder / f"{name}.raw"))
        wl = np.array([float(w) for w in img.metadata["wavelength"]])
        mm = img.open_memmap(interleave="bip", writable=False)
        L, S, _ = mm.shape
        sets = [np.nonzero(np.abs(wl - b) <= HALF)[0] for b in BANDS]  # +-5 nm windows, as the pipeline's PRI
        sets.append(np.nonzero((wl >= 780) & (wl <= 900))[0])  # NIR plateau, as batch_spectra
        allidx = np.unique(np.concatenate(sets)); pos = {i: k for k, i in enumerate(allidx)}
        Wd = np.maximum(W[:, allidx] - K[:, allidx], 1.0).astype(np.float32); Kd = K[:, allidx].astype(np.float32)
        Lb, Sb = L // B2, S // B2
        R = np.empty((Lb, Sb, len(BANDS) + 1), np.float32)
        for l0 in range(0, Lb * B2, CHUNK):
            refl = (np.asarray(mm[l0:l0 + CHUNK])[:, :, allidx].astype(np.float32) - Kd) / Wd
            refl = np.stack([refl[..., [pos[i] for i in s]].mean(-1) for s in sets], -1)
            n = len(refl) // B2 * B2; m_ = Sb * B2
            R[l0 // B2:(l0 + n) // B2] = refl[:n, :m_].reshape(n // B2, B2, Sb, B2, -1).mean((1, 3))
        b = dict(zip(BANDS + ["plateau"], np.moveaxis(R, 2, 0)))
        with np.errstate(all="ignore"):
            PRI = (b[570] - b[531]) / (b[570] + b[531])  # pipeline sign (PRI570)
            NDVI = (b[800] - b[670]) / (b[800] + b[670])
            RDVI = (b[800] - b[670]) / np.sqrt(b[800] + b[670])
            M = dict(PRI=PRI, PRIn=PRI / (RDVI * b[700] / b[670]), NDVI=NDVI, NIR=b[800],
                     redtrough=(b[685] - b[635]) / 50 * 100, nirslope=(b[835] - b[815]) / 20 * 100)
        a2 = np.zeros((Lb, Sb), bool)  # binned-4 mask -> binned-2 grid
        up = np.kron(area, np.ones((2, 2), bool))[:Lb, :Sb]
        a2[:up.shape[0], :up.shape[1]] = up
        dev = np.abs(b["plateau"] / np.median(b["plateau"][a2]) - 1)
        off = a2 & (dev > OFF_THR)
        frac_off = float(off.sum() / a2.sum()); a2 &= ~off
        rec = dict(exp=EXP, folder=folder, name=name, area_px=int(a2.sum()), frac_off40=frac_off)
        maps = {}
        for f, X in M.items():
            ok = a2 & np.isfinite(X)
            v = X[ok]
            lo, hi = np.percentile(v, [0.1, 99.9]); v = np.clip(v, lo, hi)
            Xc = np.where(ok, np.clip(X, lo, hi), 0.0)
            num = ndimage.gaussian_filter(Xc, SIG); den = ndimage.gaussian_filter(ok.astype(np.float32), SIG)
            res = np.where(ok, Xc - num / np.maximum(den, 1e-6), np.nan)
            rv = res[ok]; s = 1.4826 * np.median(np.abs(rv - np.median(rv)))
            low = ok & (res < -3 * s); high = ok & (res > 3 * s)
            lab, nlab = ndimage.label(low, np.ones((3, 3))); szl = ndimage.sum(low, lab, range(1, nlab + 1)) if nlab else np.array([])
            lab2, nlab2 = ndimage.label(high, np.ones((3, 3))); szh = ndimage.sum(high, lab2, range(1, nlab2 + 1)) if nlab2 else np.array([])
            pc = np.percentile(v, [1, 5, 25, 50, 75, 95, 99])
            rec.update({f"{f}_mean": float(v.mean()), f"{f}_sd": float(v.std()), f"{f}_mad": float(1.4826 * np.median(np.abs(v - pc[3]))),
                        f"{f}_skew": float(stats.skew(v)), **{f"{f}_p{q}": float(x) for q, x in zip([1, 5, 25, 50, 75, 95, 99], pc)},
                        f"{f}_res_sd": float(s), f"{f}_frac_low": float(low.sum() / ok.sum()), f"{f}_frac_high": float(high.sum() / ok.sum()),
                        f"{f}_n_low": float((szl >= 3).sum() / ok.sum() * 1e4), f"{f}_n_high": float((szh >= 3).sum() / ok.sum() * 1e4)})
            if f in ("PRI", "PRIn"):
                x4 = np.where(ok, X, np.nan)[: Lb // 2 * 2, : Sb // 2 * 2].reshape(Lb // 2, 2, Sb // 2, 2)
                with np.errstate(all="ignore"):
                    maps[f] = np.nanmean(x4, (1, 3)).astype(np.float16)
        rec["seconds"] = round(time.time() - t0, 1)
        np.savez_compressed(OUT / "maps" / f"{key}.npz", **maps)
        jp.write_text(json.dumps(rec))
        return key, f"ok {rec['seconds']}s"
    except Exception:
        return key, "ERROR " + traceback.format_exc().splitlines()[-1]


if __name__ == "__main__":
    (OUT / "json").mkdir(parents=True, exist_ok=True); (OUT / "maps").mkdir(exist_ok=True)
    s = pd.read_csv(BATCH / "summary.csv")
    s = s[~s.get("low_tissue", False).astype(bool)] if "low_tissue" in s else s
    s["dpi"] = s.folder.str.extract(r"_(\d+)dpi")[0].astype(int)
    s = s[s.dpi.isin(DPI) & s.folder.str.contains(r"_1[01]\d+2026|_11032026", regex=True)]
    if EXP == "Exp5": s = s[s.folder.str.startswith("Exp5_11102026")]
    todo = list(zip(s.folder, s.name))
    print(f"{EXP}: {len(todo)} cubes, dpi {DPI}, {WORKERS} workers", flush=True)
    t = time.time()
    with Pool(WORKERS) as p:
        for i, (k, msg) in enumerate(p.imap_unordered(one, todo), 1):
            print(f"[{i}/{len(todo)} {time.time() - t:.0f}s] {k}: {msg}", flush=True)
    print("done", flush=True)
