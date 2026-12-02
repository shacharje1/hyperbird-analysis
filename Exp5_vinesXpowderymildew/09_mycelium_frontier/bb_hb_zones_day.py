"""Exp5: HyperBird pixels on / around / far from the mycelium seen on the BlackBird image of the SAME day (1, 2, 3, 6 dpi).
No information from later days is used. Mycelium = BB patch map (150 um cells), colony = p >= 0.85 in connected groups of >= MINC cells;
'any' = p >= 0.5. BB day d is registered onto the HyperBird scan of day d (bb_hb_register.py).
Zones (valid leaf tissue, inside the BB field of view), distance from the colony edge (frontier):
  on = inside colony; r1 = 10-150 um outside; r2 = 160-300 um; r3 = 310-600 um; far = > 600 um from ANY mycelium that day.
Null: colony map rotated 180 deg (variant rot180).
Usage: bb_hb_zones_day.py PIXELS BBMAPS REGDIR OUT.csv JOBS [MINC]"""
import sys, json
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy import ndimage
import bb_hb_zones as Z
ZON = {"r1": (1, 14), "r2": (15, 28), "r3": (29, 56)}; FAR = 57
MINC = int(sys.argv[6]) if len(sys.argv) > 6 else 2
def one(a):
    f, bm, rd = a
    try:
        d, tail = f.stem.replace("Exp5_11102026_", "").split("dpi__raw__"); d = int(d); num, disk = tail.split("_", 1)
        rj = rd / f"bbreg_{d}dpi__{tail}.json"; mp = bm / f"{d}dpi__{num}-{disk}.npz"
        if not (rj.exists() and mp.exists()): return f.stem, None, "no map/reg"
        reg = json.loads(rj.read_text()); Z.MINC = MINC; col, any_, frame = Z.bbmaps(mp, reg); h = Z.hb(f); ok = h["ok"] & frame; rows = []
        nmv = h["nm"]; B = lambda w: h["R"][..., int(np.argmin(abs(nmv - w)))]
        rg = B(675) / np.maximum(B(555), 1e-4); bg = B(465) / np.maximum(B(555), 1e-4); nir = h["R"][..., (nmv >= 760) & (nmv <= 880)].mean(-1)
        for var in ("real", "rot180"):
            c = col if var == "real" else col[::-1, ::-1]; an = any_ if var == "real" else any_[::-1, ::-1]
            if not c.any(): continue
            dc = ndimage.distance_transform_edt(~c); da = ndimage.distance_transform_edt(~an)
            zones = {"on": c, "far": da > FAR}; fz = zones["far"] & ok
            if fz.sum() < 300: continue
            rg95, bg75, bg95, nir50 = np.percentile(rg[fz], 95), np.percentile(bg[fz], 75), np.percentile(bg[fz], 95), np.median(nir[fz])
            brown = (rg > rg95) & (bg < bg75) & (nir < nir50)      # red lifted without blue, NIR below normal: browning-like
            white = (rg > rg95) & (bg > bg95)                      # red and blue lifted together: mycelium / scattering-like
            for zn, (lo, hi) in ZON.items(): zones[zn] = (dc >= lo) & (dc <= hi) & ~an
            for zn, zm in zones.items():
                zz = zm & ok
                if zz.sum() < 30: continue
                rec = dict(tail=tail, dpi=d, variant=var, zone=zn, n_px=int(zz.sum()), ncc_bb=reg["ncc"], col_px=int((col & ok).sum()))
                rec.update(f_brown=float(brown[zz].mean()), f_white=float(white[zz].mean()))
                rec.update({f"b{int(w)}": float(x) for w, x in zip(h["nm"], np.median(h["R"][zz], 0))})
                rec.update({k: float(np.median(v[zz])) for k, v in h["I"].items()})
                rows.append(rec)
        return f.stem, pd.DataFrame(rows), "ok %d rows" % len(rows)
    except Exception as e:
        import traceback; return a[0].stem, None, "error " + traceback.format_exc()[-300:]
if __name__ == "__main__":
    px, bm, rd, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    per = out.parent / (out.stem + "_per_cube"); per.mkdir(parents=True, exist_ok=True)
    fs = [f for f in sorted(px.glob("Exp5_11102026_*dpi__raw__*.npz")) if "_0dpi__" not in f.name and not (per / f"{f.stem}.csv").exists()]
    with Pool(int(sys.argv[5])) as pool:
        for st, df, msg in pool.imap_unordered(one, [(f, bm, rd) for f in fs]):
            print(st, msg, flush=True)
            if df is not None: df.to_csv(per / f"{st}.csv", index=False)
    pd.concat([pd.read_csv(f) for f in sorted(per.glob("*.csv")) if f.stat().st_size > 5], ignore_index=True).to_csv(out, index=False)
