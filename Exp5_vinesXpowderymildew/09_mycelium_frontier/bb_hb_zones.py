"""Exp5: HyperBird pixels on / around / far from mycelium located on the BlackBird image of the same disk.
Mycelium: BB patch map (bb_maps.py, 128 px cells ~150 um), colony = p >= 0.85 in connected groups of >= 4 cells; 'any' = p >= 0.5.
BB day d (1, 2, 3, 6) is registered onto the HyperBird scan of the same day (bb_hb_register.py). The 6 dpi colony map is also carried
back to the HyperBird scans of 0, 1, 2, 3 dpi (HyperBird-HyperBird vein registration, pixel_register.register) = tissue that WILL carry
mycelium at 6 dpi.
Footprints at HyperBird day t:  same = colony seen on BB that day;  fut6 = colony at 6 dpi, minus mycelium already seen at day t.
Zones (valid tissue only: no veins, glare, 12 px rim; inside the BB field of view):
  on = footprint; near = 1-14 px outside it (10-150 um); mid = 15-56 px (160-600 um); far = > 57 px (~600 um) from ANY mycelium
  (p >= 0.5 that day or at 6 dpi). Null: footprint rotated 180 deg about the frame centre (variant rot180).
Out: one row per disk x day x footprint x variant x zone: n_px, median reflectance per band (b425..b895), median indices.
Usage: bb_hb_zones.py PIXELS BBMAPS REGDIR OUT.csv JOBS"""
import sys, json, re
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy import ndimage
from pixel_features import load
from pixel_within import index_maps, EDGE
from pixel_register import centred, warp, register
from bb_register import bb_to_hb
THR, ANY, MINC, FAR = 0.85, 0.5, 4, 57
ZON = {"near": (1, 14), "mid": (15, 56)}
def hb(f):
    z = np.load(f); R = z["R"].astype(np.float32); nm = z["band_nm"].astype(float); feat, m = load(f); core = m["core"]
    glare = (feat["vis"] > np.percentile(feat["vis"][core], 50) * 1.8) & core
    nd = np.where(core, feat["ndvi"], np.nanmedian(feat["ndvi"][core]))
    vein = ndimage.binary_dilation((ndimage.black_tophat(ndimage.gaussian_filter(nd, 1), size=9) > 0.04) | (ndimage.black_tophat(ndimage.gaussian_filter(nd, 3), size=41) > 0.05), iterations=1)
    ndv = np.nan_to_num(feat["ndvi"])   # batch mask can include agar / background where the disk moved or tore: drop large non-leaf areas
    L, n = ndimage.label(core & (ndimage.gaussian_filter(ndv, 3) < 0.55)); sz = ndimage.sum(np.ones_like(L), L, range(1, n + 1))
    nonleaf = ndimage.binary_dilation(np.isin(L, 1 + np.where(sz >= 300)[0]), iterations=8)
    ok = ndimage.binary_erosion(core, iterations=EDGE) & ~ndimage.binary_dilation(glare, iterations=2) & ~vein & ~nonleaf & (ndv > 0.5)
    ca = ndimage.center_of_mass(core); r = int(max(core.shape) / 2) + 10
    C = lambda x: centred(x, *ca, r)
    I = index_maps(R, nm)
    return dict(ok=C(ok.astype(np.float32)) > .5, R=np.stack([C(R[..., b]) for b in range(R.shape[-1])], -1), I={k: C(np.nan_to_num(v)) for k, v in I.items()}, nm=nm, ca=ca, r=r, shape=core.shape)
def uncentre(c, ca, r, shape):
    pad = r + 2; P = np.zeros((shape[0] + 2 * pad, shape[1] + 2 * pad), c.dtype)
    P[int(ca[0]) + pad - r:int(ca[0]) + pad + r, int(ca[1]) + pad - r:int(ca[1]) + pad + r] = c
    return P[pad:-pad, pad:-pad]
def bbmaps(mp, reg):
    M = np.load(mp); p = M["p"].astype(np.float32); t = M["tissue"]
    L, n = ndimage.label((p >= THR) & t, structure=np.ones((3, 3))); sz = ndimage.sum(np.ones_like(L), L, range(1, n + 1)); col = np.isin(L, 1 + np.where(sz >= MINC)[0])
    up = lambda m: bb_to_hb(np.kron(m.astype(np.float32), np.ones((4, 4), np.float32)), reg, 32)
    return up(col) > .5, up((p >= ANY) & t) > .5, up(np.ones_like(p)) > .99
def one(a):
    tail, px, bm, rd = a
    try:
        num, disk = tail.split("_", 1); rows = []; H = {}; BBm = {}; info = {}
        for d in (0, 1, 2, 3, 6):
            f = px / f"Exp5_11102026_{d}dpi__raw__{tail}.npz"
            if f.exists(): H[d] = hb(f)
        for d in (1, 2, 3, 6):
            rj = rd / f"bbreg_{d}dpi__{tail}.json"; mp = bm / f"{d}dpi__{num}-{disk}.npz"
            if d in H and rj.exists() and mp.exists():
                reg = json.loads(rj.read_text()); info[f"ncc_bb{d}"] = reg["ncc"]; BBm[d] = bbmaps(mp, reg)
        if 6 not in BBm: return tail, None, "no 6 dpi map"
        nat6 = [uncentre(m.astype(np.float32), H[6]["ca"], H[6]["r"], H[6]["shape"]) for m in BBm[6]]
        for t, h in H.items():
            fps = {}; anyt = np.zeros_like(h["ok"]); frame = np.ones_like(h["ok"])
            if t in BBm: c, an, fr = BBm[t]; fps["same"] = c; anyt |= an; frame &= fr
            if t == 6: c6, an6, fr6 = BBm[6]
            else:
                rg = register(str(px / f"Exp5_11102026_{t}dpi__raw__{tail}.npz"), str(px / f"Exp5_11102026_6dpi__raw__{tail}.npz"), max_angle=8.0); info[f"ncc_hb{t}_6"] = rg["ncc"]
                c6, an6, fr6 = [warp(m, rg, 1) > .5 for m in nat6]
                seen = ndimage.binary_dilation(anyt, iterations=2) if t in BBm else np.zeros_like(c6)
                fps["fut6"] = c6 & ~seen
            anyt = anyt | an6; frame = frame & fr6; ok = h["ok"] & frame
            for fpn, fp in fps.items():
                for var in ("real", "rot180"):
                    f_ = fp if var == "real" else fp[::-1, ::-1]; any_ = anyt if var == "real" else anyt[::-1, ::-1]
                    dfp = ndimage.distance_transform_edt(~f_); dany = ndimage.distance_transform_edt(~any_)
                    zones = {"on": f_, "far": dany > FAR}
                    for zn, (lo, hi) in ZON.items(): zones[zn] = (dfp >= lo) & (dfp <= hi) & ~any_
                    for zn, zm in zones.items():
                        zz = zm & ok
                        if zz.sum() < 30: continue
                        rec = dict(tail=tail, dpi=t, footprint=fpn, variant=var, zone=zn, n_px=int(zz.sum()))
                        rec.update({f"b{int(w)}": float(x) for w, x in zip(h["nm"], np.median(h["R"][zz], 0))})
                        rec.update({k: float(np.median(v[zz])) for k, v in h["I"].items()})
                        rows.append(rec)
        df = pd.DataFrame(rows)
        for k, v in info.items(): df[k] = v
        return tail, df, "ok " + " ".join(f"{k}={v:.2f}" for k, v in info.items())
    except Exception as e:
        import traceback; return tail, None, "error " + traceback.format_exc()[-400:]
if __name__ == "__main__":
    px, bm, rd, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    tails = sorted(f.stem.split("__raw__")[1] for f in px.glob("Exp5_11102026_6dpi__raw__*.npz"))
    per = out.parent / (out.stem + "_per_disk"); per.mkdir(exist_ok=True)
    if len(sys.argv) > 6: tails = [t for t in tails if int(t.split("_")[0]) in set(int(x) for x in sys.argv[6].split(","))]
    tails = [t for t in tails if not (per / f"{t}.csv").exists()]
    with Pool(int(sys.argv[5])) as pool:
        for tail, df, msg in pool.imap_unordered(one, [(t, px, bm, rd) for t in tails]):
            print(tail, msg, flush=True)
            if df is not None and len(df): df.to_csv(per / f"{tail}.csv", index=False)
    pd.concat([pd.read_csv(f) for f in sorted(per.glob("*.csv"))], ignore_index=True).to_csv(out, index=False)
