"""Mycelium probability map of BlackBird PNGs (hyphae_patch features + sKarad model hyphae_rf2.pkl), read from the day folders.
Out: OUT/<dpi>dpi__<name>.npz with p (patch grid, 128 full-res px ~150 um), tissue. Resumable.
Usage: bb_maps.py OUT JOBS DPI[,DPI..] [id,id,...]"""
import sys, pickle, re
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from PIL import Image
from hyphae_patch import maps, feats, grid, P
Image.MAX_IMAGE_PIXELS = None
BB = Path("/path/to/raw_data/BlackBird/Exp5_11102026")
MODEL = "/path/to/analysis/sKarad_analysis/blackbird/hyphae_map/hyphae_rf2.pkl"
def day_dir(d): return next(p for p in BB.glob(f"*_{d}dpi")) / "1"
def one(a):
    d, f, out = a
    dst = out / f"{d}dpi__{f.stem}.npz"
    if dst.exists(): return f.name, "skip"
    try:
        model = pickle.load(open(MODEL, "rb")); model.n_jobs = 1
        im = np.asarray(Image.open(f).convert("RGB")); M = maps(im); G = grid(M)
        F = np.array([feats(M, y, x) for y, x in G]); p = model.predict_proba(F)[:, 1]
        H, W = M["mn"].shape; gh, gw = H // P, W // P; pm = p.reshape(gh, gw)
        h = im[::2, ::2].astype(np.float32); green = (h[..., 1] > h[..., 2] * 1.4) & (h[..., 1] > 40)
        tissue = green[:gh * P, :gw * P].reshape(gh, P, gw, P).mean((1, 3)) > 0.5
        np.savez_compressed(dst, p=pm.astype(np.float16), tissue=tissue, P=P, scale=2)
        return f.name, f"cov85 {(pm[tissue] >= .85).mean():.3f}"
    except Exception as e: return f.name, f"error {e!r}"
if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); ids = set(int(x) for x in sys.argv[4].split(",")) if len(sys.argv) > 4 else None
    todo = [(d, f, out) for d in sys.argv[3].split(",") for f in sorted(day_dir(d).glob("*.png")) if not f.name.startswith("._") and (ids is None or int(re.match(r"(\d+)", f.name).group(1)) in ids)]
    print(len(todo), "images", flush=True)
    with Pool(int(sys.argv[2])) as pool:
        for n, m in pool.imap_unordered(one, todo): print(n, m, flush=True)
