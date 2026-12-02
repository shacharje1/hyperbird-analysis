"""Export a compact per-pixel reflectance cube for each disk, for pixel-level analysis (e.g. mycelium patches).
Same calibration as batch_spectra.py (R = (raw - K) / (W - K), cached refs in BATCH_OUT/refs), then
  spatial bin 2 x 2 (half the full resolution), spectral bins of 10 nm from 420 to 900 nm (48 bands),
  cropped to the disk's bounding box (+ margin) from the batch run's saved masks, stored as float16.
Saved per cube: R (h, w, 48), disk / core / lesion / green masks at the same 2x2 grid, band centres, crop offsets.
About 1/80 of the raw size; read-only on the source drive. Resumable (skips cubes already exported).
Usage: pixel_export.py ROOT INVENTORY.csv BATCH_OUT OUTDIR [--only "folder/name;..."] [--bin 2]
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from batch_spectra import open_mm, load_refs, BIN as MBIN
from design import REFS

CHUNK = 128


def unpack(z, key):
    h, w = z["shape_bin"]
    return np.unpackbits(z[key])[:h * w].reshape(h, w).astype(bool)


def export(root, folder, name, batch_out, out, sbin, hdr_borrow=False):
    W, K, _ = load_refs(root, folder, batch_out / "refs", print)
    hdr = root / folder / f"{name}.hdr"
    if not hdr.exists():
        hdr = root / REFS[folder][0]
    mm, wl = open_mm(hdr, root / folder / f"{name}.raw")
    L, S, B = mm.shape
    z = np.load(batch_out / "masks" / f"{folder.replace('/', '__')}__{name}.npz")
    masks = {k: unpack(z, k) for k in ("disk", "core", "lesion", "green")}
    ys, xs = np.nonzero(masks["disk"])
    pad = 4
    y0, y1 = max(ys.min() - pad, 0) * MBIN, min(ys.max() + pad + 1, masks["disk"].shape[0]) * MBIN
    x0, x1 = max(xs.min() - pad, 0) * MBIN, min(xs.max() + pad + 1, masks["disk"].shape[1]) * MBIN
    y1 = y0 + (y1 - y0) // sbin * sbin; x1 = x0 + (x1 - x0) // sbin * sbin
    edges = np.arange(420, 901, 10); groups = [np.where((wl >= lo) & (wl < lo + 10))[0] for lo in edges[:-1]]
    bmin, bmax = min(g[0] for g in groups), max(g[-1] for g in groups) + 1
    denom = np.maximum(W - K, 1.0)[x0:x1, bmin:bmax]; Kc = K[x0:x1, bmin:bmax]
    H, Wd = (y1 - y0) // sbin, (x1 - x0) // sbin
    R = np.zeros((H, Wd, len(groups)), np.float32)
    gi = [g - bmin for g in groups]
    for l0 in range(y0, y1, CHUNK):
        l1 = min(l0 + CHUNK, y1)
        blk = np.asarray(mm[l0:l1, x0:x1, bmin:bmax]).astype(np.float32)
        refl = (blk - Kc) / denom
        spec = np.stack([refl[..., g].mean(-1) for g in gi], -1)
        n = (l1 - l0) // sbin * sbin
        R[(l0 - y0) // sbin:(l0 - y0 + n) // sbin] = spec[:n].reshape(n // sbin, sbin, Wd, sbin, -1).mean((1, 3))
    f = MBIN // sbin
    up = {k: np.repeat(np.repeat(m, f, 0), f, 1)[y0 // sbin:y0 // sbin + H, x0 // sbin:x0 // sbin + Wd] for k, m in masks.items()}
    np.savez_compressed(out, R=R.astype(np.float16), band_nm=edges[:-1] + 5, y0=y0, x0=x0, bin=sbin,
                        **{k: np.packbits(v) for k, v in up.items()}, shape=np.array([H, Wd]))
    return H, Wd


def main(a):
    root, bo, out = Path(a.root), Path(a.batch_out), Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    inv = pd.read_csv(a.inventory)
    inv = inv[~inv.name.str.contains("white|black", case=False) & inv.has_raw & inv.folder.isin(REFS)]
    if a.only:
        want = {x.strip() for x in a.only.split(";")}
        inv = inv[(inv.folder + "/" + inv.name).isin(want)]
    inv = inv.sort_values(["folder", "name"])
    t_all = time.time(); n = 0
    for _, r in inv.iterrows():
        key = f"{r.folder.replace('/', '__')}__{r['name']}"
        dst = out / f"{key}.npz"
        if dst.exists() or not (bo / "masks" / f"{key}.npz").exists():
            continue
        t0 = time.time()
        try:
            H, Wd = export(root, r.folder, r["name"], bo, dst, a.bin)
            n += 1
            print(f"{time.strftime('%H:%M:%S')} {key}: {H}x{Wd} px, {time.time() - t0:.0f} s  ({n} done, {(time.time() - t_all) / n:.0f} s/cube avg)", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[error] {key}: {e!r}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root"); p.add_argument("inventory"); p.add_argument("batch_out"); p.add_argument("outdir")
    p.add_argument("--only"); p.add_argument("--bin", type=int, default=2)
    main(p.parse_args())
