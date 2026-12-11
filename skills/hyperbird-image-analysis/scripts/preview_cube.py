"""Calibrated RGB preview + mean spectra for one ENVI cube (read-only on the source drive).

Reflectance = (raw - black) / (white - black), with white/black averaged over all
scan lines per (sample, band) -- the usual pushbroom flat-field. Also reports how
much the references vary along the scan, which tells whether that averaging matters.

Usage: .venv/bin/python preview_cube.py CUBE.hdr WHITE.hdr BLACK.hdr OUTDIR [--hyperbird-csv CSV]
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage
from spectral.io import envi

CHUNK = 40      # scan lines per read (~170 MB raw)
BIN = 4         # spatial binning for the stored reduced cube
SAT = 4095      # 12-bit camera


def open_cube(hdr):
    img = envi.open(str(hdr))
    wl = np.array([float(w) for w in img.metadata["wavelength"]])
    return img.open_memmap(interleave="bip", writable=False), wl


def ref_stats(mm, pix_ok=None, line_ok=None):
    """Per-(sample, band) mean over the valid (line, sample) pixels, plus the per-line mean profile.

    pix_ok: (L, S) bool -- e.g. inside the round white target. line_ok: (L,) bool -- e.g. no light leak.
    """
    L, S, B = mm.shape
    acc = np.zeros((S, B), np.float64)
    cnt = np.zeros(S, np.int64)
    line_mean = np.empty(L, np.float64)
    for l0 in range(0, L, CHUNK):
        blk = np.asarray(mm[l0:l0 + CHUNK], dtype=np.float32)
        line_mean[l0:l0 + len(blk)] = blk.mean((1, 2))
        ok = np.ones(blk.shape[:2], bool)
        if pix_ok is not None:
            ok &= pix_ok[l0:l0 + len(blk)]
        if line_ok is not None:
            ok &= line_ok[l0:l0 + len(blk), None]
        acc += (blk * ok[..., None]).sum(0)
        cnt += ok.sum(0)
    with np.errstate(invalid="ignore"):
        return (acc / cnt[:, None]).astype(np.float32), line_mean, cnt


def white_target_mask(mm, wl, frac=0.5):
    """(L, S) mask of the bright round white target, from one band near 650 nm."""
    b = nearest(wl, 650)
    band = np.stack([mm[l, :, b] for l in range(mm.shape[0])]).astype(np.float32)
    m = band > frac * np.percentile(band, 99)
    m = ndimage.binary_fill_holes(ndimage.binary_opening(m, iterations=3))  # fill dead-column stripes
    m = ndimage.binary_erosion(m, iterations=15)  # stay off the rim
    lab, n = ndimage.label(m)
    return lab == (1 + np.argmax(ndimage.sum(m, lab, range(1, n + 1)))) if n else m


def black_good_lines(mm, factor=1.5):
    """Drop scan lines with light leaking into the dark reference."""
    lm = np.array([np.asarray(mm[l, ::8, ::8]).mean() for l in range(mm.shape[0])])
    bad = lm > factor * np.median(lm)
    return ~ndimage.binary_dilation(bad, iterations=5)


def nearest(wl, nm):
    return int(np.argmin(np.abs(wl - nm)))


def main(a):
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    raw, wl = open_cube(a.cube)
    white, _ = open_cube(a.white)
    black, _ = open_cube(a.black)
    L, S, B = raw.shape
    print(f"cube {L}x{S}x{B}, {wl[0]:.1f}-{wl[-1]:.1f} nm", flush=True)

    print("finding white target...", flush=True); wmask = white_target_mask(white, wl)
    print("reading white...", flush=True); W, w_line, w_cnt = ref_stats(white, pix_ok=wmask)
    kgood = black_good_lines(black)
    print("reading black...", flush=True); K, k_line, _ = ref_stats(black, line_ok=kgood)
    denom = np.maximum(W - K, 1.0)  # NaN columns (no white coverage) stay NaN

    ib = {k: nearest(wl, nm) for k, nm in dict(R=650, G=560, B=460, NIR=800, RED=670).items()}
    full = {k: np.empty((L, S), np.float32) for k in ib}
    Lb, Sb = L // BIN, S // BIN
    binned = np.zeros((Lb, Sb, B), np.float32)
    sat = np.zeros(B, np.int64)

    print("reading cube...", flush=True)
    for l0 in range(0, L, CHUNK):
        blk = np.asarray(raw[l0:l0 + CHUNK])
        sat += (blk >= SAT).sum((0, 1))
        refl = (blk.astype(np.float32) - K) / denom
        for k, i in ib.items():
            full[k][l0:l0 + len(blk)] = refl[..., i]
        n = len(blk) // BIN * BIN
        r = refl[:n, :Sb * BIN].reshape(n // BIN, BIN, Sb, BIN, B).mean((1, 3))
        binned[l0 // BIN:l0 // BIN + len(r)] = r

    # --- tissue mask from NDVI ---
    ndvi = (full["NIR"] - full["RED"]) / np.maximum(full["NIR"] + full["RED"], 1e-6)
    mask = ndvi > a.ndvi_thr
    mask = ndimage.binary_opening(mask, iterations=2)
    lab, n = ndimage.label(mask)
    if n:
        mask = lab == (1 + np.argmax(ndimage.sum(mask, lab, range(1, n + 1))))
    mask = ndimage.binary_fill_holes(mask)  # keep low-NDVI speckle and veins inside the disk
    bg = ndimage.binary_dilation(mask, iterations=60) == 0
    mb = mask[:Lb * BIN, :Sb * BIN].reshape(Lb, BIN, Sb, BIN).all((1, 3))
    bgb = bg[:Lb * BIN, :Sb * BIN].reshape(Lb, BIN, Sb, BIN).all((1, 3))

    # --- spectra: whole tissue, background, 4 small ROIs inside the tissue ---
    spectra = {"tissue (mean)": np.nanmean(binned[mb], 0), "background": np.nanmean(binned[bgb], 0)}
    cy, cx = ndimage.center_of_mass(mb)
    ys, xs = np.nonzero(mb)
    rad = 0.45 * np.sqrt(mb.sum() / np.pi)
    rois = {"center": (cy, cx), "up": (cy - rad, cx), "left": (cy, cx - rad), "right": (cy, cx + rad)}
    roi_boxes = {}
    h = 6  # ROI half-size in binned px (= 48x48 full-res px)
    for name, (y, x) in rois.items():
        y, x = int(round(y)), int(round(x))
        sl = (slice(y - h, y + h), slice(x - h, x + h))
        sub_m = mb[sl]
        if sub_m.mean() > 0.9:
            spectra[f"ROI {name}"] = np.nanmean(binned[sl][sub_m], 0)
            roi_boxes[name] = (y * BIN, x * BIN, h * BIN)

    np.savez_compressed(out / "maps.npz", ndvi=ndvi.astype(np.float16), mask=mask, wmask=wmask,
                        rgb=np.dstack([full["R"], full["G"], full["B"]]).astype(np.float16),
                        nir=full["NIR"].astype(np.float16), red=full["RED"].astype(np.float16))
    df = pd.DataFrame(spectra, index=pd.Index(np.round(wl, 2), name="wavelength_nm"))
    df.to_csv(out / "spectra.csv")

    # --- RGB preview ---
    rgb = np.dstack([full["R"], full["G"], full["B"]])
    lo, hi = np.nanpercentile(rgb[mask] if mask.any() else rgb, [0.5, 99.5])
    rgb8 = np.nan_to_num(np.clip((rgb - lo) / (hi - lo), 0, 1) ** (1 / 1.6))
    plt.imsave(out / "rgb.png", rgb8)

    fig, ax = plt.subplots(1, 2, figsize=(14, 6.5))
    ax[0].imshow(rgb8); ax[0].set_title(f"Calibrated RGB ({wl[ib['R']]:.0f}/{wl[ib['G']]:.0f}/{wl[ib['B']]:.0f} nm)")
    ax[0].contour(mask, [0.5], colors="yellow", linewidths=0.8)
    for name, (y, x, hh) in roi_boxes.items():
        ax[0].add_patch(plt.Rectangle((x - hh, y - hh), 2 * hh, 2 * hh, fill=False, ec="red", lw=1.2))
        ax[0].text(x + hh + 8, y, name, color="red", fontsize=9, va="center")
    im = ax[1].imshow(ndvi, cmap="RdYlGn", vmin=-0.2, vmax=1); ax[1].set_title(f"NDVI (mask: NDVI > {a.ndvi_thr})")
    fig.colorbar(im, ax=ax[1], shrink=0.8)
    for x in ax: x.axis("off")
    fig.suptitle(Path(a.cube).stem); fig.tight_layout(); fig.savefig(out / "preview.png", dpi=110); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for k in df:
        ax.plot(wl, df[k], lw=2 if k.startswith("tissue") else 1, label=k,
                ls="--" if k == "background" else "-")
    if a.hyperbird_csv:
        hb = pd.read_csv(a.hyperbird_csv)
        row = hb[hb.iloc[:, 0] == Path(a.cube).stem]
        if len(row):
            ax.plot(hb.columns[1:].astype(float), row.iloc[0, 1:].astype(float), "k:", lw=2,
                    label="HyperBird output_pt1.csv")
    ax.set(xlabel="Wavelength (nm)", ylabel="Reflectance", title=f"Mean spectra — {Path(a.cube).stem}", ylim=(0, None))
    ax.grid(alpha=0.3); ax.legend(fontsize=9); fig.tight_layout(); fig.savefig(out / "spectra.png", dpi=110); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ax[0].plot(wl, np.nanmean(W, 0), label="white (inside target)"); ax[0].plot(wl, K.mean(0), label="black (good lines)")
    ax[0].axhline(SAT, color="r", ls=":", lw=1, label="12-bit max")
    ax[0].set(xlabel="Wavelength (nm)", ylabel="Counts", title="Reference mean spectra"); ax[0].legend()
    ax[1].imshow(wmask, cmap="gray"); ax[1].contour(mask, [0.5], colors="lime", linewidths=0.8)
    ax[1].set(title="White target used (white) + tissue mask (green)", xlabel="sample", ylabel="scan line")
    fig.tight_layout(); fig.savefig(out / "references.png", dpi=110); plt.close(fig)

    t = df["tissue (mean)"]
    summary = {
        "cube": str(a.cube), "white": str(a.white), "black": str(a.black),
        "tissue_px": int(mask.sum()), "tissue_frac": round(float(mask.mean()), 3),
        "ndvi_tissue_median": round(float(np.nanmedian(ndvi[mask])), 3),
        "tissue_px_outside_white_target": int((mask & ~wmask).sum()),
        "white_target_px": int(wmask.sum()), "white_cols_covered": int((w_cnt > 0).sum()),
        "black_lines_dropped": int((~kgood).sum()),
        "raw_saturated_px_total": int(sat.sum()), "worst_band_saturated_px": int(sat.max()),
        "white_max_count": float(np.nanmax(W)),
        "black_mean_count": round(float(K.mean()), 1),
        "tissue_refl_at": {f"{nm}nm": round(float(t.iloc[nearest(wl, nm)]), 4) for nm in (450, 550, 670, 750, 800, 950)},
        "refl_gt_1_frac_tissue": round(float((binned[mb] > 1).mean()), 4),
        "tissue_refl_max_band_nm_lt900": round(float(t[t.index < 900].max()), 4),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cube"); p.add_argument("white"); p.add_argument("black"); p.add_argument("outdir")
    p.add_argument("--hyperbird-csv"); p.add_argument("--ndvi-thr", type=float, default=0.4)
    main(p.parse_args())
