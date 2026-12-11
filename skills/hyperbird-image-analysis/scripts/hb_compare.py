"""Check whether HyperBird's own processed ROI spectra can stand in for ours (the HyperBird reuse check).

For every cube already processed by batch_spectra.py (OUR_BATCH/summary.csv), finds HyperBird's
<dataset>/processed/<sample>/<sample>_roi_stats.csv and <sample>_masks.npy on the drive and compares:
  - spectra: band-wise ratio HB/ours over 420-900 nm (median, max |dev|), RMSE, and r after SNV
  - indices: NDVI, PRI, PSRI, ARI, CIgreen, CRI1, CRI2, L*, a*, b* (same formulas as compute_indices.py)
  - masks: IoU of HyperBird's ROI with our shrunk disk ('core'), and their area ratio
Writes OUTDIR/hb_compare.csv, hb_compare_spectra.png, hb_compare_masks.png and prints PASS/FAIL per cube.

Pass criteria (all must hold; defaults are deliberately strict, see SKILL.md):
  median |ratio - 1| <= 0.03, max |ratio - 1| over 420-900 nm <= 0.08, SNV r >= 0.999,
  |dNDVI| <= 0.02, dE00 (colour) <= 2, mask IoU >= 0.90.

Usage: hb_compare.py DRIVE_ROOT OUR_BATCH OUTDIR
Read-only on the drive.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from colour import to_lab, delta_e00

TH = dict(med_dev=0.03, max_dev=0.08, snv_r=0.999, d_ndvi=0.02, dE=2.0, iou=0.90)
HALF = 5


def read_roi_stats(path):
    """HyperBird v2 <sample>_roi_stats.csv -> (wavelengths, mean, std).
    Layout: 'image_name,<n>' / 'roi_count,<k>' / blank / header 'roi_id,type,<wl...>' / rows type=mean|std."""
    lines = Path(path).read_text().splitlines()
    hi = next(i for i, l in enumerate(lines) if l.startswith("roi_id,"))
    from io import StringIO
    df = pd.read_csv(StringIO("\n".join(lines[hi:])))
    wl = df.columns[2:].astype(float).values
    mean = df[df["type"].str.strip() == "mean"].iloc[0, 2:].astype(float).values
    std = df[df["type"].str.strip() == "std"].iloc[0, 2:].astype(float).values
    return wl, mean, std


def indices(x, wl):
    W = lambda nm: x[np.abs(wl - nm) <= HALF].mean()
    N = lambda nm: x[np.argmin(np.abs(wl - nm))]
    r = {nm: N(nm) for nm in (510, 550, 670, 700, 800)}
    w = {nm: W(nm) for nm in (500, 531, 570, 680, 750)}
    lab = to_lab(np.nan_to_num(x[None]), wl)[0]
    return {"NDVI": (r[800] - r[670]) / (r[800] + r[670]), "PRI": (w[531] - w[570]) / (w[531] + w[570]),
            "PSRI": (w[680] - w[500]) / w[750], "ARI": 1 / r[550] - 1 / r[700], "CIgreen": r[800] / r[550] - 1,
            "CRI1": 1 / r[510] - 1 / r[550], "CRI2": 1 / r[510] - 1 / r[700],
            "L*": lab[0], "a*": lab[1], "b*": lab[2]}


def snv(x):
    return (x - x.mean()) / x.std()


def main(root, batch, outdir):
    root, batch, outdir = Path(root), Path(batch), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    sp = pd.read_csv(batch / "spectra_mean.csv")
    wcols = [c for c in sp.columns if c.replace(".", "", 1).isdigit()]
    wl = np.array(wcols, float)
    rows, curves = [], []
    for _, r in sp.iterrows():
        ds = Path(r.folder).parent if Path(r.folder).name == "raw" else Path(r.folder)
        pdir = root / ds / "processed" / r["name"]
        csv = pdir / f"{r['name']}_roi_stats.csv"
        if not csv.exists():
            rows.append(dict(folder=r.folder, name=r["name"], status="NO_HB_OUTPUT"))
            continue
        hwl, hm, _ = read_roi_stats(csv)
        ours = r[wcols].astype(float).values
        hb = np.interp(wl, hwl, hm)
        band = (wl >= 420) & (wl <= 900)
        ratio = hb / ours
        dev = np.abs(ratio[band] - 1)
        io, ih = indices(ours, wl), indices(hb, wl)
        rec = dict(folder=r.folder, name=r["name"], med_dev=np.median(dev), max_dev=dev.max(),
                   max_dev_nm=wl[band][dev.argmax()], rmse=np.sqrt(np.mean((hb[band] - ours[band]) ** 2)),
                   snv_r=np.corrcoef(snv(hb[band]), snv(ours[band]))[0, 1],
                   snv_r_750=np.corrcoef(snv(hb[band & (wl <= 750)]), snv(ours[band & (wl <= 750)]))[0, 1],
                   hb_max_refl=hm.max(), hb_clipped_bands=int((hm >= 0.999).sum()))
        for k in io:
            rec[f"d_{k}"] = ih[k] - io[k]
        rec["dE00"] = float(delta_e00(np.array([[io["L*"], io["a*"], io["b*"]]]),
                                      np.array([[ih["L*"], ih["a*"], ih["b*"]]]))[0])
        # masks
        mk = batch / "masks" / (r.folder.replace("/", "__") + "__" + r["name"] + ".npz")
        mnp = pdir / f"{r['name']}_masks.npy"
        if mk.exists() and mnp.exists():
            z = np.load(mk)
            b, (hbn, wbn) = int(z["bin"]), z["shape_bin"]
            core = np.unpackbits(z["core"])[: hbn * wbn].reshape(hbn, wbn).astype(bool)
            hmask = np.load(mnp)
            hmask = hmask.reshape(-1, *hmask.shape[-2:]).any(0)
            hm_b = hmask[: hbn * b, : wbn * b].reshape(hbn, b, wbn, b).mean((1, 3)) >= 0.5
            inter, union = (core & hm_b).sum(), (core | hm_b).sum()
            rec.update(iou=inter / union, area_ratio=hm_b.sum() / core.sum())
            curves.append((r, core, hm_b))
        rec["status"] = "PASS" if (rec["med_dev"] <= TH["med_dev"] and rec["max_dev"] <= TH["max_dev"]
                                   and rec["snv_r"] >= TH["snv_r"] and abs(rec["d_NDVI"]) <= TH["d_ndvi"]
                                   and rec["dE00"] <= TH["dE"] and rec.get("iou", 0) >= TH["iou"]) else "FAIL"
        rec["_ours"], rec["_hb"] = ours, hb
        rows.append(rec)

    ok = [x for x in rows if "_ours" in x]
    if ok:
        fig, ax = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
        for x in ok:
            lab = x["folder"].split("/")[0].split("_")[-1] + " " + x["name"]
            l, = ax[0].plot(wl, x["_ours"], lw=1.2, label=f"{lab} ours")
            ax[0].plot(wl, x["_hb"], "--", lw=1, color=l.get_color())
            ax[1].plot(wl, x["_hb"] / x["_ours"], lw=1, color=l.get_color(), label=lab)
        ax[0].set_ylabel("reflectance (solid ours, dashed HyperBird)")
        ax[1].axhline(1, color="k", lw=.5)
        for s in (1 - TH["max_dev"], 1 + TH["max_dev"]):
            ax[1].axhline(s, color="r", lw=.5, ls=":")
        ax[1].set_ylabel("HyperBird / ours"); ax[1].set_xlabel("nm"); ax[1].legend(fontsize=6, ncol=2)
        fig.tight_layout(); fig.savefig(outdir / "hb_compare_spectra.png", dpi=130); plt.close(fig)
    if curves:
        n = len(curves)
        fig, ax = plt.subplots(1, n, figsize=(2.6 * n, 2.8))
        for a, (r, c, h) in zip(np.atleast_1d(ax), curves):
            img = np.zeros(c.shape + (3,)); img[..., 0] = h; img[..., 1] = c; img[..., 2] = c & h
            a.imshow(img); a.set_axis_off()
            a.set_title(r.folder.split("/")[0].split("_")[-1] + "\n" + r["name"], fontsize=7)
        fig.suptitle("white = both, green = ours only, red = HyperBird only", fontsize=8)
        fig.tight_layout(); fig.savefig(outdir / "hb_compare_masks.png", dpi=130); plt.close(fig)
    df = pd.DataFrame([{k: v for k, v in x.items() if not k.startswith("_")} for x in rows])
    df.to_csv(outdir / "hb_compare.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(df.drop(columns=["folder"]).round(4).to_string(index=False))
    print(f"\n{(df.status == 'PASS').sum()}/{len(df)} PASS  thresholds: {TH}")
    return df


if __name__ == "__main__":
    main(*sys.argv[1:4])
