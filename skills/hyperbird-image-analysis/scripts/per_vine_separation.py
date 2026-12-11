"""Separation between the two isolates on each vine (genotype x isolate combinations, not pooled by REN1).

For every vine and time point, compares its isolate-A disk with its isolate-B disk:
  spec_rms_pct  RMS of the band-wise % difference (A-B)/mean over 420-750 nm (NIR ripple excluded)
  sam_deg       spectral angle (shape only, brightness removed) over 420-750 nm, degrees
  dE00          colour difference as the eye sees it (D65), CIEDE2000
  d_<index>     index(A) - index(B) for PSRI, NDVI, ARI, CIgreen, CRI1, PRI, L*
Rows are ordered by REN1 marker score. Disks with failed segmentation are blank (shown hatched).
Usage: per_vine_separation.py SPECTRA.csv INDICES.csv REN1.xlsx OUTDIR [--a 258 --b G19]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from colour import delta_e00

IDX = ["PSRI", "NDVI", "ARI", "CIgreen", "CRI1", "PRI", "L*"]


def main(a):
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    ind = pd.read_csv(a.indices)
    sp = pd.read_csv(a.spectra)
    wcols = list(sp.columns[5:]); wl = np.array(wcols, float)
    sel = (wl >= 420) & (wl <= 750)
    sp = sp.merge(ind[["folder", "name", "dpi"]], on=["folder", "name"])  # keeps only valid (non-failed) disks
    for df in (ind, sp):
        df["vine"] = df["name"].str.extract(r"_(T1[67]_\d+|ThompsonSeedless)_")[0]
        df["iso"] = df["name"].str.extract(r"_([^_]+)$")[0]
        df["t"] = df["dpi"].str.extract(r"([\d.]+)")[0].astype(float)
    ren = pd.read_excel(a.ren1)
    ren["vine"] = ren["Sample"].str.replace("sKarad_", "", regex=False)
    score = dict(zip(ren.vine, ren.Ren1))
    times = sorted(ind.t.unique())
    vines = sorted(ind.vine.unique(), key=lambda v: (v == "ThompsonSeedless", -score.get(v, -9)))
    S = {(r.vine, r.t, r.iso): r[wcols].to_numpy(float) for _, r in sp.iterrows()}
    I = {(r.vine, r.t, r.iso): r for _, r in ind.iterrows()}
    rows = []
    for v in vines:
        for t in times:
            rec = dict(vine=v, ren1_score=score.get(v), ren1=("TS" if v == "ThompsonSeedless" else
                       "REN1+" if score.get(v, 0) > 0 else "REN1-"), dpi=t)
            ka, kb = (v, t, a.a), (v, t, a.b)
            rec["have"] = f"{'A' if ka in S else '-'}{'B' if kb in S else '-'}"
            if ka in S and kb in S:
                xa, xb = S[ka][sel], S[kb][sel]
                rec["spec_rms_pct"] = float(np.sqrt(np.mean(((xa - xb) / ((xa + xb) / 2) * 100) ** 2)))
                rec["sam_deg"] = float(np.degrees(np.arccos(np.clip(xa @ xb / np.linalg.norm(xa) / np.linalg.norm(xb), -1, 1))))
                ia, ib = I[ka], I[kb]
                rec["dE00"] = float(delta_e00(np.array([[ia["L*"], ia["a*"], ia["b*"]]]), np.array([[ib["L*"], ib["a*"], ib["b*"]]]))[0])
                for k in IDX:
                    rec[f"d_{k}"] = ia[k] - ib[k]
            rows.append(rec)
    r = pd.DataFrame(rows)
    r.to_csv(out / "per_vine_separation.csv", index=False)

    # heatmaps: vines x time
    labels = [f"{v}  ({'TS' if v == 'ThompsonSeedless' else f'{score.get(v, np.nan):+.2f}'})" for v in vines]
    metrics = [("spec_rms_pct", f"spectral difference, RMS % (420-750 nm)", "magma_r", None),
               ("sam_deg", "spectral angle, degrees (shape only)", "magma_r", None),
               ("dE00", "colour difference ΔE00 (D65)", "magma_r", None),
               ("d_PSRI", f"PSRI {a.a} − {a.b}", "RdBu_r", "sym"),
               ("d_NDVI", f"NDVI {a.a} − {a.b}", "RdBu_r", "sym"),
               ("d_L*", f"L* {a.a} − {a.b}", "RdBu_r", "sym")]
    fig, axs = plt.subplots(1, len(metrics), figsize=(3.1 * len(metrics) + 1.5, 0.28 * len(vines) + 2), sharey=True)
    for ax, (m, title, cmap, sym) in zip(axs, metrics):
        M = r.pivot(index="vine", columns="dpi", values=m).reindex(index=vines, columns=times).to_numpy(float)
        if sym:
            lim = np.nanpercentile(np.abs(M), 95); kw = dict(vmin=-lim, vmax=lim)
        else:
            kw = dict(vmin=0, vmax=np.nanpercentile(M, 95))
        ax.add_patch(plt.Rectangle((-.5, -.5), len(times), len(vines), hatch="///", fill=False, color="0.8", lw=0, zorder=0))
        im = ax.imshow(np.ma.masked_invalid(M), aspect="auto", cmap=cmap, **kw, zorder=1)
        for i in range(len(vines)):
            for j in range(len(times)):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2g}" if abs(M[i, j]) < 10 else f"{M[i, j]:.0f}", ha="center", va="center", zorder=2, fontsize=5.5,
                            color="w" if (abs(M[i, j]) > 0.6 * kw["vmax"]) else "k")
        ax.set_xticks(range(len(times)), [f"{t:g}" for t in times]); ax.set_xlabel("dpi")
        ax.set_title(title, fontsize=9); fig.colorbar(im, ax=ax, shrink=0.4, pad=0.02)
        for i, v in enumerate(vines):  # line between REN1 classes
            if i and (score.get(vines[i - 1], 0) > 0) != (score.get(v, 0) > 0):
                ax.axhline(i - .5, color="k", lw=1)
    axs[0].set_yticks(range(len(vines)), labels, fontsize=7)
    fig.suptitle(f"{a.a} vs {a.b} on each vine (rows ordered by REN1 marker score; hatched = disk missing / failed segmentation)", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "per_vine_heatmap.png", dpi=140); plt.close(fig)

    # small multiples: PSRI and spectral difference per vine, both isolates
    n = len(vines); nc = 6; nr = int(np.ceil(n / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(2.6 * nc, 2.0 * nr), sharex=True, sharey=True)
    for ax, v in zip(axs.flat, vines):
        for iso, c in ((a.b, "#2a78d6"), (a.a, "#eb6834")):
            g = ind[(ind.vine == v) & (ind.iso == iso)].sort_values("t")
            ax.plot(g.t, g.PSRI, marker="o", ms=3, color=c, lw=1.2, label=iso)
        ax.set_title(f"{v} ({'TS' if v == 'ThompsonSeedless' else f'{score.get(v, np.nan):+.2f}'})", fontsize=7)
        ax.grid(alpha=.3); ax.tick_params(labelsize=6)
    for ax in list(axs.flat)[n:]:
        ax.set_axis_off()
    axs.flat[0].legend(fontsize=6)
    fig.supxlabel("dpi"); fig.supylabel("PSRI (senescence)")
    fig.suptitle(f"PSRI per vine: {a.b} (blue) and {a.a} (orange) disk from the same leaf", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "per_vine_psri.png", dpi=140); plt.close(fig)
    pd.set_option("display.width", 250)
    print(r.pivot(index="vine", columns="dpi", values="spec_rms_pct").reindex(vines).round(1).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("spectra"); p.add_argument("indices"); p.add_argument("ren1"); p.add_argument("outdir")
    p.add_argument("--a", default="258"); p.add_argument("--b", default="G19")
    main(p.parse_args())
