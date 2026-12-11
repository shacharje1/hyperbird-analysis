"""Disease signature from the known-susceptible check, and a per-disk disease-likeness score.
Makes NO assumption about which other vines are resistant or susceptible.

1. Change of each disk since the first time point, as % of its own first-time spectrum. No reference and
   no normalisation (default --no-bg): each day's cubes are already calibrated to that day's own white and
   black scans, which removes day-to-day lamp changes, and comparing each disk with itself at the same scan
   position cancels position effects. Optional --bg uses a per-cube dish-background brightness; NOT
   recommended with HyperBird RGB PNGs (hsi2color can normalise each image to its own max; in sKarad the
   PNG background scattered ~9% per cube).
2. Signature = the corrected change of the susceptible check (default ThompsonSeedless, mean of its disks)
   at the last time point, 420-750 nm (NIR ripple excluded).
3. Score per disk and time = projection of its corrected change onto the signature, scaled so that the
   check at the last time point = 1. 0 = no change in the direction the infected check moved.
   shape_r = correlation of the disk's change with the signature (shape only, any size).
   The spread of scores at the earliest time points (before the check shows anything) is the noise floor.
The REN1 marker score is only printed as a label, never used. Validate against a real disease measure
(e.g. BlackBird % colonised) before calling any vine susceptible.
Usage: disease_signature.py SPECTRA.csv INDICES.csv BACKGROUND.csv REN1.xlsx OUTDIR [--check ThompsonSeedless] [--no-bg]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def srgb_lin(v):
    v = np.asarray(v, float) / 255
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def main(a):
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    ind = pd.read_csv(a.indices)[["folder", "name", "dpi"]]
    sp = pd.read_csv(a.spectra).merge(ind, on=["folder", "name"])
    wcols = [c for c in sp.columns if c.replace(".", "", 1).isdigit()]
    wl = np.array(wcols, float); sel = (wl >= 420) & (wl <= 750); wl = wl[sel]
    X = sp[wcols].to_numpy(float)[:, sel]
    sp["vine"] = sp["name"].str.extract(r"_(T1[67]_\d+|ThompsonSeedless)_")[0]
    sp["iso"] = sp["name"].str.extract(r"_([^_]+)$")[0]
    sp["t"] = sp["dpi"].str.extract(r"([\d.]+)")[0].astype(float)
    times = sorted(sp.t.unique()); t0, tl = times[0], times[-1]
    # physical lighting correction
    if not a.bg:
        bgf = np.ones(len(sp))
    else:
        bg = pd.read_csv(a.background)
        bg["t"] = bg.t.replace({0: t0}).astype(float)  # folder '0dpi' is the first time point
        bmap = {(r.t, r["name"]): srgb_lin(r.bg) for _, r in bg.iterrows()}
        bgf = np.array([bmap.get((t, n), np.nan) for t, n in zip(sp.t, sp["name"])])
        if np.isnan(bgf).any():
            raise SystemExit(f"{np.isnan(bgf).sum()} cubes have no background value")
        bgf = bgf / np.median(bgf)
    Xc = X / bgf[:, None]
    key = {(v, i, t): k for k, (v, i, t) in enumerate(zip(sp.vine, sp.iso, sp.t))}
    chg = np.full_like(Xc, np.nan)
    for k, (v, i, t) in enumerate(zip(sp.vine, sp.iso, sp.t)):
        k0 = key.get((v, i, t0))
        if k0 is not None:
            chg[k] = (Xc[k] - Xc[k0]) / Xc[k0] * 100
    chk = (sp.vine == a.check).to_numpy()
    sig = np.nanmean(chg[chk & (sp.t == tl).to_numpy()], 0)
    if np.isnan(sig).all():
        raise SystemExit("check has no valid disk at the last time point")
    sp["score"] = [np.nan if np.isnan(c).any() else c @ sig / (sig @ sig) for c in chg]
    sp["shape_r"] = [np.nan if np.isnan(c).any() else np.corrcoef(c, sig)[0, 1] for c in chg]
    sp["mean_change_pct"] = np.nanmean(chg, 1)
    sp["bg_factor"] = bgf
    early = sp[(sp.t > t0) & (sp.t <= times[min(2, len(times) - 1)]) & ~sp.vine.eq(a.check)].score.dropna()
    lo_n, hi_n = np.percentile(early, [5, 95]) if len(early) else (np.nan, np.nan)
    sp[["folder", "name", "vine", "iso", "t", "score", "shape_r", "mean_change_pct", "bg_factor"]].to_csv(out / "disease_score.csv", index=False)
    pd.DataFrame({"nm": wl, "signature": sig}).to_csv(out / "disease_signature.csv", index=False)

    # figure 1: the check's corrected change over time, against the spread of all disks
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    cm = plt.get_cmap("viridis")
    allt = chg[(sp.t == tl).to_numpy() & ~chk]
    for ax, iso in zip(axs, sorted(sp.iso.unique(), reverse=True)):
        lo, hi = np.nanpercentile(allt, [10, 90], 0)
        ax.fill_between(wl, lo, hi, color="0.6", alpha=.3, label=f"all other disks at {tl:g} dpi (10-90%)")
        for j, t in enumerate(times[1:]):
            k = key.get((a.check, iso, t))
            if k is not None and not np.isnan(chg[k]).all():
                ax.plot(wl, chg[k], color=cm(j / max(1, len(times) - 2)), lw=1.6, label=f"{t:g} dpi")
        ax.axhline(0, color="k", lw=.5); ax.set_title(f"{a.check} {iso}"); ax.set_xlabel("nm"); ax.legend(fontsize=7)
    axs[0].set_ylabel(f"% change since {t0:g} dpi ({'dish-background' if a.bg else 'no'} lighting correction)")
    fig.suptitle(f"What infection does to the known-susceptible {a.check}")
    fig.tight_layout(); fig.savefig(out / "disease_signature.png", dpi=130); plt.close(fig)

    # figure 2: score heatmap, vines x (isolate, time), ordered by the result (not by any hypothesis)
    ren = pd.read_excel(a.ren1); ren["vine"] = ren["Sample"].str.replace("sKarad_", "", regex=False)
    rs = dict(zip(ren.vine, ren.Ren1))
    late = sp[sp.t >= times[-2]].groupby("vine").score.mean()
    vines = sorted(sp.vine.unique(), key=lambda v: (v != a.check, -late.get(v, -9)))
    isos = sorted(sp.iso.unique(), reverse=True)
    fig, axs = plt.subplots(1, len(isos), figsize=(4.2 * len(isos) + 1.6, 0.27 * len(vines) + 2.2), sharey=True)
    for ax, iso in zip(axs, isos):
        M = sp[sp.iso == iso].pivot_table(index="vine", columns="t", values="score").reindex(index=vines, columns=times[1:])
        ax.add_patch(plt.Rectangle((-.5, -.5), len(times) - 1, len(vines), hatch="///", fill=False, color="0.8", lw=0, zorder=0))
        im = ax.imshow(np.ma.masked_invalid(M.to_numpy(float)), aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, zorder=1)
        for i in range(len(vines)):
            for j in range(len(times) - 1):
                v = M.iat[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", zorder=2, fontsize=6,
                            color="w" if abs(v) > .6 else "k", fontweight="bold" if v > hi_n else "normal")
        ax.set_xticks(range(len(times) - 1), [f"{t:g}" for t in times[1:]]); ax.set_xlabel("dpi"); ax.set_title(f"{iso} disks")
    axs[0].set_yticks(range(len(vines)), [f"{v}" + ("  (known susceptible)" if v == a.check else f"  [REN1 marker {rs.get(v, np.nan):+.2f}]")
                                          for v in vines], fontsize=7)
    fig.colorbar(im, ax=axs, shrink=.5, label=f"disease-likeness (1 = {a.check} at {tl:g} dpi)")
    fig.suptitle(f"How far each disk changed in the direction the infected {a.check} did (since {t0:g} dpi, 420-750 nm)\n"
                 f"rows ordered by mean score at {times[-2]:g}-{tl:g} dpi; bold = above the early-dpi noise (95th pct {hi_n:.2f}); "
                 f"REN1 marker shown for comparison only", fontsize=9)
    fig.savefig(out / "disease_score_heatmap.png", dpi=140, bbox_inches="tight"); plt.close(fig)
    pd.set_option("display.width", 220)
    print(f"background factors: {bgf.min():.3f}-{bgf.max():.3f};  early-dpi noise (5-95%): {lo_n:.2f} to {hi_n:.2f}")
    print(sp.pivot_table(index="vine", columns=["iso", "t"], values="score").reindex(vines).round(2).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("spectra"); p.add_argument("indices"); p.add_argument("background"); p.add_argument("ren1"); p.add_argument("outdir")
    p.add_argument("--check", default="ThompsonSeedless"); p.add_argument("--bg", action="store_true", help="apply the dish-background correction from BACKGROUND.csv")
    main(p.parse_args())
