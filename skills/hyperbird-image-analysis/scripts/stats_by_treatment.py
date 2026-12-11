"""Treatment-group statistics on per-cube vegetation indices.

Tests (non-parametric; indices are not normal and groups are unequal):
  1. per dpi: Kruskal-Wallis across the 4 groups + epsilon-squared effect size
  2. per dpi: all pairwise Mann-Whitney U, Holm-corrected within each (index, dpi), Cliff's delta
  3. paired first -> last time point (same disk ID): Wilcoxon signed-rank per group, and
     Kruskal-Wallis on the per-disk change across groups (= does the change depend on treatment?)

Usage: stats_by_treatment.py INDICES.csv SUMMARY.csv OUTDIR
"""
import sys
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

INDICES = ["NDVI", "CIgreen", "PRI", "PSRI", "ARI", "CRI1", "CRI2"]
from design import GROUPS, COLORS, DPIS, CHANGE, paired_change, short  # groups / time points from design.json


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[o]).clip(max=1)
    out = np.empty(m); out[o] = adj
    return out


def cliffs_delta(a, b):
    a, b = np.asarray(a)[:, None], np.asarray(b)[None, :]
    return float(((a > b).mean() - (a < b).mean()))


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def main(ind_csv, sum_csv, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(ind_csv)
    s = pd.read_csv(sum_csv)[["folder", "name", "low_tissue"]]
    d = d.merge(s, on=["folder", "name"], how="left")
    dropped = pd.read_csv(sum_csv).query("low_tissue")
    d = d[d.low_tissue != True]

    # --- 1 + 2: between-group tests per dpi ---
    kw_rows, pw_rows = [], []
    for ix in INDICES:
        for dpi in DPIS:
            sub = d[d.dpi == dpi]
            samples = [sub.loc[sub.series == g, ix].dropna().values for g in GROUPS]
            H, p = stats.kruskal(*samples)
            n = sum(map(len, samples))
            kw_rows.append(dict(index=ix, dpi=dpi, H=H, p=p, epsilon2=H / (n - 1), n=n,
                                **{f"median {g}": np.median(x) for g, x in zip(GROUPS, samples)}))
            pairs = list(combinations(range(len(GROUPS)), 2))
            ps = [stats.mannwhitneyu(samples[i], samples[j]).pvalue for i, j in pairs]
            for (i, j), praw, padj in zip(pairs, ps, holm(ps)):
                pw_rows.append(dict(index=ix, dpi=dpi, A=GROUPS[i], B=GROUPS[j], p_raw=praw, p_holm=padj,
                                    cliffs_delta=cliffs_delta(samples[i], samples[j]),
                                    median_diff=np.median(samples[i]) - np.median(samples[j])))
    kw, pw = pd.DataFrame(kw_rows), pd.DataFrame(pw_rows)
    kw["p_holm_all"] = holm(kw.p)  # across all index x time tests

    kw.to_csv(out / "stats_kruskal_by_dpi.csv", index=False)
    pw.to_csv(out / "stats_pairwise.csv", index=False)

    # --- figure 1: distributions per group, per dpi, with KW result ---
    G = len(GROUPS) + 1  # slots per time point
    fig, axes = plt.subplots(2, 4, figsize=(max(17, 4.2 * G * len(DPIS) / 2.5), 8.5))
    for ax, ix in zip(axes.flat, INDICES):
        for k, dpi in enumerate(DPIS):
            sub = d[d.dpi == dpi]
            for gi, g in enumerate(GROUPS):
                x = sub.loc[sub.series == g, ix].values
                pos = k * G + gi
                ax.boxplot(x, positions=[pos], widths=0.6, showfliers=False, patch_artist=True,
                           boxprops=dict(facecolor=COLORS[g] + "55", edgecolor=COLORS[g], lw=1.2),
                           medianprops=dict(color=COLORS[g], lw=2), whiskerprops=dict(color=COLORS[g]),
                           capprops=dict(color=COLORS[g]))
                jit = np.random.default_rng(gi).uniform(-0.18, 0.18, len(x))
                ax.scatter(pos + jit, x, s=6, color=COLORS[g], alpha=0.5, lw=0)
            r = kw[(kw["index"] == ix) & (kw.dpi == dpi)].iloc[0]
            ax.text(k * G + (len(GROUPS) - 1) / 2, 1.0, f"{dpi}\nKW p={r.p_holm_all:.1g} {stars(r.p_holm_all)}\nε²={r.epsilon2:.2f}",
                    transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks([]); ax.set_title(ix, pad=36, fontweight="bold"); ax.grid(axis="y", alpha=0.3)
        for k in range(1, len(DPIS)):
            ax.axvline(k * G - 1, color="0.8", lw=1)
    leg = axes.flat[-1]; leg.axis("off")
    for g in GROUPS:
        leg.scatter([], [], color=COLORS[g], s=60, label=short(g))
    leg.legend(loc="center", fontsize=12, frameon=False, title="Treatment")
    leg.text(0.5, 0.12, f"n = {len(d)} cubes\n{len(dropped)} low-tissue cubes excluded\n"
             f"p: Kruskal–Wallis, Holm-corrected over {len(kw)} tests\nε²: share of rank variance explained by group",
             ha="center", fontsize=8.5, transform=leg.transAxes, color="0.3")
    fig.suptitle(f"Vegetation indices by treatment ({Path(ind_csv).stem})", fontsize=14)
    fig.tight_layout(); fig.savefig(out / "stats_boxplots.png", dpi=120); plt.close(fig)

    # --- figure 2: pairwise heatmap (Cliff's delta, starred by Holm p) ---
    pairs = [f"{a} vs {b}" for a, b in combinations(GROUPS, 2)]
    fig, axes = plt.subplots(1, len(DPIS), figsize=(7 * len(DPIS), 5.2), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, dpi in zip(axes, DPIS):
        sub = pw[pw.dpi == dpi]
        M = np.array([[sub[(sub["index"] == ix) & (sub.A + " vs " + sub.B == pr)].cliffs_delta.iloc[0]
                       for ix in INDICES] for pr in pairs])
        P = np.array([[sub[(sub["index"] == ix) & (sub.A + " vs " + sub.B == pr)].p_holm.iloc[0]
                       for ix in INDICES] for pr in pairs])
        im = ax.imshow(M, cmap="RdBu_r", vmin=-0.8, vmax=0.8, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                st = stars(P[i, j])
                ax.text(j, i, f"{M[i, j]:+.2f}\n{'' if st == 'ns' else st}", ha="center", va="center",
                        fontsize=8.5, color="black" if abs(M[i, j]) < 0.55 else "white")
        ax.set_xticks(range(len(INDICES)), INDICES); ax.set_yticks(range(len(pairs)), [short(p_) for p_ in pairs])
        ax.set_title(dpi)
    fig.colorbar(im, ax=list(axes), shrink=0.85, label="Cliff's δ (A higher → +)")
    fig.suptitle("Pairwise group differences — Mann-Whitney, Holm-corrected per index (* p<.05, ** <.01, *** <.001)")
    fig.savefig(out / "stats_pairwise.png", dpi=120, bbox_inches="tight"); plt.close(fig)

    # --- 3: paired change first -> last time point ---
    if len(DPIS) < 2:
        print("single time point: no paired-change analysis"); return
    wide = d.pivot_table(index=["id", "series"], columns="dpi", values=INDICES).dropna()
    ch_rows, chg_rows = [], []
    for ix in INDICES:
        delta = paired_change(wide, ix).rename("delta").reset_index()
        per = [delta.loc[delta.series == g, "delta"].values for g in GROUPS]
        for g, x in zip(GROUPS, per):
            ch_rows.append(dict(index=ix, group=g, n_pairs=len(x), median_change=np.median(x),
                                p_wilcoxon=stats.wilcoxon(x).pvalue))
        H, p = stats.kruskal(*per)
        chg_rows.append(dict(index=ix, H=H, p=p, n=sum(map(len, per))))
    ch, chg = pd.DataFrame(ch_rows), pd.DataFrame(chg_rows)
    ch["p_holm"] = holm(ch.p_wilcoxon)
    chg["p_holm"] = holm(chg.p)
    ch.to_csv(out / "stats_paired_change.csv", index=False)
    chg.to_csv(out / "stats_change_by_group.csv", index=False)

    # --- figure 3: paired change per group ---
    fig, axes = plt.subplots(1, len(INDICES), figsize=(18, 4.2))
    for ax, ix in zip(axes, INDICES):
        delta = paired_change(wide, ix).rename("delta").reset_index()
        for gi, g in enumerate(GROUPS):
            x = delta.loc[delta.series == g, "delta"].values
            ax.boxplot(x, positions=[gi], widths=0.6, showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor=COLORS[g] + "55", edgecolor=COLORS[g]),
                       medianprops=dict(color=COLORS[g], lw=2), whiskerprops=dict(color=COLORS[g]),
                       capprops=dict(color=COLORS[g]))
            p = ch[(ch["index"] == ix) & (ch.group == g)].p_holm.iloc[0]
            ax.text(gi, 1.0, stars(p), ha="center", va="bottom", fontsize=8, transform=ax.get_xaxis_transform())
        ax.axhline(0, color="0.5", lw=1)
        pg = chg[chg["index"] == ix].p_holm.iloc[0]
        ax.set_title(f"{ix}\nchange differs by group: p={pg:.2g}", fontsize=9.5, pad=14)
        ax.set_xticks(range(len(GROUPS)), [short(g).replace(" ", "\n") for g in GROUPS], fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel(f"{CHANGE} (same disk)")
    fig.suptitle(f"Paired change per disk ({len(wide)} disks imaged at both times); stars = Wilcoxon vs 0, Holm",
                 y=1.04)
    fig.tight_layout(); fig.savefig(out / "stats_paired_change.png", dpi=120, bbox_inches="tight"); plt.close(fig)

    pd.set_option("display.width", 200)
    print("Excluded:", dropped.name.tolist())
    print(kw[["index", "dpi", "H", "p_holm_all", "epsilon2"] + [f"median {g}" for g in GROUPS]].round(4).to_string())
    print(pw[pw.p_holm < 0.05][["index", "dpi", "A", "B", "p_holm", "cliffs_delta"]].round(4).to_string())
    print(ch.round(4).to_string()); print(chg.round(4).to_string())

    from fold_note import flag_note_summary
    flag_note_summary(sum_csv, set(d.id), False, out, "stats_by_treatment")


if __name__ == "__main__":
    main(*sys.argv[1:4])
