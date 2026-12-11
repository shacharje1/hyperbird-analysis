"""Planned treatment contrasts (from design.json "contrasts") on per-cube indices.
Mann-Whitney per time point and on the paired first -> last time point change, Holm within each contrast.
Usage: planned_contrasts.py INDICES.csv OUTDIR LABEL"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from stats_by_treatment import INDICES, holm, cliffs_delta, stars
from design import CONTRASTS, DPIS, CHANGE, paired_change, short, need

need(CONTRASTS, "contrasts")
CONTRASTS = [(f"{t}\n({short(A)} vs {short(B)})", A, B) for t, A, B in CONTRASTS]  # delta > 0 means A higher
WHEN = DPIS + (["change"] if CHANGE else [])

ind, out, label = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
out.mkdir(parents=True, exist_ok=True)
d = pd.read_csv(ind)
wide = d.pivot_table(index=["id", "series"], columns="dpi", values=INDICES).dropna()
rows = []
for title, A, B in CONTRASTS:
    for ix in INDICES:
        for when in WHEN:
            if when == "change":
                v = paired_change(wide, ix).reset_index(name="v")
            else:
                v = d[d.dpi == when][["series", ix]].rename(columns={ix: "v"})
            a, b = v[v.series == A].v.values, v[v.series == B].v.values
            rows.append(dict(contrast=title.split("\n")[0], A=A, B=B, index=ix, when=when, n_A=len(a), n_B=len(b),
                             median_A=np.median(a), median_B=np.median(b), cliffs_delta=cliffs_delta(a, b),
                             p=stats.mannwhitneyu(a, b).pvalue))
r = pd.DataFrame(rows)
r["p_holm"] = r.groupby("contrast").p.transform(holm)
r.to_csv(out / f"planned_contrasts_{label}.csv", index=False)

fig, axes = plt.subplots(1, len(CONTRASTS), figsize=(4.8 * len(CONTRASTS), 5), sharey=True, squeeze=False)
axes = axes[0]
for ax, (title, A, B) in zip(axes, CONTRASTS):
    s = r[r.contrast == title.split("\n")[0]].set_index(["index", "when"])
    M = np.array([[s.loc[(ix, w), "cliffs_delta"] for w in WHEN] for ix in INDICES])
    P = np.array([[s.loc[(ix, w), "p_holm"] for w in WHEN] for ix in INDICES])
    im = ax.imshow(M, cmap="RdBu_r", vmin=-0.8, vmax=0.8, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            st = stars(P[i, j])
            ax.text(j, i, f"{M[i, j]:+.2f} {'' if st == 'ns' else st}", ha="center", va="center", fontsize=9,
                    color="white" if abs(M[i, j]) > 0.55 else "black")
    ax.set_xticks(range(len(WHEN)), DPIS + ([f"{CHANGE}\n(same disk)"] if CHANGE else [])); ax.set_yticks(range(len(INDICES)), INDICES)
    ax.set_title(title, fontsize=10.5)
fig.colorbar(im, ax=list(axes), shrink=0.85, label="Cliff's δ (first group higher → +)")
fig.suptitle(f"Planned contrasts — {label} — Mann-Whitney, Holm over {len(INDICES) * len(WHEN)} tests per panel (* <.05, ** <.01, *** <.001)", y=1.06)
fig.savefig(out / f"planned_contrasts_{label}.png", dpi=110, bbox_inches="tight")
pd.set_option("display.width", 220)
print(r[r.p_holm < 0.05][["contrast", "index", "when", "median_A", "median_B", "cliffs_delta", "p_holm"]].round(4).to_string())
from fold_note import flag_note  # noqa: E402
flag_note(d, out=out, what="planned_contrasts")
