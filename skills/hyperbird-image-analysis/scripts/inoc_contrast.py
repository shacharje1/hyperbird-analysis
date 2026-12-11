"""Inoculated vs mock (design.json "infection"), per time point and for the paired first -> last change.
Contrasts: all inoculated groups pooled vs mock, and the matched inoculated group vs mock (same treatment,
only inoculation differs).
Usage: inoc_contrast.py INDICES.csv OUTDIR"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from stats_by_treatment import INDICES, holm, cliffs_delta, stars
from design import DPIS, CHANGE, POS, NEG, INOCULATED, paired_change, short, need

need(POS and NEG, "infection pair (inoculated / mock)")
CONTRASTS = {f"All inoculated vs {short(NEG)}": INOCULATED, f"{short(POS)} vs {short(NEG)}": [POS]}
WHEN = DPIS + (["change"] if CHANGE else [])
d = pd.read_csv(sys.argv[1]); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
wide = d.pivot_table(index=["id", "series"], columns="dpi", values=INDICES).dropna()
rows = []
for cname, inoc in CONTRASTS.items():
    for ix in INDICES:
        for when in WHEN:
            if when == "change":
                v = paired_change(wide, ix).reset_index(name="v")
            else:
                v = d[d.dpi == when][["series", ix]].rename(columns={ix: "v"})
            a, b = v[v.series.isin(inoc)].v.values, v[v.series == NEG].v.values
            rows.append(dict(contrast=cname, index=ix, when=when, n_inoc=len(a), n_nln=len(b),
                             median_inoc=np.median(a), median_nln=np.median(b),
                             cliffs_delta=cliffs_delta(a, b), p=stats.mannwhitneyu(a, b).pvalue))
r = pd.DataFrame(rows)
r["p_holm"] = r.groupby("contrast").p.transform(holm)  # per contrast
r.to_csv(out / "stats_inoculated_vs_nln.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
cols = WHEN
for ax, cname in zip(axes, CONTRASTS):
    s = r[r.contrast == cname].set_index(["index", "when"])
    M = np.array([[s.loc[(ix, w), "cliffs_delta"] for w in cols] for ix in INDICES])
    P = np.array([[s.loc[(ix, w), "p_holm"] for w in cols] for ix in INDICES])
    im = ax.imshow(M, cmap="RdBu_r", vmin=-0.8, vmax=0.8, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            st = stars(P[i, j])
            ax.text(j, i, f"{M[i, j]:+.2f} {'' if st == 'ns' else st}", ha="center", va="center", fontsize=9,
                    color="white" if abs(M[i, j]) > 0.55 else "black")
    ax.set_xticks(range(len(cols)), DPIS + ([f"{CHANGE}\n(same disk)"] if CHANGE else [])); ax.set_yticks(range(len(INDICES)), INDICES)
    ax.set_title(cname)
fig.colorbar(im, ax=axes, shrink=0.85, label="Cliff's δ (inoculated higher → +)")
fig.suptitle(f"Inoculated vs mock — Mann-Whitney, Holm over {len(INDICES) * len(cols)} tests per panel (* <.05, ** <.01, *** <.001)")
fig.savefig(out / "stats_inoculated_vs_nln.png", dpi=120, bbox_inches="tight")
pd.set_option("display.width", 200)
print(r.round(4).to_string())
from fold_note import flag_note  # noqa: E402
flag_note(d, out=out, what="inoc_contrast")
