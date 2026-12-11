"""Paired isolate contrast for designs where each leaf (genotype) carries one disk per isolate.

For every genotype with both disks valid at a time point: diff = index(258) - index(G19).
  - level:  Wilcoxon signed-rank of diff across REN1+ genotypes, per index x dpi
  - change: diff(t) - diff(first time point), i.e. how the isolate gap grows after inoculation,
            which removes any disk-to-disk baseline difference present at 0 dpi
Holm over all index x dpi tests within each family. REN1- (n=3) and TS (n=1) are shown as points only.
Usage: paired_isolate.py INDICES.csv OUTDIR [--a 258 --b G19]
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

IDX = ["NDVI", "PRI", "PSRI", "ARI", "CIgreen", "CRI1", "CRI2", "L*", "a*", "b*"]


def holm(p):
    p = np.asarray(p, float); out = np.full_like(p, np.nan); ok = ~np.isnan(p)
    q = p[ok]; o = np.argsort(q); m = len(q)
    adj = np.maximum.accumulate((m - np.arange(m)) * q[o]).clip(max=1)
    r = np.empty(m); r[o] = adj; out[ok] = r
    return out


def main(a):
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(a.indices)
    d["geno"] = d["name"].str.extract(r"_(T1[67]_\d+|ThompsonSeedless)_")[0]
    d["t"] = d["dpi"].str.extract(r"([\d.]+)")[0].astype(float)
    times = sorted(d.t.unique())
    w = d.pivot_table(index=["geno", "group", "t"], columns="cond", values=IDX)
    diff = pd.DataFrame({k: w[(k, a.a)] - w[(k, a.b)] for k in IDX}).dropna(how="all").reset_index()
    base = diff[diff.t == times[0]].set_index("geno")[IDX]
    chg = diff.copy()
    chg[IDX] = diff[IDX].values - base.reindex(diff.geno).values
    rows = []
    for fam, tab in (("level", diff), ("change_from_0", chg)):
        for k in IDX:
            for t in times:
                if fam == "change_from_0" and t == times[0]:
                    continue
                x = tab[(tab.group == "REN1+") & (tab.t == t)][k].dropna()
                p = wilcoxon(x).pvalue if len(x) >= 6 and (x != 0).any() else np.nan
                rec = dict(family=fam, index=k, dpi=t, n_pairs=len(x), median_diff=x.median(),
                           frac_258_higher=(x > 0).mean(), p=p)
                for g in ("REN1-", "TS"):
                    rec[f"{g}_diffs"] = ";".join(f"{v:.4g}" for v in tab[(tab.group == g) & (tab.t == t)][k].dropna())
                rows.append(rec)
    r = pd.DataFrame(rows)
    r["p_holm"] = r.groupby("family").p.transform(holm)
    r.to_csv(out / "paired_isolate.csv", index=False)
    diff.to_csv(out / "paired_isolate_diffs.csv", index=False)

    fig, axs = plt.subplots(2, 5, figsize=(17, 6.5))
    for ax, k in zip(axs.flat, IDX):
        for g, c, mk in (("REN1+", "C0", "o"), ("REN1-", "C3", "s"), ("TS", "k", "D")):
            sub = chg[chg.group == g]
            if g == "REN1+":
                for _, gg in sub.groupby("geno"):
                    ax.plot(gg.t, gg[k], color=c, alpha=.15, lw=.7)
                m = sub.groupby("t")[k]
                ax.fill_between(times, m.quantile(.25).reindex(times), m.quantile(.75).reindex(times), color=c, alpha=.2)
                ax.plot(times, m.median().reindex(times), color=c, lw=2, marker=mk, label="REN1+ median (IQR)")
            else:
                for i, (_, gg) in enumerate(sub.groupby("geno")):
                    ax.plot(gg.t, gg[k], color=c, lw=1.2, marker=mk, ms=4, label=g if i == 0 else None)
        for t in times[1:]:
            q = r[(r.family == "change_from_0") & (r["index"] == k) & (r.dpi == t)].p_holm
            if len(q) and q.iloc[0] < 0.05:
                ax.text(t, ax.get_ylim()[1], "*", ha="center", va="top", fontsize=14)
        ax.axhline(0, color="grey", lw=.6); ax.set_title(k); ax.set_xticks(times)
    axs.flat[0].legend(fontsize=7)
    fig.supxlabel("dpi"); fig.supylabel(f"({a.a} - {a.b}) on the same leaf, change from {times[0]:g} dpi")
    fig.suptitle(f"Paired isolate contrast: {a.a} minus {a.b} per genotype (* Holm p < 0.05, REN1+ Wilcoxon)")
    fig.tight_layout(); fig.savefig(out / "paired_isolate.png", dpi=130)
    pd.set_option("display.width", 250)
    print(r[r.p_holm < 0.1].drop(columns=["REN1-_diffs", "TS_diffs"]).round(4).to_string(index=False) or "no Holm p < 0.1")
    print(r[r.family == "change_from_0"].pivot(index="index", columns="dpi", values="median_diff").round(4))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("indices"); p.add_argument("outdir")
    p.add_argument("--a", default="258"); p.add_argument("--b", default="G19")
    main(p.parse_args())
