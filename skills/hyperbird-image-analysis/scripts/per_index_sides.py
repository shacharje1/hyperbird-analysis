"""Each index on its own as a continuum: persistence, sides of the middle, fan-out, trends, and where the excluded line sits.
Natural direction of every index (higher = higher value); no combining, no flipping.
Position of a disk on a day = index value minus that day's panel median (excluded line not in the panel).
  persistence  Spearman r of positions 0.5 dpi -> 1, 2, 3 dpi
  sides        mean position over the early window vs 0 using the pooled day-to-day SD; BH-FDR over disks;
               "above (firm)", "below (firm)", "too close to call"
  fan-out      SD of positions per day; ratio last/first with bootstrap 95% CI
  trends       Kendall tau of position vs time per disk (>=4 time points), BH-FDR over disks, q<0.1
  excluded     percentile of the excluded line's mean position among the panel, early and late windows
Usage: per_index_sides.py INDICES.csv OUTDIR [--exclude ThompsonSeedless] [--early 0.5,3] [--late 6,10]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm, kendalltau, spearmanr

IDX = ["NDVI", "PRI", "PSRI", "ARI", "CIgreen", "CRI1", "CRI2", "L*", "a*", "b*"]


def bh(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p)
    q = p[o] * m / np.arange(1, m + 1); q = np.minimum.accumulate(q[::-1])[::-1]
    r = np.empty(m); r[o] = np.clip(q, 0, 1); return r


def window_stats(W, lo, hi):
    cols = [c for c in W.columns if lo <= c <= hi]; sub = W[cols]
    n_ = sub.notna().sum(axis=1); m = sub.mean(axis=1)
    resid = sub.sub(m, axis=0)
    sd = np.sqrt((resid ** 2).sum().sum() / max((n_ - 1).clip(lower=0).sum(), 1))
    se = sd / np.sqrt(n_); z = m / se; p = 2 * norm.sf(np.abs(z)); ok = n_ >= 2
    q = pd.Series(np.nan, index=sub.index); q[ok] = bh(p[ok])
    side = np.where(~ok, "no data", np.where(q < 0.05, np.where(m > 0, "above (firm)", "below (firm)"), "too close to call"))
    return pd.DataFrame(dict(mean=m, z=z, q=q, side=side)), sd


def main(a):
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    e0, e1 = [float(x) for x in a.early.split(",")]; l0, l1 = [float(x) for x in a.late.split(",")]
    d = pd.read_csv(a.indices)
    d["disk"] = d["name"].str.split("_", n=1).str[1].str.replace("sKarad_", "", regex=False)
    d["t"] = d["dpi"].str.extract(r"([\d.]+)")[0].astype(float); d["x"] = d.disk.str.contains(a.exclude)
    times = sorted(d.t.unique())
    rng = np.random.default_rng(0)
    summary, sides_all, z_all, trend_all = [], {}, {}, {}
    fig, axs = plt.subplots(2, 5, figsize=(22, 8.5)); axs = axs.ravel()
    for k, ix in enumerate(IDX):
        med = d[~d.x].groupby("t")[ix].median()
        d["pos"] = d[ix] - d.t.map(med)
        W = d[~d.x].pivot_table(index="disk", columns="t", values="pos")
        X = d[d.x].pivot_table(index="disk", columns="t", values="pos")
        E, sd_e = window_stats(W, e0, e1); L, sd_l = window_stats(W, l0, l1)
        sides_all[ix] = E.side; z_all[ix] = E.z
        rec = dict(index=ix)
        for tt in [x for x in times if e0 < x <= e1]:
            c = W[[e0, tt]].dropna(); rec[f"r 0.5->{tt:g}"] = round(spearmanr(c[e0], c[tt])[0], 2)
        vc = E.side.value_counts()
        rec.update({"above": int(vc.get("above (firm)", 0)), "close": int(vc.get("too close to call", 0)), "below": int(vc.get("below (firm)", 0))})
        v0, v1 = W[times[0]].dropna().to_numpy(), W[times[-1]].dropna().to_numpy()
        ratio = np.std(v1) / np.std(v0)
        bs = [np.std(rng.choice(v1, len(v1))) / np.std(rng.choice(v0, len(v0))) for _ in range(2000)]
        rec["spread 10/0.5"] = round(ratio, 2); rec["spread CI"] = f"{np.percentile(bs, 2.5):.2f}-{np.percentile(bs, 97.5):.2f}"
        tr = []
        for dk, row in W.iterrows():
            v = row.dropna()
            if len(v) >= 4:
                tau, p = kendalltau(v.index, v.values); tr.append((dk, tau, p))
        T = pd.DataFrame(tr, columns=["disk", "tau", "p"]).set_index("disk"); T["q"] = bh(T.p.to_numpy())
        up = T[(T.q < 0.1) & (T.tau > 0)].index.tolist(); dn = T[(T.q < 0.1) & (T.tau < 0)].index.tolist()
        trend_all[ix] = pd.Series({**{u: "up" for u in up}, **{x: "down" for x in dn}})
        rec["trend up"] = len(up); rec["trend down"] = len(dn)
        for dk in X.index:
            tag = dk.replace("ThompsonSeedless", "TS")
            for lab, (lo, hi), ref in (("early", (e0, e1), E), ("late", (l0, l1), L)):
                v = X.loc[dk, [c for c in X.columns if lo <= c <= hi]].dropna()
                rec[f"{tag} {lab} pct"] = round(100 * np.mean(ref["mean"].dropna() < v.mean())) if len(v) else np.nan
        summary.append(rec)
        ax = axs[k]
        col = {"above (firm)": "#e8417f", "below (firm)": "#2a78d6", "too close to call": "0.65", "no data": "0.88"}
        for dk, row in W.iterrows():
            v = row.dropna(); ax.plot(v.index, v.values, color=col[E.side.get(dk, "no data")], alpha=.5, lw=.9)
        for dk in X.index:
            v = X.loc[dk].dropna(); ax.plot(v.index, v.values, "k--", marker="D", ms=3.5, lw=1.6, label=dk.replace("ThompsonSeedless", "TS"))
        ax.axhline(0, color="k", lw=.6)
        ax.set_title(f"{ix}: above {rec['above']} / close {rec['close']} / below {rec['below']}\n"
                     f"r 0.5→3 = {rec.get('r 0.5->3', np.nan)}, spread 10/0.5 = {rec['spread 10/0.5']}", fontsize=8)
        ax.set_xlabel("dpi", fontsize=7); ax.tick_params(labelsize=6)
    axs[0].legend(fontsize=6); axs[0].set_ylabel("value minus that day's panel median", fontsize=7)
    fig.suptitle("Each index on its own: position of every disk relative to the day's panel median "
                 "(pink = firmly above, blue = firmly below, grey = too close to call, from 0.5-3 dpi; black dashed = Thompson Seedless)", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "per_index_trajectories.png", dpi=120); plt.close(fig)

    S = pd.DataFrame(summary); S.to_csv(out / "per_index_summary.csv", index=False)
    SD = pd.DataFrame(sides_all); Z = pd.DataFrame(z_all); TR = pd.DataFrame(trend_all)
    SD.to_csv(out / "per_index_sides.csv"); Z.to_csv(out / "per_index_early_z.csv"); TR.to_csv(out / "per_index_trends.csv")
    # heatmap of early z per disk x index (cluster-free ordering: by mean z over indices)
    order = Z.mean(axis=1).sort_values(ascending=False).index
    Zc = Z.loc[order].clip(-8, 8)
    fig, ax = plt.subplots(figsize=(8, 0.2 * len(Zc) + 2))
    im = ax.imshow(Zc.to_numpy(float), aspect="auto", cmap="RdBu_r", vmin=-8, vmax=8)
    for i, dk in enumerate(Zc.index):
        for j, ix in enumerate(IDX):
            s = SD.loc[dk, ix]; tr = TR.loc[dk, ix] if dk in TR.index and ix in TR.columns else np.nan
            mark = ("" if s == "too close to call" or s == "no data" else "●") + ({"up": "↑", "down": "↓"}.get(tr, "") if isinstance(tr, str) else "")
            if mark:
                ax.text(j, i, mark, ha="center", va="center", fontsize=5.5, color="k")
    ax.set_xticks(range(len(IDX)), IDX, fontsize=8); ax.set_yticks(range(len(Zc)), Zc.index, fontsize=6)
    fig.colorbar(im, ax=ax, shrink=.4, label="early (0.5-3 dpi) position, z")
    ax.set_title("Each disk on each index, 0.5-3 dpi (● = firmly above/below the middle, FDR<5%; ↑↓ = trend over 0.5-10 dpi)", fontsize=8)
    fig.tight_layout(); fig.savefig(out / "per_index_heatmap.png", dpi=140); plt.close(fig)
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
    print(S.to_string(index=False))
    print("\ntrending disks per index:")
    for ix in IDX:
        s = TR[ix].dropna() if ix in TR else pd.Series(dtype=str)
        print(f"  {ix:8s} up: {', '.join(s[s == 'up'].index) or '-'}  |  down: {', '.join(s[s == 'down'].index) or '-'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("indices"); p.add_argument("outdir")
    p.add_argument("--exclude", default="ThompsonSeedless"); p.add_argument("--early", default="0.5,3"); p.add_argument("--late", default="6,10")
    main(p.parse_args())
