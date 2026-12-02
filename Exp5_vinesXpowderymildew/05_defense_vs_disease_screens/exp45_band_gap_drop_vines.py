"""Band gap (defended/no-spore minus diseased/sporulating) per day, with chosen vines left out of Exp5 (and of Exp4 for reference).
Same classes, bands and same-leaf method as exp45_band_gap_by_day.py / _spores.py. Usage: exp45_band_gap_drop_vines.py OUT"""
import sys, itertools
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
SA = Path("/path/to/analysis")
EXP = {"Exp4": SA / "Exp4_analysis/exp4_pipeline/results", "Exp5": SA / "Exp5_analysis/exp5_pipeline" / os.environ.get("EXP5_RESULTS", "results")}
T = ["0 dpi", "1 dpi", "2 dpi", "3 dpi", "6 dpi"]; TN = np.array([0, 1, 2, 3, 6.])
BANDS = {"blue": (450, 490), "green": (545, 555), "red": (660, 680), "red edge": (700, 740), "NIR": (760, 880)}
VINES = ["Karadzhandal", "LateVavilov", "OlmoO35-11", "SochalKaraKash"]
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
D = {}
for e, r in EXP.items():
    m = pd.read_csv(r / "blackbird/disk_measures.csv", dtype={"cond": str}).set_index("id")
    d = pd.read_csv(r / "pixel/indices.csv", dtype={"cond": str}); d = d[d.id.isin(m.index)].drop_duplicates(["id", "dpi"])
    sp = pd.read_csv(r / "pixel/spectra_mean.csv"); wl = sp.columns[5:].astype(float).values
    S = d[["folder", "name", "id", "dpi"]].merge(sp.drop(columns=["group", "cond", "rep"]), on=["folder", "name"])
    B = {}
    for bn, (lo, hi) in BANDS.items():
        k = np.where((wl >= lo) & (wl <= hi))[0] + 4
        B[bn] = pd.DataFrame({t: pd.Series(S[S.dpi == t].iloc[:, k].values.astype(float).mean(1), index=S[S.dpi == t].id.values) for t in T}).dropna()
    m = m.loc[m.index.intersection(B["NIR"].index)]; m = m[m.group != "Chardonnay"]
    m["hyphae"] = np.where(m.hyphae_10dpi >= 50, "hi", np.where(m.hyphae_10dpi < 25, "lo", "mid"))
    m["spores"] = np.where(m.spores_10dpi >= 10, "hi", np.where(m.spores_10dpi < 1, "lo", "mid"))
    D[e] = (m, B)
rows = []
def run(e, drop, split):
    m, B = D[e]; m = m[~m.group.isin(drop) & (m[split] != "mid")]
    lc = m.groupby("leaf")[split].nunique(); both = lc.index[lc == 2]
    for bn in BANDS:
        X = B[bn].loc[m.index]; lvl = X.values.mean()
        g = X.groupby([m.leaf, m[split]]).mean().unstack(level=1).loc[both]
        diff = g.xs("lo", axis=1, level=1) - g.xs("hi", axis=1, level=1)
        allg = X[m[split] == "lo"].mean() - X[m[split] == "hi"].mean()
        sl = diff.apply(lambda r_: np.polyfit(TN, r_.values, 1)[0], axis=1)
        rows.append(dict(exp=e, split=split, dropped="+".join(drop) or "none", band=bn, n_lo=int((m[split] == "lo").sum()), n_hi=int((m[split] == "hi").sum()), leaves=len(both),
                         **{f"leaf% {t}": 100 * diff[t].mean() / lvl for t in T}, leaf_mean_pct=100 * diff.values.mean() / lvl,
                         p_gap=stats.ttest_1samp(diff.mean(1), 0).pvalue if len(both) > 2 else np.nan,
                         p_trend=stats.ttest_1samp(sl, 0).pvalue if len(both) > 2 else np.nan,
                         frac_lo_higher=(diff.mean(1) > 0).mean(), all_mean_pct=100 * allg.mean() / lvl))
for split in ("hyphae", "spores"):
    for e in EXP:
        run(e, (), split)
        for k in (1, 2):
            for drop in itertools.combinations(VINES, k): run(e, drop, split)
R = pd.DataFrame(rows); R.to_csv(out / "band_gap_drop_vines.csv", index=False)
pd.set_option("display.width", 250)
for split in ("hyphae", "spores"):
    ref = R[(R.exp == "Exp4") & (R.split == split) & (R.dropped == "none")].set_index("band").leaf_mean_pct
    print(f"\n######## split by {split}: same-leaf gap, % of band mean (mean of 5 days) [p gap]; n leaves; distance to Exp4-all = mean |diff| over bands")
    for e in EXP:
        for dr, g in R[(R.exp == e) & (R.split == split)].groupby("dropped", sort=False):
            g = g.set_index("band")
            print(f"{e} drop {dr:28s} {g.n_lo.iloc[0]:3d}/{g.n_hi.iloc[0]:3d} disks {g.leaves.iloc[0]:2d} leaves | " +
                  "  ".join(f"{b} {g.leaf_mean_pct[b]:+5.1f} [{g.p_gap[b]:.2g}]" for b in BANDS) + f" | dist {np.abs(g.leaf_mean_pct - ref).mean():.2f}")
