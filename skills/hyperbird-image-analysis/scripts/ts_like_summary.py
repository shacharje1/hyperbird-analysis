"""Sort disks by whether they trend like the reference line (default Thompson Seedless) over time, per index.
Reads per_index_sides.py output (per_index_summary.csv, per_index_trends.csv) and, if present, the spectral-shape
axis-1 trend from continuum_sides.py. The reference line's direction per index = sign of (late - early percentile),
mean of its disks. A disk's index trend counts as "TS-way" if it has the same sign, "opposite" otherwise.
Categories: like TS (>=1 TS-way, 0 opposite), opposite (>=1 opposite, 0 TS-way), mixed, no clear trend;
"strong" = 3 or more indices.
Usage: ts_like_summary.py RUN_DIR   (expects RUN_DIR/per_index, RUN_DIR/sides, RUN_DIR/indices.csv)
"""
import sys
from pathlib import Path

import pandas as pd

run = Path(sys.argv[1])
S = pd.read_csv(run / "per_index/per_index_summary.csv").set_index("index")
T = pd.read_csv(run / "per_index/per_index_trends.csv", index_col=0)
early = [c for c in S.columns if c.endswith("early pct")]; late = [c for c in S.columns if c.endswith("late pct")]
ts_dir = {ix: (1 if S.loc[ix, late].sum() - S.loc[ix, early].sum() > 0 else -1) for ix in S.index}
shp = run / "sides/sides_spectral_shape_axis1.csv"
sh = pd.read_csv(shp, index_col=0) if shp.exists() else pd.DataFrame(columns=["trend"])
ind = pd.read_csv(run / "indices.csv")
ind["disk"] = ind["name"].str.split("_", n=1).str[1].str.replace("sKarad_", "", regex=False)
disks = sorted(d for d in ind.disk.unique() if "ThompsonSeedless" not in d)
ntp = ind.groupby("disk").size()
rows = []
for d in disks:
    r = T.loc[d] if d in T.index else pd.Series(dtype=object)
    same = [ix for ix in T.columns if isinstance(r.get(ix), str) and ((r[ix] == "up") == (ts_dir[ix] > 0))]
    opp = [ix for ix in T.columns if isinstance(r.get(ix), str) and ((r[ix] == "up") != (ts_dir[ix] > 0))]
    tr = sh.trend.get(d, "") if d in sh.index else ""
    spec = {"toward TS side": "toward", "away from TS side": "away"}.get(tr if isinstance(tr, str) else "", "")
    cat = ("like TS" if same and not opp else "opposite" if opp and not same else "mixed" if same and opp else "no clear trend")
    strength = "strong" if max(len(same), len(opp)) >= 3 and cat in ("like TS", "opposite") else ""
    rows.append(dict(disk=d, category=cat, strength=strength, n_ts_way=len(same), ts_way=", ".join(same),
                     n_opposite=len(opp), opposite=", ".join(opp), spectral_axis1=spec, n_timepoints=int(ntp.get(d, 0))))
D = pd.DataFrame(rows)
D.to_csv(run / "per_index/ts_like_vs_opposite.csv", index=False)
pd.Series({k: ("up" if v > 0 else "down") for k, v in ts_dir.items()}).to_csv(run / "per_index/ts_direction.csv", header=["TS direction"])
print(D.category.value_counts().to_dict(), "| strong:", D[D.strength == "strong"].groupby("category").disk.apply(list).to_dict())
