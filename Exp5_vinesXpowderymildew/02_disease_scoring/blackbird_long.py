"""Blackbird workbooks (Hyphal2019Net2, SporeNet3) -> one long table (sample, kind, dpi, date, pct, inf, clr, all, id, group, rep, cond).
Usage: blackbird_long.py HYPHAL.xlsx SPORE.xlsx OUT.csv"""
import re, sys
import pandas as pd

rows = []
for kind, f in (("hyphae", sys.argv[1]), ("spores", sys.argv[2])):
    x = pd.read_excel(f, header=None)
    heads = [(c, str(x.iat[0, c])) for c in range(1, x.shape[1]) if isinstance(x.iat[0, c], str) and "dpi" in x.iat[0, c]]
    for r in range(2, len(x)):
        s = x.iat[r, 0]
        m = re.match(r"^(\d+)-([^_]+)_(\d+)_([^_]+)$", str(s).strip())
        if not m:
            continue
        for c, h in heads:
            date, dpi = h.rsplit("_", 1)
            v = pd.to_numeric(x.iloc[r, c:c + 4], errors="coerce")
            if v.iloc[1:].isna().all():
                continue
            rows.append(dict(sample=s, kind=kind, dpi=int(dpi.replace("dpi", "")), date=date, pct=v.iloc[0], inf=v.iloc[1],
                             clr=v.iloc[2], all=v.iloc[3], id=int(m[1]), group=m[2], rep=int(m[3]), cond=m[4]))
d = pd.DataFrame(rows)
d.to_csv(sys.argv[3], index=False)
print(len(d), "rows;", d.id.nunique(), "disks")
print(d.pivot_table(index="kind", columns="dpi", values="id", aggfunc="nunique").to_string())
