"""Outcome classes (e.g. defense vs disease, defined from a LATER measurement such as BlackBird hyphae at the last day):
the gap between two classes on EVERY scan day, and the change from the first scan, raw and adjusted for the first-scan level.

Why both: classes often differ already at the first scan. A "bigger drop" in one class can then be nothing more than its
higher starting value coming down (regression to the mean). The adjusted change removes that.
If design.json says first_scan = "after", the first scan is after inoculation: a first-scan gap can be a leaf property OR a
fast reaction, and the report says so.

  per day   class B minus class A on that day: all disks (difference, standardized d, Mann-Whitney), and inside the pairing
            unit (e.g. leaf: mean of B disks minus mean of A disks per unit, t-test across units)
  change    from the first time point to each later one: the same two tests on the raw change, and the class effect on the
            change after regressing out the first-scan level (OLS on all disks of the two classes)
Benjamini-Hochberg q over all tests of one kind. Disks need a scan at every time point.

  --covariates  FILE.csv:col1,col2  per-disk covariates (column id), e.g. leaf traits (vein visibility, pale area).
                ONLY for covariates measured BEFORE inoculation: design.json first_scan = "before" (traits taken from that scan),
                or --covariates-measured before (traits recorded independently of the scans). Otherwise the script stops:
                a trait measured after inoculation can already carry an inoculation effect, and regressing it out would
                remove part of the effect under test.
                Adds the class effect after regressing them out (columns cov_diff, cov_p; levels and changes), next to the plain
                one. If the effect shrinks, the classes differ in that trait and the feature mostly follows it.
  --exclude     FILE.csv  disks (column id) to leave out, e.g. disks confirmed folded: a sensitivity run.
The report ends with the flagged disks: how many, which, and whether each was kept or left out (fold_note.py).
Usage: class_gap_by_day.py INDICES.csv CLASSES.csv OUTDIR [--a defense --b disease] [--unit leaf] [--features NDVI,CIgreen,...]
                          [--covariates FILE.csv:col1,col2 [--covariates-measured before]] [--exclude FILE.csv]
  CLASSES.csv   columns: id, class and (optional) the pairing-unit column named by --unit
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from design import TIMES, FIRST_SCAN
from fold_note import flag_note

def bh(p):
    p = np.asarray(p, float); q = np.full(len(p), np.nan); ok = np.isfinite(p); n = ok.sum()
    if n:
        o = np.argsort(p[ok]); r = p[ok][o] * n / np.arange(1, n + 1); q[np.where(ok)[0][o]] = np.minimum.accumulate(r[::-1])[::-1].clip(max=1)
    return q

def main(a):
    if a.covariates and FIRST_SCAN != "before" and a.covariates_measured != "before":
        raise SystemExit(f"--covariates not used: design.json does not say the first scan was before inoculation (first_scan = '{FIRST_SCAN}'). Covariates are only regressed out when they were "
                         "measured BEFORE inoculation; after it, a trait can already carry an inoculation effect and adjusting for it would remove part of "
                         "the effect under test. If these traits were recorded before inoculation, independently of the scans, add --covariates-measured before.")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(a.indices).drop_duplicates(["id", "dpi"]); c = pd.read_csv(a.classes).drop_duplicates("id").set_index("id")
    feats = a.features.split(",") if a.features else [f for f in ["NDVI", "PRI", "PSRI", "ARI", "CIgreen", "CRI1", "CRI2", "L*", "a*", "b*"] if f in d]
    times = [t for t in TIMES if t in set(d.dpi)]; W = d.pivot(index="id", columns="dpi", values=feats)
    W = W[[all(np.isfinite(W[(feats[0], t)].get(i, np.nan)) for t in times) for i in W.index]]
    excl = set(pd.read_csv(a.exclude).id) if a.exclude else set()
    W = W[~W.index.isin(excl)]
    c = c[c["class"].isin([a.a, a.b])].reindex(W.index).dropna(subset=["class"]); COV = None
    if a.covariates:
        f_, cols = a.covariates.rsplit(":", 1); cv = pd.read_csv(f_).drop_duplicates("id").set_index("id")[cols.split(",")].reindex(c.index)
        ok = cv.notna().all(axis=1); c, cv = c[ok], cv[ok]; COV = ((cv - cv.mean()) / cv.std()).values
    W = W.loc[c.index]; isb = (c["class"] == a.b).values
    def cov_effect(v):
        X = np.column_stack([np.ones(len(v)), isb.astype(float), COV]); beta = np.linalg.lstsq(X, v, rcond=None)[0]
        s2 = ((v - X @ beta) ** 2).sum() / (len(v) - X.shape[1]); se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
        return dict(cov_diff=beta[1], cov_p=2 * stats.t.sf(abs(beta[1] / se), len(v) - X.shape[1]))
    unit = c[a.unit] if a.unit and a.unit in c else None
    rep = open(out / "class_gap_report.txt", "w")
    def P(*x):
        s = " ".join(str(v) for v in x); print(s); rep.write(s + "\n")
    P(f"{a.b} minus {a.a}: {isb.sum()} vs {(~isb).sum()} disks scanned at all of {times}" + (f"; {unit.nunique()} {a.unit} units" if unit is not None else ""))
    if FIRST_SCAN == "after":
        P("NOTE first scan is AFTER inoculation: a gap at the first time point is not a pre-inoculation difference; it can be a property of the tissue or a fast reaction.")
    def tests(v):
        x, y = v[isb], v[~isb]; sp = np.sqrt(((len(x) - 1) * x.var(ddof=1) + (len(y) - 1) * y.var(ddof=1)) / (len(x) + len(y) - 2))
        r = dict(diff=x.mean() - y.mean(), d=(x.mean() - y.mean()) / sp, p=stats.mannwhitneyu(x, y).pvalue)
        if unit is not None:
            g = pd.DataFrame(dict(v=v, u=unit.values, b=isb)).groupby(["u", "b"]).v.mean().unstack().dropna()
            if len(g) >= 3:
                df = g[True] - g[False]; r.update(unit_diff=df.mean(), unit_n=len(df), unit_pos=int((df > 0).sum()), unit_p=stats.ttest_1samp(df, 0).pvalue)
        return r
    rows = []
    for f in feats:
        v0 = W[(f, times[0])].values
        for t in times:
            rows.append(dict(feature=f, kind="level", time=t, **tests(W[(f, t)].values), **(cov_effect(W[(f, t)].values) if COV is not None else {})))
        for t in times[1:]:
            ch = W[(f, t)].values - v0; r = tests(ch)
            X = np.column_stack([np.ones(len(ch)), isb.astype(float), v0 - v0.mean()]); beta, res, *_ = np.linalg.lstsq(X, ch, rcond=None)
            s2 = ((ch - X @ beta) ** 2).sum() / (len(ch) - 3); se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
            r.update(adj_diff=beta[1], adj_p=2 * stats.t.sf(abs(beta[1] / se), len(ch) - 3))
            if COV is not None: r.update(cov_effect(ch))
            rows.append(dict(feature=f, kind="change", time=f"{times[0]} -> {t}", **r))
    R = pd.DataFrame(rows)
    for k in ("level", "change"):
        m = R.kind == k
        for pc in [x for x in ("p", "unit_p", "adj_p") if x in R]: R.loc[m, pc.replace("p", "q")] = bh(R.loc[m, pc])
    R.to_csv(out / "class_gap_by_day.csv", index=False)
    st = lambda p: "*" if p < .05 else ""
    for k in ("level", "change"):
        P(f"\n== {k}: {a.b} minus {a.a} (standardized d; * = p < 0.05 uncorrected" + ("; second line: change adjusted for the first-scan level" if k == "change" else "") + ")")
        q = R[R.kind == k]; order = list(dict.fromkeys(q.time))
        P((q.pivot(index="feature", columns="time", values="d").reindex(feats)[order].round(2).astype(str) + q.pivot(index="feature", columns="time", values="p").reindex(feats)[order].map(st)).to_string())
        if k == "change":
            P("adjusted for first-scan level (difference in the feature's own units):")
            P((q.pivot(index="feature", columns="time", values="adj_diff").reindex(feats)[order].round(4).astype(str) + q.pivot(index="feature", columns="time", values="adj_p").reindex(feats)[order].map(st)).to_string())
        if "cov_diff" in q:
            P(f"class effect after regressing out {a.covariates.rsplit(':', 1)[1]} (plain difference -> adjusted; * = p < 0.05):")
            P((q.pivot(index="feature", columns="time", values="diff").reindex(feats)[order].round(4).astype(str) + " -> " + q.pivot(index="feature", columns="time", values="cov_diff").reindex(feats)[order].round(4).astype(str) + q.pivot(index="feature", columns="time", values="cov_p").reindex(feats)[order].map(st)).to_string())
        if "unit_diff" in q:
            P(f"inside the same {a.unit} (mean difference; * = p < 0.05, n = {int(q.unit_n.max())} {a.unit} units):")
            P((q.pivot(index="feature", columns="time", values="unit_diff").reindex(feats)[order].round(4).astype(str) + q.pivot(index="feature", columns="time", values="unit_p").reindex(feats)[order].map(st)).to_string())
    P("\nBenjamini-Hochberg q is in class_gap_by_day.csv (columns q, unit_q, adj_q). Smallest q per kind: " + ", ".join(f"{k} {R[R.kind == k][[x for x in ('q', 'unit_q', 'adj_q') if x in R]].min().min():.2g}" for k in ("level", "change")))
    n = len(feats); nc = min(n, 5); nr = int(np.ceil(n / nc)); fig, ax = plt.subplots(nr, nc, figsize=(3.6 * nc, 3 * nr), squeeze=False)
    for i, f in enumerate(feats):
        x = ax[i // nc, i % nc]; q = R[(R.kind == "level") & (R.feature == f)]; col = "unit_diff" if "unit_diff" in q else "diff"
        x.plot(range(len(q)), q[col], "-o", color="#6250d6"); x.axhline(0, color="k", lw=.6); x.set_xticks(range(len(q))); x.set_xticklabels(q.time, fontsize=7); x.set_title(f, fontsize=9, loc="left")
    for i in range(n, nr * nc): ax[i // nc, i % nc].axis("off")
    fig.suptitle(f"{a.b} minus {a.a} on each scan day" + (f", inside the same {a.unit}" if unit is not None else ", all disks"), x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout(); fig.savefig(out / "class_gap_by_day.png", dpi=140)
    if a.exclude: P(f"\n--exclude {a.exclude}: {len(excl)} disks listed, {len(excl & set(d.id))} of them in the data and left out (all time points).")
    flag_note(d, used=set(c.index), left_out=excl & set(d.id), out=out, what="class_gap_by_day", why=f"--exclude {a.exclude}", P=P)

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("indices"); p.add_argument("classes"); p.add_argument("out")
    p.add_argument("--a", default="defense"); p.add_argument("--b", default="disease"); p.add_argument("--unit", default="leaf"); p.add_argument("--features"); p.add_argument("--covariates"); p.add_argument("--covariates-measured", choices=["before", "after"]); p.add_argument("--exclude")
    main(p.parse_args())
