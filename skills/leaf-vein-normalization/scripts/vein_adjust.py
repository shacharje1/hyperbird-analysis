"""Does a spectral difference stay after normalising for leaf veins?

One table with one row per disk: the outcome (class 0/1, or a continuous severity), the spectral features to test
(one column each; levels on a day or changes between days), the vein traits, the strata the comparison is made
within (isolate, accession ...) and the cluster unit for the standard errors (leaf or vine).

For each feature, without and with the vein traits:
  d_plain / d_veins      OLS  z(feature) ~ outcome + strata [+ z(vein traits)], SE clustered by --cluster
                         (outcome 0/1: the class gap in SD of the feature; continuous: slope per SD of outcome)
  rho_plain              Spearman of feature and outcome after removing strata means
  rho_partial            Spearman after removing strata AND vein traits from BOTH feature and outcome
  r2_veins               share of feature variance the vein traits add over the strata
BH q values per column of p values. A feature whose effect stays with the veins in the model is not explained by
vein visibility; one that disappears is.

Usage
  vein_adjust.py TABLE.csv OUT --outcome COL --features A,B,C | --feature-regex RE
                 [--veins vein_len] [--strata iso,accession] [--cluster leaf]
Out: vein_adjust.csv, and a printed summary (tests, significant without / with veins, slope of d_veins on d_plain).
"""
import argparse, re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

p = argparse.ArgumentParser()
p.add_argument("table"); p.add_argument("out"); p.add_argument("--outcome", required=True)
p.add_argument("--features"); p.add_argument("--feature-regex")
p.add_argument("--veins", default="vein_len"); p.add_argument("--strata", default=""); p.add_argument("--cluster")
a = p.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
D = pd.read_csv(a.table)
V = a.veins.split(","); S = [s for s in a.strata.split(",") if s]
feats = a.features.split(",") if a.features else [c for c in D.columns if re.search(a.feature_regex, c)]
miss = [c for c in [a.outcome] + V + S + feats + ([a.cluster] if a.cluster else []) if c not in D.columns]
if miss: raise SystemExit(f"columns missing from the table: {miss}")
D = D.dropna(subset=[a.outcome] + V + S).reset_index(drop=True)
print(f"disks with outcome, strata and vein traits: {len(D)}")
Z = lambda x: (x - x.mean()) / x.std()
D["_y"] = D[a.outcome].astype(float)
for v in V: D["_v_" + v] = Z(D[v].astype(float))
for s in S: D["_s_" + s] = D[s].astype(str)
strata = " + ".join(f"C(_s_{s})" for s in S); veins = " + ".join("_v_" + v for v in V)
rhs0 = " + ".join(x for x in ["_y", strata] if x); rhs1 = rhs0 + " + " + veins


def resid(col, rhs, d):
    return smf.ols(f"{col} ~ {rhs}", d).fit().resid if rhs else d[col] - d[col].mean()


def bh(pv):
    pv = np.asarray(pv, float); q = np.full_like(pv, np.nan); ok = np.isfinite(pv)
    if ok.sum():
        pp = pv[ok]; o = np.argsort(pp); r = pp[o] * ok.sum() / np.arange(1, ok.sum() + 1)
        q[np.where(ok)[0][o]] = np.minimum.accumulate(r[::-1])[::-1].clip(max=1)
    return q


rows = []
for f in feats:
    d = D.dropna(subset=[f]).copy()
    if len(d) < 12 or d[f].std() == 0: continue
    d["_f"] = Z(d[f].astype(float))
    kw = dict(cov_type="cluster", cov_kwds={"groups": pd.factorize(d[a.cluster])[0]}) if a.cluster else {}
    try:
        m0 = smf.ols(f"_f ~ {rhs0}", d).fit(**kw); m1 = smf.ols(f"_f ~ {rhs1}", d).fit(**kw)
    except Exception as ex:
        print("skipped", f, ex); continue
    sv = " + ".join(x for x in [strata, veins] if x)
    r2s = smf.ols(f"_f ~ {strata}", d).fit().rsquared if strata else 0.0
    rp = stats.spearmanr(resid("_f", strata, d), resid("_y", strata, d))
    rq = stats.spearmanr(resid("_f", sv, d), resid("_y", sv, d))
    rows.append(dict(feature=f, n=len(d), d_plain=m0.params["_y"], p_plain=m0.pvalues["_y"], d_veins=m1.params["_y"], p_veins=m1.pvalues["_y"],
                     rho_plain=rp[0], p_rho_plain=rp[1], rho_partial=rq[0], p_rho_partial=rq[1],
                     r2_veins=smf.ols(f"_f ~ {sv}", d).fit().rsquared - r2s))
R = pd.DataFrame(rows)
for c in ("p_plain", "p_veins", "p_rho_plain", "p_rho_partial"): R[c.replace("p_", "q_", 1)] = bh(R[c])
R.to_csv(out / "vein_adjust.csv", index=False)
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 60)
print(R.sort_values("p_plain").head(40).round(3).to_string(index=False))
print(f"\nfeatures tested {len(R)}; q < 0.05 without veins {int((R.q_plain < .05).sum())}, with veins {int((R.q_veins < .05).sum())}; "
      f"partial Spearman q < 0.05: {int((R.q_rho_plain < .05).sum())} -> {int((R.q_rho_partial < .05).sum())}")
if len(R) > 2:
    print(f"slope of d_veins on d_plain {np.polyfit(R.d_plain, R.d_veins, 1)[0]:.2f} (1 = veins change nothing); "
          f"median share of feature variance added by veins {R.r2_veins.median():.2f}")
