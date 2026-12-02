"""Exp5 second pass (no Blackbird needed): is the isolate effect real or scan order, when does it start, where in the spectrum.

A  baseline: isolate effect at 0 dpi per accession x index (expected null; non-null = position / scan-order effect)
B  scan order: (1) drift inside each isolate block (change residual vs scan position), (2) tail scans: Olmo / Sochal disks
   of isolates 258/281/288/300 that were scanned at the END of the tray (ids > 280, next to the G19 block) vs their
   main-block sisters of the same accession x isolate
C  onset: number of index x accession isolate tests at q<0.05 for the change to each time point
D  change spectra (last - 0 dpi), leaf-centred within accession: one line per isolate
E  classification from the change spectra with leaf-grouped CV (+ permutation p): G19 vs Israeli, IL vs B
Usage: exp5_second_pass.py SPECTRA_MEAN.csv INDICES.csv DATA_ROOT OUTDIR
"""
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

from design import TIMES

warnings.filterwarnings("ignore")
IDX = ["NDVI", "PRI", "PSRI", "ARI", "CIgreen", "CRI1", "CRI2", "L*", "a*", "b*"]
ISO = ["258", "281", "287", "288", "300", "301", "G19"]
LIN = {"258": "IL", "281": "IL", "287": "IL", "288": "B", "300": "B", "301": "?", "G19": "NY"}
COL = {"258": "#c0392b", "281": "#e67e22", "287": "#d4ac0d", "288": "#2a78d6", "300": "#4bb5c9", "301": "#7a7a7a", "G19": "#1baf7a"}
sp_csv, ix_csv, root, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)
rep = open(out / "second_pass.txt", "w")


def P(*a):
    s = " ".join(str(x) for x in a); print(s); rep.write(s + "\n")


d = pd.read_csv(ix_csv, dtype={"cond": str})
d["leaf"] = d.group + "_" + d.rep.astype(float).astype(int).astype(str)
d["t"] = d.dpi.str.extract(r"([\d.]+)").astype(float)
acc = sorted(d.group.unique())
LAST = TIMES[-1]


def lrt(s, y):
    s = s[["leaf", "cond", y]].rename(columns={y: "y"}).dropna()
    try:
        m1 = smf.mixedlm("y ~ C(cond)", s, groups=s.leaf).fit(reml=False)
        m0 = smf.mixedlm("y ~ 1", s, groups=s.leaf).fit(reml=False)
        return stats.chi2.sf(2 * (m1.llf - m0.llf), s.cond.nunique() - 1)
    except Exception:
        return np.nan


def n_sig(frame):
    r = pd.DataFrame([dict(index=ix, accession=g, p=lrt(frame[frame.group == g], ix)) for ix in IDX for g in acc])
    ok = r.p.notna(); r.loc[ok, "q"] = multipletests(r.p[ok], method="fdr_bh")[1]
    return r


# ---- A baseline
A = n_sig(d[d.dpi == TIMES[0]])
A.sort_values("p").to_csv(out / "A_baseline_isolate_effect_0dpi.csv", index=False)
P(f"A. Isolate effect already at {TIMES[0]} (before any infection could show): {int((A.q < 0.05).sum())} of {len(A)} tests at q<0.05")
P(A.sort_values("p").head(8).round(4).to_string(index=False))

# ---- change from own 0 dpi
base = d[d.dpi == TIMES[0]].set_index("id")[IDX]
ch = d[d.id.isin(base.index)].copy()
ch[IDX] = ch[IDX].values - base.loc[ch.id, IDX].values

# ---- scan times from HyperBird's per-sample metadata (processed right after each scan)
rows = []
for f in d.folder.unique():
    for p in (root / Path(f).parent / "processed").glob("*/metadata.json"):
        try:
            m = json.loads(p.read_text()); rows.append(dict(folder=f, name=m["base_name"], utc=m["processed_utc"]))
        except Exception:
            pass
st = pd.DataFrame(rows); st["utc"] = pd.to_datetime(st.utc)
st["min"] = (st.utc - st.groupby("folder").utc.transform("min")).dt.total_seconds() / 60
st.to_csv(out / "scan_times.csv", index=False)
P("\nScan session length per time point (minutes, from HyperBird processing stamps):",
  st.groupby("folder")["min"].max().round(0).rename(lambda f: f.split("_")[-1].split("/")[0]).to_dict())
ch = ch.merge(st[["folder", "name", "min"]], on=["folder", "name"], how="left")

# ---- B1 drift inside isolate blocks (main block only: id <= 280), residual from accession x isolate mean
L = ch[ch.dpi == LAST].copy()
main = L[L.id <= 280].copy()
main["blockpos"] = main.id - main.groupby("cond").id.transform("min")
P(f"\nB1. Drift within an isolate block (0->{LAST} change, residual from accession x isolate mean, vs position in block 0-39)")
for ix in IDX:
    r = main[ix] - main.groupby(["group", "cond"])[ix].transform("mean")
    ok = r.notna(); rho, pv = stats.spearmanr(main.blockpos[ok], r[ok])
    P(f"   {ix:8s} Spearman rho={rho:+.2f} p={pv:.3g}")
P("   (accessions are scanned in a fixed order inside each block, so this is position AND accession-specific residual; a null here does not exclude a block-level effect)")

# ---- B2 tail scans
P(f"\nB2. Tail scans (id>280, scanned at the end near the G19 block) vs main-block sisters, same accession x isolate, 0->{LAST} change")
tl = L[L.group.isin(["OlmoO35-11", "SochalKaraKash"]) & L.cond.isin(["258", "281", "288", "300"])].copy()
tl["is_tail"] = tl.id > 280
res = []
for ix in IDX:
    cen = tl[ix] - tl.groupby(["group", "cond"])[ix].transform("mean")
    a_, b_ = cen[tl.is_tail].dropna(), cen[~tl.is_tail].dropna()
    u, pv = stats.mannwhitneyu(a_, b_)
    g19 = L[L.cond == "G19"][ix].mean() - L[L.cond != "G19"][ix].mean()
    res.append(dict(index=ix, n_tail=len(a_), n_main=len(b_), tail_minus_main=a_.mean() - b_.mean(), p=pv, G19_minus_others=g19))
B2 = pd.DataFrame(res); B2.to_csv(out / "B2_tail_vs_main.csv", index=False)
P(B2.round(4).to_string(index=False))
P("   If tail_minus_main has the same sign and size as G19_minus_others, the 'G19 effect' is scan order, not the isolate.")

# G19 vs Israeli, per accession, per time (leaf-paired)
P("\nG19 minus mean of the Israeli isolates on the same leaf (paired over leaves), CIgreen / NDVI / L*:")
for ix in ("CIgreen", "NDVI", "L*"):
    for tp in TIMES[1:]:
        s = ch[ch.dpi == tp].assign(k=lambda x: np.where(x.cond == "G19", "G19", "IL_B"))
        w = s.pivot_table(index=["group", "leaf"], columns="k", values=ix).dropna()
        if not {"G19", "IL_B"} <= set(w.columns) or len(w) < 3:  # e.g. 1 dpi: G19 block not scanned
            P(f"   {ix:8s} {tp}: too few leaves with both G19 and Israeli disks (n={len(w)}), skipped"); continue
        df_ = w.G19 - w.IL_B; t_, p_ = stats.ttest_1samp(df_, 0)
        P(f"   {ix:8s} {tp}: diff {df_.mean():+.4f} (n={len(df_)} leaves, p={p_:.2g}); per accession "
          + "  ".join(f"{g[:5]} {v:+.3f}" for g, v in df_.groupby('group').mean().items()))

# ---- C onset
P("\nC. Isolate tests at q<0.05 (of 50) for the change from 0 dpi to each time point:")
for tp in TIMES[1:]:
    r = n_sig(ch[ch.dpi == tp]); r.to_csv(out / f"C_isolate_effect_{tp.replace(' ', '')}.csv", index=False)
    top = r.sort_values("p").head(3)
    P(f"   {tp}: {int((r.q < 0.05).sum())}   strongest: " + "; ".join(f"{a_} {i} q={q:.3f}" for i, a_, q in zip(top["index"], top.accession, top.q)))

# ---- D change spectra
sp = pd.read_csv(sp_csv, dtype={"cond": str})
wl = sp.columns[5:].astype(float).values
key = d[["folder", "name", "id", "group", "cond", "leaf", "dpi"]]
S = key.merge(sp.drop(columns=["group", "cond", "rep"]), on=["folder", "name"])
X0 = S[S.dpi == TIMES[0]].set_index("id").iloc[:, 6:]
X1 = S[S.dpi == LAST].set_index("id")
ids = X1.index.intersection(X0.index)
meta = X1.loc[ids, ["group", "cond", "leaf"]].reset_index()
D = X1.loc[ids].iloc[:, 6:].values.astype(float) - X0.loc[ids].values.astype(float)
Dc = D - pd.DataFrame(D).groupby(meta.leaf.values).transform("mean").values  # leaf-centred: isolate deviation on the same leaf
fig, axs = plt.subplots(1, len(acc) + 1, figsize=(3.3 * (len(acc) + 1), 3.3), sharey=True)
for ax, g in zip(axs, ["all accessions"] + acc):
    for iso in ISO:
        m = (meta.cond == iso) & ((meta.group == g) | (g == "all accessions"))
        if m.sum() >= 3:
            mu, se = Dc[m.values].mean(0), Dc[m.values].std(0) / np.sqrt(m.sum())
            ax.plot(wl, mu, color=COL[iso], lw=1.2, label=f"{iso} ({LIN[iso]})"); ax.fill_between(wl, mu - se, mu + se, color=COL[iso], alpha=0.15, lw=0)
    ax.axhline(0, color="k", lw=0.5); ax.set_title(g, fontsize=10); ax.set_xlabel("wavelength (nm)")
axs[0].set_ylabel(f"reflectance change 0→{LAST},\nisolate minus leaf mean (± SE)"); axs[0].legend(fontsize=6, frameon=False)
fig.tight_layout(); fig.savefig(out / "D_change_spectra_by_isolate.png", dpi=130); plt.close(fig)

# ---- E classification, leaf-grouped CV
def cv_acc(X, y, groups, n_perm=200, seed=0):
    clf = make_pipeline(StandardScaler(), PCA(min(10, len(y) // 4)), LogisticRegression(class_weight="balanced", max_iter=2000))
    k = min(5, len(np.unique(groups)))
    f = lambda yy: balanced_accuracy_score(yy, cross_val_predict(clf, X, yy, groups=groups, cv=GroupKFold(k)))
    obs = f(y); rng = np.random.default_rng(seed)
    # permute labels within leaf (the design: each leaf carries several isolates)
    null = []
    for _ in range(n_perm):
        yp = y.copy()
        for gname in np.unique(groups):
            i = np.where(groups == gname)[0]; yp[i] = rng.permutation(yp[i])
        null.append(f(yp))
    return obs, (np.sum(np.array(null) >= obs) + 1) / (n_perm + 1)

P(f"\nE. Classification from 0->{LAST} change spectra (leaf-centred; PCA10 + logistic; CV folds = whole leaves; permutation within leaf)")
tasks = {"G19 vs Israeli": lambda c: np.where(c == "G19", 1, np.where(c.isin(["258", "281", "287", "288", "300", "301"]), 0, -1)),
         "IL vs B lineage": lambda c: np.where(c.isin(["258", "281", "287"]), 1, np.where(c.isin(["288", "300"]), 0, -1))}
E = []
for tname, lab in tasks.items():
    y_all = lab(meta.cond)
    for g in ["all"] + acc:
        m = (y_all >= 0) & ((meta.group == g).values | (g == "all"))
        if m.sum() < 20 or len(set(y_all[m])) < 2:
            continue
        a_, p_ = cv_acc(Dc[m], y_all[m].copy(), meta.leaf.values[m], n_perm=200 if g == "all" else 100)
        E.append(dict(task=tname, accession=g, n=int(m.sum()), balanced_acc=a_, perm_p=p_))
        P(f"   {tname:16s} {g:15s} n={int(m.sum()):3d}  balanced accuracy {a_:.2f}  permutation p={p_:.3f}")
pd.DataFrame(E).to_csv(out / "E_classification.csv", index=False)
rep.close()
