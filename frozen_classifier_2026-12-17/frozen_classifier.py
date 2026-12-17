"""Frozen defense vs disease classifier for a NEW experiment (built 17 Dec 2026 from Exp4 + Exp5, before the new experiment exists).

  build    OUTDIR                                   fit on Exp4 + Exp5 pooled, write models.npz + manifest + expected performance
  predict  MODELDIR SPECTRA INDICES DESIGN OUTCSV [PATTERN_STATS]
                                                    score the disks of a new experiment. Needs NO outcome data.
  evaluate PRED_CSV DISK_MEASURES OUTDIR            after the 10 dpi BlackBird scores exist: AUC etc. as fixed in FROZEN_SPEC.md

Classes: BlackBird hyphae at 10 dpi, defense < 25 %, disease >= 50 %, 25-50 % not scored; Chardonnay never used.
Spectrum: disk mean reflectance, 5 nm bands 420-900 nm (96 bands), edge shrink 5 %, mask fix rule 3.
Inputs (one model per scan day each):
  level      spectrum of the day
  change     spectrum of the day minus the 0 dpi scan
  group      spectrum of the day minus the mean of the disk's accession x isolate group
  changepat  change + every within-disk pattern statistic (133 columns, day minus 0 dpi), blocks scaled as in cross_exp_classifier_patterns.py
Experiment centring (level, change, changepat): every feature has the mean of its OWN experiment and day removed, computed over all
  non-Chardonnay disks (no outcome needed). This takes out a constant offset between experiments; it does not change an AUC.
Model: PLS regression on the 0/1 class, centring only, stored as a plain linear rule (weights + constant + threshold).
Number of components: one number per input, the one with the highest leave-one-experiment-out AUC (mean of days and both directions);
  ties within 0.001 go to the smaller number.

File formats for predict (same as the Exp4 / Exp5 pipeline):
  SPECTRA  spectra_mean.csv of hyperbird-image-analysis (columns folder, name, ..., wavelengths from column 6)
  INDICES  indices.csv (folder, name, id, dpi as '0 dpi', '1 dpi', ...)
  DESIGN   csv with id, group (accession), cond (isolate)   [disk_measures.csv has these, but any table with the 3 columns works]
  PATTERN_STATS  stats/pattern_stats.csv of leaf-disk-pattern-analysis (num = disk id, day)
"""
import sys, json, hashlib, warnings, datetime
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
SA = Path("/path/to/analysis"); DAYS = ["0 dpi", "1 dpi", "2 dpi", "3 dpi", "6 dpi"]; GRID = [1, 2, 3, 4, 6, 8]
LO = np.arange(420, 900, 5); KINDS = ["level", "change", "group", "changepat"]
LEVEL = {"mean", "p1", "p5", "p25", "p50", "p75", "p95", "p99"}; QC = {"frac_off", "area_px", "removed_share"}
TRAIN = {E: dict(spectra=SA / f"{E}_analysis/shrink05_2026-12-10/settings/shrink0.05_trim0_bgfix3/spectra_mean.csv",
                 indices=SA / f"{E}_analysis/shrink05_2026-12-10/shrink05_fix/indices.csv",
                 measures=SA / f"{E}_analysis/{r}/blackbird/disk_measures.csv",
                 pattern=SA / f"{E}_analysis/pattern_all_indices_2026-12-15/stats/pattern_stats.csv")
         for E, r in (("Exp4", "exp4_pipeline/results"), ("Exp5", "exp5_pipeline/results_2026-12-01"))}
CMP = SA / "Exp4_analysis/pattern_all_indices_2026-12-15/exp4_vs_exp5_all_metrics.csv"

def days_of(kind): return DAYS if kind in ("level", "group") else DAYS[1:]
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

# ---------------- data
def read_experiment(spectra, indices, design, pattern=None):
    """-> dict(meta = DataFrame id -> group, cond; X[day] = bands by id; P[day] = pattern statistics by id or None)"""
    s = pd.read_csv(spectra); sm = pd.read_csv(indices)
    wl = np.array([float(c) for c in s.columns[5:]]); S = s.iloc[:, 5:].values
    B = np.column_stack([S[:, (wl >= a) & (wl < a + 5)].mean(1) for a in LO])
    k = s[["folder", "name"]].merge(sm[["folder", "name", "id", "dpi"]], on=["folder", "name"], how="left")
    m = pd.read_csv(design, dtype={"cond": str}).drop_duplicates("id").set_index("id"); m = m[m.group != "Chardonnay"]
    X = {}
    for t in DAYS:
        q = k[k.dpi == t].drop_duplicates("id"); x = pd.DataFrame(B[q.index], index=q.id.values).dropna()
        X[t] = x.loc[x.index.intersection(m.index)]
    Pt = None
    if pattern is not None and Path(pattern).exists():
        p = pd.read_csv(pattern); Pt = {}
        for t in DAYS:
            q = p[p.day == float(t.split()[0])].drop_duplicates("num").set_index("num")
            Pt[t] = q.loc[q.index.intersection(m.index)].select_dtypes("number")
    return dict(meta=m, X=X, P=Pt)

def features(d, kind, t, cols=None, ids=None):
    """label-free features of one experiment: ids, spectrum block, pattern block (0 columns unless changepat)"""
    X, m = d["X"], d["meta"]; i = X[t].index
    if kind in ("change", "changepat"): i = i.intersection(X["0 dpi"].index)
    if kind == "changepat": i = i.intersection(d["P"][t].index).intersection(d["P"]["0 dpi"].index)
    if ids is not None: i = i.intersection(ids)
    S = X[t].loc[i].values.copy(); Q = np.zeros((len(i), 0))
    if kind in ("change", "changepat"): S = S - X["0 dpi"].loc[i].values
    if kind == "group":
        g = (m.group + " " + m.cond.astype(str)).loc[i].values
        for u in set(g): S[g == u] -= S[g == u].mean(0)
    else: S = S - S.mean(0)
    if kind == "changepat":
        Q = d["P"][t].loc[i, cols].values.astype(float) - d["P"]["0 dpi"].loc[i, cols].values.astype(float)
        med = np.nanmedian(Q, 0); Q = np.where(np.isnan(Q), np.where(np.isnan(med), 0, med), Q); Q = Q - Q.mean(0)
    return i, S, Q

# ---------------- model (plain linear rule)
def fit_rule(S, Q, y, n):
    from sklearn.cross_decomposition import PLSRegression
    ws = 1.0; ps = np.ones(Q.shape[1])
    if Q.shape[1]: ws = 1 / np.sqrt((S ** 2).mean(0).sum() - (S.mean(0) ** 2).sum()); ps = Q.std(0) + 1e-12
    r = dict(ws=np.float64(ws), ps=ps, b=np.zeros(S.shape[1] + Q.shape[1]), c=np.float64(0), thr=np.float64(0), n=np.int64(n))
    Z = design_matrix(r, S, Q); zm = Z.mean(0); pls = PLSRegression(n_components=max(1, min(n, Z.shape[0] - 2, Z.shape[1])), scale=False).fit(Z - zm, y.astype(float))
    p0 = pls.predict(np.zeros((1, Z.shape[1]))).ravel()[0]; b = pls.predict(np.eye(Z.shape[1])).ravel() - p0
    r["b"] = b; r["c"] = np.float64(p0 - zm @ b)
    sc = score_rule(r, S, Q); assert np.allclose(sc, pls.predict(Z - zm).ravel(), atol=1e-9)
    r["thr"] = np.float64((sc[y == 1].mean() + sc[y == 0].mean()) / 2); return r
def design_matrix(r, S, Q):
    return np.hstack([S * r["ws"], np.clip(Q / r["ps"], -6, 6) / np.sqrt(Q.shape[1])]) if Q.shape[1] else S * r["ws"]
def score_rule(r, S, Q): return design_matrix(r, S, Q) @ r["b"] + r["c"]

def labels(measures, ids):
    m = pd.read_csv(measures, dtype={"cond": str}).drop_duplicates("id").set_index("id").reindex(ids)
    y = np.where(m.hyphae_10dpi >= 50, 1, np.where(m.hyphae_10dpi < 25, 0, -1)); y[m.hyphae_10dpi.isna().values] = -1
    return y, m
def both_classes(y, m):
    g = (m.group + " " + m.cond.astype(str)).values; keep = np.zeros(len(y), bool)
    for u in set(g):
        i = (g == u) & (y >= 0)
        if i.any() and y[i].min() != y[i].max(): keep[i] = True
    return keep

# ---------------- build
def build(out):
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    D = {E: read_experiment(f["spectra"], f["indices"], f["measures"], f["pattern"]) for E, f in TRAIN.items()}
    C = pd.read_csv(CMP); C = C[~C.metric.isin(QC)]; C = C[~C.metric.str.split("_", n=1).str[1].isin(LEVEL)]
    COLS = {t: sorted(C[C.column == "0→" + t.split()[0]].metric) for t in DAYS[1:]}
    F = {}                                     # (E, kind, t) -> ids, S, Q, y, keep (training rows)
    for E, d in D.items():
        five = d["meta"].index
        for t in DAYS: five = five.intersection(d["X"][t].index)          # same rule as before: disks with all five scans
        for kind in KINDS:
            for t in days_of(kind):
                i, S, Q = features(d, kind, t, COLS.get(t), five); y, m = labels(TRAIN[E]["measures"], i)
                F[(E, kind, t)] = (i, S, Q, y, both_classes(y, m) if kind == "group" else y >= 0)
    rows = []
    for kind in KINDS:
        for t in days_of(kind):
            for n in GRID:
                for a, b in (("Exp4", "Exp5"), ("Exp5", "Exp4")):
                    _, Sa, Qa, ya, ka = F[(a, kind, t)]; _, Sb, Qb, yb, kb = F[(b, kind, t)]
                    r = fit_rule(Sa[ka], Qa[ka], ya[ka], n); s = score_rule(r, Sb[kb], Qb[kb])
                    rows.append(dict(input=kind, day=t, comps=n, train=a, test=b, n_train=int(ka.sum()), n_test=int(kb.sum()), auc=roc_auc_score(yb[kb], s), bal_acc=balanced_accuracy_score(yb[kb], s > r["thr"])))
    L = pd.DataFrame(rows); L.to_csv(out / "leave_one_experiment_out_all_components.csv", index=False)
    NC = {}
    for kind in KINDS:
        a = L[L.input == kind].groupby("comps").auc.mean(); NC[kind] = int(min(a.index[a >= a.max() - 0.001]))
    exp_perf = L[L.comps == L.input.map(NC)].copy(); exp_perf.to_csv(out / "expected_performance.csv", index=False)
    models, man = {}, []
    for kind in KINDS:
        for t in days_of(kind):
            parts = [F[(E, kind, t)] for E in D]; k = [p[4] for p in parts]
            S = np.vstack([p[1][kk] for p, kk in zip(parts, k)]); Q = np.vstack([p[2][kk] for p, kk in zip(parts, k)]); y = np.concatenate([p[3][kk] for p, kk in zip(parts, k)])
            r = fit_rule(S, Q, y, NC[kind]); key = f"{kind}|{t}"
            for f, v in r.items(): models[f"{key}|{f}"] = v
            man.append(dict(model=key, input=kind, day=t, components=NC[kind], n_spectrum_weights=96, n_pattern_weights=int(Q.shape[1]), train_disease=int(y.sum()), train_defense=int((1 - y).sum()),
                            train_exp4=int(k[0].sum()), train_exp5=int(k[1].sum()), threshold=float(r["thr"]), pattern_columns=COLS[t] if kind == "changepat" else []))
    np.savez(out / "models.npz", band_low_nm=LO, **models)
    json.dump(dict(built=datetime.datetime.now().isoformat(timespec="seconds"), training_files={E: {k: str(v) for k, v in f.items()} for E, f in TRAIN.items()},
                   training_sha256={E: {k: sha(v) for k, v in f.items()} for E, f in TRAIN.items()}, components=NC, models=man), open(out / "manifest.json", "w"), indent=1)
    print("components:", NC); print(exp_perf.groupby(["input", "train"]).auc.agg(["mean", "min", "max"]).round(3).to_string())
    print(exp_perf.pivot_table(index=["input", "day"], columns="train", values=["auc", "bal_acc"]).round(3).to_string())

# ---------------- predict
def predict(mdir, spectra, indices, design, outcsv, pattern=None):
    mdir = Path(mdir); M = np.load(mdir / "models.npz"); man = json.load(open(mdir / "manifest.json")); h = sha(mdir / "models.npz")
    ref = [l.split()[0] for l in open(mdir / "SHA256SUMS") if l.strip().endswith("models.npz")] if (mdir / "SHA256SUMS").exists() else []
    if ref and ref[0] != h: sys.exit("models.npz does not match SHA256SUMS: this is not the frozen model")
    d = read_experiment(spectra, indices, design, pattern); rows = []
    for mm in man["models"]:
        kind, t = mm["input"], mm["day"]
        if kind == "changepat" and d["P"] is None: continue
        if len(d["X"][t]) == 0: continue
        i, S, Q = features(d, kind, t, mm["pattern_columns"] or None)
        if len(i) == 0: continue
        r = {f: M[f"{mm['model']}|{f}"] for f in ("ws", "ps", "b", "c", "thr")}; s = score_rule(r, S, Q)
        rows.append(pd.DataFrame(dict(id=i, group=d["meta"].group.loc[i].values, cond=d["meta"].cond.loc[i].values, input=kind, day=t, score=s, threshold=float(r["thr"]), call=np.where(s > r["thr"], "disease", "defense"))))
    o = pd.concat(rows); o["models_sha256"] = h; o["predicted_at"] = datetime.datetime.now().isoformat(timespec="seconds"); o.to_csv(outcsv, index=False)
    print(f"{len(o)} predictions, {o.id.nunique()} disks, models {h[:12]}, written to {outcsv}")

# ---------------- evaluate
def evaluate(pred, measures, out, nboot=2000):
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score
    nboot = int(nboot); out = Path(out); out.mkdir(parents=True, exist_ok=True); p = pd.read_csv(pred, dtype={"cond": str}); r = np.random.default_rng(0); rows = []; per = {}
    for (kind, t), q in p.groupby(["input", "day"], sort=False):
        y, m = labels(measures, q.id.values); keep = both_classes(y, m) if kind == "group" else y >= 0
        y, s, g = y[keep], q.score.values[keep], m.leaf.values[keep]; per[(kind, t)] = (y, s, g)
        if y.min() == y.max(): continue
        L = np.unique(g); idx = {l: np.where(g == l)[0] for l in L}; bs = []
        for _ in range(nboot):
            j = np.concatenate([idx[l] for l in r.choice(L, len(L))])
            if y[j].min() != y[j].max(): bs.append(roc_auc_score(y[j], s[j]))
        rows.append(dict(input=kind, day=t, disease=int(y.sum()), defense=int((1 - y).sum()), leaves=len(L), auc=roc_auc_score(y, s), auc_lo=np.quantile(bs, .025), auc_hi=np.quantile(bs, .975),
                         bal_acc_frozen_threshold=balanced_accuracy_score(y, s > q.threshold.iloc[0]), bal_acc_median_split=balanced_accuracy_score(y, s > np.median(s))))
    R = pd.DataFrame(rows); R.to_csv(out / "evaluation.csv", index=False); txt = [R.round(3).to_string(index=False)]
    lv = [k for k in per if k[0] == "level" and per[k][0].min() != per[k][0].max()]
    if lv:
        g0 = np.unique(np.concatenate([per[k][2] for k in lv])); bs = []
        for _ in range(nboot):
            pick = r.choice(g0, len(g0)); a = []
            for k in lv:
                y, s, g = per[k]; j = np.concatenate([np.where(g == l)[0] for l in pick])
                if len(j) and y[j].min() != y[j].max(): a.append(roc_auc_score(y[j], s[j]))
            if a: bs.append(np.mean(a))
        txt.append(f"\nPRIMARY: level input, mean AUC over {len(lv)} scan days = {R[R.input == 'level'].auc.mean():.3f} (leaf bootstrap 95 % interval {np.quantile(bs, .025):.3f} to {np.quantile(bs, .975):.3f})")
    (out / "evaluation.txt").write_text("\n".join(txt) + "\n"); print("\n".join(txt))

if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    {"build": build, "predict": predict, "evaluate": evaluate}[cmd](*a)
