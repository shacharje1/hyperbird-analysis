"""Early (pre-symptomatic) infection signature: inoculated vs mock, the pair named in design.json "infection"
(same treatment, both got a droplet; only the inoculated one carried the pathogen). In VG3: GS In vs GS nIn.

  A. difference spectra per dpi: mean In - nIn with bootstrap 95% CI, per-band Mann-Whitney (BH-FDR), Cliff's delta
  B. binary PLS-DA per dpi (nested CV, permutation test, ROC AUC), raw and session-centred
     + cross-session validation: train on one scan session of a time point, test on another; first <-> last time
       point on disjoint disks
     + RGB-camera baseline: same model on 3 broad bands only (what a colour camera / the eye gets)
     + the model applied to the other inoculated groups (do they also score as "inoculated"?)
  C. normalised-difference index search over all band pairs, with the pair chosen inside each CV fold
     (honest AUC), compared to the standard indices
  D. visible symptoms: lesion fraction per group + RGB previews
  E. would a person see it? Disk colour as the eye sees it (CIELAB under D65, from compute_indices.py):
     CIEDE2000 colour difference between the group mean colours (bootstrap CI), compared with the natural
     disk-to-disk colour spread among mock disks, and a classifier on colour alone (L*, a*, b*).
     dE00 < 1: not perceptible; 1-2: perceptible only side by side on close inspection; > 2: noticeable.

  + fold balance (if summary.csv has the fold columns), always on ALL disks: are folded disks flagged / trimmed
    equally often in both groups, does the flag rate rise with dpi in inoculated disks only (= the flag reacting
    to infection), and do the trimmed pixels (spectra_trimmed.csv) look the same in both groups?
    --exclude-folded drops whole disks per fold_review.py (confirmed by eye, or flagged at the first scan).

Usage: early_detection.py SPECTRA.csv SUMMARY.csv INDICES.csv OUTDIR [--wl-max 750] [--exclude-folded]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

from pca_plsda import load
from stats_by_treatment import INDICES, cliffs_delta
from design import COLORS, DPIS, POS, NEG, INOCULATED, SESSIONS, annotate, short, need
from colour import delta_e00

need(POS and NEG, "infection pair (inoculated / mock)")
OTHERS = [g for g in INOCULATED if g != POS]
MAX_LV = 10
N_PERM = 200
N_BOOT = 2000
SEED = 0
RGB = {"B": (450, 490), "G": (520, 570), "R": (620, 680)}
BLUES = ["#9bb7d4", "#2a5d8f", "#5f8fbf", "#163a5c"]  # one shade per time point


def bh(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p)
    q = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1].clip(max=1)
    out = np.empty(m); out[o] = q
    return out


def auc_cols(X, y):
    """ROC AUC of every column of X for y (bool), vectorised via ranks."""
    r = stats.rankdata(X, axis=0)
    n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


# ---------------- binary PLS-DA ----------------
def fit(X, y, n):
    return PLSRegression(n_components=n, scale=False).fit(X, y.astype(float))


def score(m, X):
    return m.predict(X).ravel()


def cv_scores(X, y, n, seed=SEED):
    s = np.empty(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        s[te] = score(fit(X[tr], y[tr], n), X[te])
    return s


def choose_lv(X, y, max_lv):
    aucs = [roc_auc_score(y, cv_scores(X, y, n)) for n in range(1, max_lv + 1)]
    return int(np.argmax(aucs) + 1)


def nested(X, y, max_lv=MAX_LV):
    s = np.empty(len(y)); lvs = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED + 1).split(X, y):
        n = choose_lv(X[tr], y[tr], max_lv); lvs.append(n)
        m = fit(X[tr], y[tr], n)
        thr = 0.5 * (score(m, X[tr])[y[tr]].mean() + score(m, X[tr])[~y[tr]].mean())
        s[te] = score(m, X[te]) - thr
    return s, lvs


def perm_p(X, y, n, observed):
    rng = np.random.default_rng(SEED)
    null = np.array([roc_auc_score(yp, cv_scores(X, yp, n)) for yp in (rng.permutation(y) for _ in range(N_PERM))])
    return (1 + (null >= observed).sum()) / (N_PERM + 1)


def vip(m):
    t, w, q = m.x_scores_, m.x_weights_, m.y_loadings_
    ss = (t ** 2).sum(0) * (q ** 2).sum(0)
    wn = w / np.linalg.norm(w, axis=0)
    return np.sqrt(w.shape[0] * (wn ** 2 @ ss) / ss.sum())


def evaluate(name, X, y, max_lv=MAX_LV, perm=True):
    s, lvs = nested(X, y, max_lv)
    auc, bacc = roc_auc_score(y, s), balanced_accuracy_score(y, s > 0)
    n = choose_lv(X, y, max_lv)
    p = perm_p(X, y, n, roc_auc_score(y, cv_scores(X, y, n))) if perm else np.nan
    print(f"  {name}: n={len(y)} LV={n} {lvs} AUC={auc:.3f} bal.acc={bacc:.3f} perm p={p:.3f}", flush=True)
    return dict(model=name, n=len(y), n_lv=n, outer_lvs=str(lvs), AUC=auc, balanced_accuracy=bacc, perm_p=p), s


def transfer(name, Xtr, ytr, Xte, yte):
    n = choose_lv(Xtr, ytr, MAX_LV)
    m = fit(Xtr, ytr, n)
    thr = 0.5 * (score(m, Xtr)[ytr].mean() + score(m, Xtr)[~ytr].mean())
    s = score(m, Xte) - thr
    auc, bacc = roc_auc_score(yte, s), balanced_accuracy_score(yte, s > 0)
    print(f"  {name}: train n={len(ytr)} test n={len(yte)} LV={n} AUC={auc:.3f} bal.acc={bacc:.3f}", flush=True)
    return dict(model=name, n=len(yte), n_lv=n, AUC=auc, balanced_accuracy=bacc)


def transfer_disjoint(name, X, y, meta, gs, a, b):
    """Train at one time, test at the other on DIFFERENT disks (5 folds over disk ids), so a model cannot
    recognise the same leaf disk re-imaged."""
    ids = meta.id.values
    ug = np.unique(ids[gs])
    S, Y = [], []
    for tr, te in GroupKFold(5).split(ug, groups=ug):
        A, B = a & np.isin(ids, ug[tr]), b & np.isin(ids, ug[te])
        n = choose_lv(X[A], y[A], MAX_LV); m = fit(X[A], y[A], n)
        thr = 0.5 * (score(m, X[A])[y[A]].mean() + score(m, X[A])[~y[A]].mean())
        S += list(score(m, X[B]) - thr); Y += list(y[B])
    S, Y = np.array(S), np.array(Y)
    print(f"  {name}: test n={len(Y)} AUC={roc_auc_score(Y, S):.3f}", flush=True)
    return dict(model=name, n=len(Y), AUC=roc_auc_score(Y, S), balanced_accuracy=balanced_accuracy_score(Y, S > 0))


# ---------------- index search ----------------
def nd_all(X):
    i, j = np.triu_indices(X.shape[1], 1)
    return (X[:, i] - X[:, j]) / (X[:, i] + X[:, j]), i, j


def index_search_cv(X, y):
    """Best normalised-difference pair picked on the training folds only; returns honest out-of-fold AUC."""
    s = np.empty(len(y)); picks = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED + 1).split(X, y):
        ND, i, j = nd_all(X[tr])
        a = auc_cols(ND, y[tr]); k = np.argmax(np.abs(a - 0.5))
        sign = 1 if a[k] > 0.5 else -1
        s[te] = sign * (X[te, i[k]] - X[te, j[k]]) / (X[te, i[k]] + X[te, j[k]])
        picks.append((i[k], j[k]))
    return roc_auc_score(y, s), picks


def main(a):
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    meta, X, wb = load(a.spectra, a.summary, False, a.wl_max, a.exclude_folded)
    # session centring: remove each scan session's mean spectrum (groups are balanced across sessions)
    Xs = X.copy()
    for s in meta.session.unique():
        k = (meta.session == s).values
        Xs[k] -= X[k].mean(0)
    rgb_idx = {c: (wb >= lo) & (wb <= hi) for c, (lo, hi) in RGB.items()}
    Xrgb = np.stack([X[:, k].mean(1) for k in rgb_idx.values()], 1)
    Xrgb_s = np.stack([Xs[:, k].mean(1) for k in rgb_idx.values()], 1)
    gs = meta.series.isin([POS, NEG]).values
    y_all = (meta.series == POS).values
    print(f"{gs.sum()} {short(POS)} / {short(NEG)} spectra, {X.shape[1]} bands {wb[0]:.0f}-{wb[-1]:.0f} nm", flush=True)

    # ===== A. difference spectra =====
    rng = np.random.default_rng(SEED)
    diff = {}
    rows = []
    for dpi in DPIS:
        sel = gs & (meta.dpi == dpi).values
        P, N = X[sel & y_all], X[sel & ~y_all]
        d = P.mean(0) - N.mean(0)
        boot = np.array([P[rng.integers(0, len(P), len(P))].mean(0) - N[rng.integers(0, len(N), len(N))].mean(0)
                         for _ in range(N_BOOT)])
        p = np.array([stats.mannwhitneyu(P[:, b], N[:, b]).pvalue for b in range(X.shape[1])])
        q = bh(p)
        cd = np.array([cliffs_delta(P[:, b], N[:, b]) for b in range(X.shape[1])])
        diff[dpi] = dict(P=P.mean(0), N=N.mean(0), d=d, lo=np.quantile(boot, .025, 0), hi=np.quantile(boot, .975, 0),
                         q=q, cd=cd, nP=len(P), nN=len(N))
        rows += [dict(dpi=dpi, wavelength=w, mean_In=P.mean(0)[b], mean_nIn=N.mean(0)[b], diff=d[b],
                      rel_diff_pct=100 * d[b] / N.mean(0)[b], ci_lo=diff[dpi]["lo"][b], ci_hi=diff[dpi]["hi"][b],
                      cliffs_delta=cd[b], p=p[b], q_bh=q[b]) for b, w in enumerate(wb)]
    pd.DataFrame(rows).to_csv(out / "diff_spectra.csv", index=False)

    # ===== B. classifiers =====
    res, scores_out = [], {}
    for dpi in DPIS:
        sel = gs & (meta.dpi == dpi).values
        y = y_all[sel]
        for lab, XX, mlv, perm in [("full spectrum", X, MAX_LV, True), ("full spectrum, session-centred", Xs, MAX_LV, True),
                                   ("RGB bands only", Xrgb, 3, True), ("RGB bands only, session-centred", Xrgb_s, 3, False)]:
            r, s = evaluate(f"{dpi} | {lab}", XX[sel], y, mlv, perm)
            res.append(dict(dpi=dpi, input=lab, **r))
            scores_out[(dpi, lab)] = (s, y)
    # cross-session / cross-time transfer (session-centred, else the scan-day offset dominates)
    tr_rows = []
    keep = ("n", "n_lv", "AUC", "balanced_accuracy")
    for dpi in DPIS:  # time points scanned in more than one session
        ss = [x for x in SESSIONS if x in set(meta.session[meta.dpi == dpi])]
        if len(ss) < 2:
            continue
        ks = {x: gs & (meta.session == x).values for x in ss}
        for x, k_ in ks.items():
            tr_rows.append(dict(model=f"{x} only (CV)", **{k: v for k, v in evaluate(f"{x} alone", X[k_], y_all[k_],
                                                                                          perm=False)[0].items() if k in keep}))
        for x, k_ in ks.items():
            rest = gs & (meta.dpi == dpi).values & ~k_
            tr_rows.append(transfer(f"{dpi}: other sessions -> {x}", Xs[rest], y_all[rest], Xs[k_], y_all[k_]))
    if len(DPIS) > 1:
        tA, tB = gs & (meta.dpi == DPIS[0]).values, gs & (meta.dpi == DPIS[-1]).values
        tr_rows += [transfer_disjoint(f"{DPIS[0]} -> {DPIS[-1]} (other disks)", Xs, y_all, meta, gs, tA, tB),
                    transfer_disjoint(f"{DPIS[-1]} -> {DPIS[0]} (other disks)", Xs, y_all, meta, gs, tB, tA)]
    # inoculated-vs-mock model applied to the other inoculated groups
    gen = []
    for dpi in DPIS:
        sel = gs & (meta.dpi == dpi).values
        n = choose_lv(Xs[sel], y_all[sel], MAX_LV)
        m = fit(Xs[sel], y_all[sel], n)
        thr = 0.5 * (score(m, Xs[sel])[y_all[sel]].mean() + score(m, Xs[sel])[~y_all[sel]].mean())
        vp = vip(m)
        diff[dpi]["vip"] = vp
        cvs, _ = nested(Xs[sel], y_all[sel])
        for g in OTHERS + [POS, NEG]:
            k = (meta.series == g).values & (meta.dpi == dpi).values
            sc = cvs[y_all[sel] == (g == POS)] if g in (POS, NEG) else score(m, Xs[k]) - thr
            gen.append(dict(dpi=dpi, group=g, n=len(sc), called_inoculated_pct=100 * (sc > 0).mean(),
                            median_score=np.median(sc), note="out-of-fold" if g in (POS, NEG) else f"{short(POS)} model applied"))
    res = pd.DataFrame(res); tr = pd.DataFrame(tr_rows, columns=["model", "n", "n_lv", "AUC", "balanced_accuracy"] if not tr_rows else None); gen = pd.DataFrame(gen)
    res.to_csv(out / "classifiers.csv", index=False); tr.to_csv(out / "transfer.csv", index=False)
    gen.to_csv(out / "model_on_other_groups.csv", index=False)
    print(gen.round(3).to_string(), flush=True)

    # ===== C. index search =====
    ind = pd.read_csv(a.indices)
    if a.exclude_folded:
        from fold_review import exclusion
        drop = exclusion(pd.read_csv(a.summary), Path(a.summary).parent, verbose=False)
        ind = ind[[k not in drop for k in zip(ind.folder, ind.name)]]
    idx_rows, heat = [], {}
    for dpi in DPIS:
        sel = gs & (meta.dpi == dpi).values
        y = y_all[sel]
        cv_auc, picks = index_search_cv(X[sel], y)
        ND, i, j = nd_all(X[sel])
        aa = auc_cols(ND, y); k = np.argmax(np.abs(aa - 0.5))
        H = np.full((X.shape[1],) * 2, np.nan); H[i, j] = aa; H[j, i] = aa
        heat[dpi] = H
        idx_rows.append(dict(dpi=dpi, index=f"ND({wb[i[k]]:.0f},{wb[j[k]]:.0f}) best pair, all data",
                             AUC=max(aa[k], 1 - aa[k]), honest="no (selected on these data)"))
        idx_rows.append(dict(dpi=dpi, index="ND best pair, chosen inside CV", AUC=max(cv_auc, 1 - cv_auc),
                             honest="yes; fold picks: " + "; ".join(f"{wb[p]:.0f}/{wb[q]:.0f}" for p, q in picks)))
        sub = ind[(ind.dpi == dpi) & ind.series.isin([POS, NEG])]
        for ix in INDICES:
            v = sub[ix].values; yy = (sub.series == POS).values
            au = roc_auc_score(yy, v)
            idx_rows.append(dict(dpi=dpi, index=ix, AUC=max(au, 1 - au),
                                 honest="yes (fixed index)", direction="In higher" if au > .5 else "In lower",
                                 p=stats.mannwhitneyu(v[yy], v[~yy]).pvalue))
    idx = pd.DataFrame(idx_rows); idx.to_csv(out / "index_auc.csv", index=False)
    print(idx.round(3).to_string(), flush=True)

    # ===== D. visible symptoms =====
    s_all = annotate(pd.read_csv(a.summary).query("~low_tissue"))   # fold balance is always checked on ALL disks
    s = s_all
    if a.exclude_folded:
        s = s[[k not in drop for k in zip(s.folder, s.name)]]
    les = s[s.series.isin([POS, NEG])].groupby(["dpi", "series"]).agg(
        n=("name", "size"), median_lesion_pct=("lesion_frac", lambda v: 100 * v.median()),
        disks_with_lesion_gt_0_5pct=("lesion_frac", lambda v: int((v > .005).sum())),
        max_lesion_pct=("lesion_frac", lambda v: 100 * v.max())).reset_index()
    les.to_csv(out / "visible_lesions.csv", index=False)
    print(les.to_string(), flush=True)

    # fold balance: folding is physical and should not depend on infection. If inoculated disks get flagged or
    # trimmed more often than mock -- above all more and more with dpi -- the "fold" detection may be reacting to
    # biology (or folding is confounded with group). Checked on ALL disks, whatever --exclude-folded says.
    if "folded" in s_all:
        fb = []
        sa = s_all
        for dpi in DPIS:
            P_, N_ = (sa[(sa.dpi == dpi) & (sa.series == g)] for g in (POS, NEG))
            if not len(P_) or not len(N_):
                continue
            row = dict(dpi=dpi, **{f"folded_pct_{short(POS)}": 100 * P_.folded.mean(),
                                   f"folded_pct_{short(NEG)}": 100 * N_.folded.mean()})
            ps = []
            for c in ("circle_fill", "frac_bright", "frac_dark", "trimmed_frac"):
                if c in sa and sa[c].notna().any() and (P_[c].nunique() > 1 or N_[c].nunique() > 1):
                    pv = stats.mannwhitneyu(P_[c].dropna(), N_[c].dropna()).pvalue
                    row.update({f"median_{c}_{short(POS)}": P_[c].median(), f"median_{c}_{short(NEG)}": N_[c].median(),
                                f"p_{c}": pv})
                    if c != "frac_dark":   # frac_dark is EXPECTED to differ once infection starts (it is QC only)
                        ps.append(pv)
            row["balanced"] = bool(all(p >= 0.05 for p in ps) and abs(row[f"folded_pct_{short(POS)}"]
                                                                     - row[f"folded_pct_{short(NEG)}"]) < 20)
            fb.append(row)
        fb = pd.DataFrame(fb); fb.to_csv(out / "fold_balance.csv", index=False)
        print(fb.round(3).to_string(), flush=True)
        if len(fb) and not fb.balanced.all():
            print("WARNING: folding/trimming differs between the infection groups at " + ", ".join(map(str, fb.dpi[~fb.balanced]))
                  + " -- rerun with --exclude-folded and compare, and look at the fold_review sheets (see SKILL.md)", flush=True)
        if len(fb) > 1:
            dP = fb[f"folded_pct_{short(POS)}"].iloc[-1] - fb[f"folded_pct_{short(POS)}"].iloc[0]
            dN = fb[f"folded_pct_{short(NEG)}"].iloc[-1] - fb[f"folded_pct_{short(NEG)}"].iloc[0]
            if dP - dN >= 15:
                print(f"WARNING: the fold flag rate rises with dpi in {short(POS)} ({dP:+.0f} points) more than in "
                      f"{short(NEG)} ({dN:+.0f}): the flag may be picking up infection. Do not exclude on later-scan "
                      "flags; check the fold_review sheets.", flush=True)
        # what does trimming remove? its spectral shape must not differ between groups
        tf = Path(a.summary).parent / "spectra_trimmed.csv"
        if tf.exists():
            tr = pd.read_csv(tf)
            w = np.array([c for c in tr.columns[5:]], float)
            v = tr[[c for c in tr.columns[5:]]].values
            i8, i5 = (w >= 780) & (w <= 900), (w >= 530) & (w <= 580)
            tr["trim_nir_green"] = v[:, i8].mean(1) / v[:, i5].mean(1)
            tr = annotate(tr[["folder", "name", "group", "cond", "trim_nir_green"]]).dropna(subset=["trim_nir_green"])
            tt = []
            for dpi in DPIS:
                P_, N_ = (tr[(tr.dpi == dpi) & (tr.series == g)].trim_nir_green for g in (POS, NEG))
                if len(P_) >= 3 and len(N_) >= 3:
                    tt.append(dict(dpi=dpi, n_pos=len(P_), n_neg=len(N_), median_pos=P_.median(), median_neg=N_.median(),
                                   p=stats.mannwhitneyu(P_, N_).pvalue))
            if tt:
                tt = pd.DataFrame(tt); tt.to_csv(out / "trimmed_pixels_balance.csv", index=False)
                print("trimmed pixels, NIR/green ratio by group:\n" + tt.round(3).to_string(), flush=True)
                if (tt.p < 0.05).any():
                    print("WARNING: the trimmed pixels look different in the two groups -- trimming may be removing "
                          "biology. Compare with an untrimmed run.", flush=True)

    # ===== E. would a person see it? (CIELAB colour, dE00) =====
    LAB = ["L*", "a*", "b*"]
    col_rows = []
    lab_meta = meta.merge(ind[["folder", "name"] + LAB], on=["folder", "name"], how="left") if set(LAB) <= set(ind) else None
    if lab_meta is not None:
        Lab = lab_meta[LAB].values
        for dpi in DPIS:
            sel = gs & (meta.dpi == dpi).values
            P_, N_ = Lab[sel & y_all], Lab[sel & ~y_all]
            de = float(delta_e00(P_.mean(0), N_.mean(0)))
            boot = [float(delta_e00(P_[rng.integers(0, len(P_), len(P_))].mean(0), N_[rng.integers(0, len(N_), len(N_))].mean(0)))
                    for _ in range(N_BOOT // 4)]
            # natural colour spread: each mock disk vs the mock mean of its own scan session (no scan-day offset)
            sess = meta.session.values[sel & ~y_all]
            ref = np.stack([N_[sess == x].mean(0) for x in sess])
            spread = np.median(delta_e00(N_, ref))
            r, _ = evaluate(f"{dpi} | colour only (L*a*b*)", Lab[sel], y_all[sel], 3, True)
            col_rows.append(dict(dpi=dpi, dE00_group_means=de, dE00_ci_lo=np.quantile(boot, .025),
                                 dE00_ci_hi=np.quantile(boot, .975), dE00_mock_disk_spread_median=spread,
                                 **{f"{c}_{short(POS)}": v for c, v in zip(LAB, P_.mean(0))},
                                 **{f"{c}_{short(NEG)}": v for c, v in zip(LAB, N_.mean(0))},
                                 colour_only_AUC=r["AUC"], colour_only_perm_p=r["perm_p"],
                                 full_spectrum_AUC=res[(res.dpi == dpi) & (res.input == "full spectrum, session-centred")].AUC.iloc[0]))
        colr = pd.DataFrame(col_rows); colr.to_csv(out / "colour_dE.csv", index=False)
        print(colr.round(3).to_string(), flush=True)

    # ===== figures =====
    bw = 0.76 / len(DPIS)
    off = lambda k: (k - (len(DPIS) - 1) / 2) * bw
    cP, cN = COLORS[POS], COLORS[NEG]
    fig, axes = plt.subplots(4, len(DPIS), figsize=(7 * len(DPIS), 15), sharex=True, squeeze=False,
                             gridspec_kw=dict(height_ratios=[1.3, 1.2, 0.8, 0.8]))
    for c, dpi in enumerate(DPIS):
        D = diff[dpi]
        ax = axes[0, c]
        ax.plot(wb, D["P"], color=cP, lw=2, label=f"{short(POS)} (n={D['nP']})")
        ax.plot(wb, D["N"], color=cN, lw=2, label=f"{short(NEG)}, mock (n={D['nN']})")
        ax.set(title=f"{dpi}: mean healthy-tissue spectra", ylabel="Reflectance"); ax.legend(frameon=False)
        ax = axes[1, c]
        rel = 100 * D["d"] / D["N"]
        ax.fill_between(wb, 100 * D["lo"] / D["N"], 100 * D["hi"] / D["N"], color=cP, alpha=0.25, lw=0, label="95% bootstrap CI")
        ax.plot(wb, rel, color=cP, lw=2, label="inoculated − mock")
        sig = D["q"] < 0.05
        ax.scatter(wb[sig], rel[sig], s=14, color="k", zorder=3, label="FDR q < 0.05")
        ax.axhline(0, color="0.5", lw=1)
        ax.set(ylabel="Difference (% of mock)", title="Inoculated − mock, relative"); ax.legend(frameon=False, fontsize=8)
        ax = axes[2, c]
        ax.bar(wb, D["cd"], width=4, color=np.where(D["cd"] > 0, cP, "0.55"))
        ax.axhline(0, color="0.5", lw=1)
        ax.set(ylabel="Cliff's δ", ylim=(-0.8, 0.8), title="Per-band effect size (+ = inoculated higher)")
        ax = axes[3, c]
        ax.plot(wb, D["vip"], color="k", lw=1.5); ax.axhline(1, color="0.6", ls=":", lw=1)
        ax.set(ylabel="VIP", xlabel="Wavelength (nm)", title="PLS-DA band importance (session-centred model)")
    for ax in axes.flat:
        ax.grid(alpha=0.3)
    fig.suptitle(f"Early infection signature: {short(POS)} (inoculated) vs {short(NEG)} (mock)", fontsize=14)
    fig.tight_layout(); fig.savefig(out / "early_diff_spectra.png", dpi=115); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.6), gridspec_kw=dict(width_ratios=[1.2, 1, 1]))
    ax = axes[0]
    labs = ["full spectrum", "full spectrum, session-centred", "RGB bands only", "RGB bands only, session-centred"]
    xs = np.arange(len(labs))
    for k, dpi in enumerate(DPIS):
        r = res[res.dpi == dpi].set_index("input").loc[labs]
        ax.bar(xs + off(k), r.AUC, bw, color=BLUES[k % len(BLUES)], label=dpi)
        for x, v in zip(xs + off(k), r.AUC):
            ax.text(x, v + .01, f"{v:.2f}", ha="center", fontsize=8)
    ax.axhline(.5, color="0.4", ls="--", lw=1); ax.text(len(labs) - .5, .51, "chance", ha="right", fontsize=8, color="0.4")
    ax.set_xticks(xs, [l.replace(", ", ",\n") for l in labs], fontsize=8.5); ax.set_ylim(.4, 1.02)
    ax.set(ylabel="Cross-validated ROC AUC", title=f"{short(POS)} vs {short(NEG)}: hyperspectral vs RGB-camera bands")
    ax.legend(frameon=False, loc="upper right")
    ax = axes[1]
    ax.barh(tr.model, tr.AUC, color="#2a5d8f")
    for yv, v in enumerate(tr.AUC):
        ax.text(v + .01, yv, f"{v:.2f}", va="center", fontsize=9)
    ax.axvline(.5, color="0.4", ls="--", lw=1); ax.set_xlim(.4, 1.05); ax.invert_yaxis()
    ax.set(xlabel="ROC AUC on held-out scan day / time", title="Transfer: train on one, test on the other")
    ax = axes[2]
    groups = [NEG] + OTHERS + [POS]
    for k, dpi in enumerate(DPIS):
        g = gen[gen.dpi == dpi].set_index("group").loc[groups]
        ax.bar(np.arange(len(groups)) + off(k), g.called_inoculated_pct, bw, color=BLUES[k % len(BLUES)], label=dpi)
    ax.set_xticks(range(len(groups)), [f"{short(NEG)}\n(mock)"] + [f"{short(g)}\n(applied)" for g in OTHERS] + [short(POS)])
    ax.axhline(50, color="0.4", ls="--", lw=1)
    ax.set(ylabel="% of disks called 'inoculated'", ylim=(0, 100), title="Inoculated-vs-mock model applied to other groups")
    ax.legend(frameon=False)
    for ax in axes:
        ax.grid(alpha=0.3, axis="x" if ax is axes[1] else "y")
    fig.tight_layout(); fig.savefig(out / "early_classifiers.png", dpi=115); plt.close(fig)

    fig, axes = plt.subplots(1, len(DPIS), figsize=(7 * len(DPIS), 6.2), squeeze=False)
    axes = axes[0]
    for ax, dpi in zip(axes, DPIS):
        H = np.abs(heat[dpi] - .5) + .5
        im = ax.imshow(H, origin="lower", extent=[wb[0], wb[-1], wb[0], wb[-1]], cmap="viridis", vmin=.5, vmax=.9)
        k = np.nanargmax(np.triu(H, 1)); bi, bj = np.unravel_index(k, H.shape)
        ax.plot(wb[bj], wb[bi], "r+", ms=14, mew=2)
        ax.set(title=f"{dpi}: AUC of ND(λ1, λ2)  best {wb[bi]:.0f}/{wb[bj]:.0f} nm = {H[bi, bj]:.2f}",
               xlabel="λ2 (nm)", ylabel="λ1 (nm)")
    fig.colorbar(im, ax=list(axes), shrink=.8, label=f"ROC AUC ({short(POS)} vs {short(NEG)})")
    fig.savefig(out / "early_index_search.png", dpi=115, bbox_inches="tight"); plt.close(fig)

    if col_rows:
        from skimage.color import lab2rgb
        fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw=dict(width_ratios=[1.1, 1]))
        ax = axes[0]
        for k, r_ in colr.iterrows():
            for j, g in enumerate([NEG, POS]):
                lab_ = np.array([r_[f"{c}_{short(g)}"] for c in LAB])
                ax.add_patch(plt.Rectangle((k * 2.6 + j * 1.05, 0), 1, 1, color=np.clip(lab2rgb(lab_[None, None])[0, 0], 0, 1)))
                ax.text(k * 2.6 + j * 1.05 + .5, -.12, short(g), ha="center", va="top", fontsize=9)
            ax.text(k * 2.6 + 1.02, 1.08, f"{r_.dpi}\nΔE00 = {r_.dE00_group_means:.2f} [{r_.dE00_ci_lo:.2f}–{r_.dE00_ci_hi:.2f}]\n"
                    f"typical mock disk vs mock mean: {r_.dE00_mock_disk_spread_median:.2f}", ha="center", va="bottom", fontsize=9)
        ax.set_xlim(-.2, len(colr) * 2.6); ax.set_ylim(-.4, 1.6); ax.axis("off")
        ax.set_title("Mean disk colour as seen under daylight (D65)\nΔE00 < 1 not perceptible · 1–2 only side by side · > 2 noticeable", fontsize=10)
        ax = axes[1]
        xs = np.arange(len(colr))
        ax.bar(xs - .2, colr.full_spectrum_AUC, .38, color="#2a5d8f", label="full spectrum")
        ax.bar(xs + .2, colr.colour_only_AUC, .38, color="#c9a227", label="colour only (L*a*b*)")
        for x, a1, a2 in zip(xs, colr.full_spectrum_AUC, colr.colour_only_AUC):
            ax.text(x - .2, a1 + .01, f"{a1:.2f}", ha="center", fontsize=8); ax.text(x + .2, a2 + .01, f"{a2:.2f}", ha="center", fontsize=8)
        ax.axhline(.5, color="0.4", ls="--", lw=1); ax.set_ylim(.4, 1.02); ax.set_xticks(xs, colr.dpi)
        ax.set(ylabel="Cross-validated ROC AUC", title=f"{short(POS)} vs {short(NEG)}: spectrum vs colour the eye sees")
        ax.legend(frameon=False); ax.grid(alpha=.3, axis="y")
        fig.tight_layout(); fig.savefig(out / "early_colour.png", dpi=115); plt.close(fig)

    from fold_note import flag_note_summary
    flag_note_summary(a.summary, set(meta.id), a.exclude_folded, out, "early_detection")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("spectra"); p.add_argument("summary"); p.add_argument("indices"); p.add_argument("outdir")
    p.add_argument("--wl-max", type=int, default=750)
    p.add_argument("--exclude-folded", action="store_true", help="drop disks flagged folded in summary.csv")
    main(p.parse_args())
