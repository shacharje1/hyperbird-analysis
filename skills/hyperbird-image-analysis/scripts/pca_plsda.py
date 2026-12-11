"""PCA and PLS-DA on per-disk mean spectra (400-900 nm) to find spectral differences between
treatment groups and between time points.

Preprocessing: Savitzky-Golay smoothing, then averaging into 5 nm bins (~100 variables), then mean-centring.
Variant "snv" also applies Standard Normal Variate per spectrum (removes overall brightness/scaling, e.g.
illumination differences between sessions) before centring.

PLS-DA = PLS regression on one-hot class labels, class = argmax of the prediction.
  * cross-validation folds keep both scans of a disk together (StratifiedGroupKFold on disk id)
  * number of latent variables chosen by an inner CV (nested), so accuracy is not optimistic
  * permutation test: labels shuffled per disk, N_PERM times, same pipeline with the chosen LV count
  * VIP scores from the model fitted on all data

Variant "snvdt" = SNV then a 2nd-order polynomial baseline removed (detrend). Per-PIXEL SNV comes from
batch_spectra.py (spectra_snv.csv / spectra_snvdt.csv): pass that file with --preproc none.
--exclude-folded drops folded disks (sensitivity check): those confirmed by eye in fold_review.csv, plus unreviewed
disks flagged at their first scan; disks flagged only at later scans are kept (see fold_review.py).

Usage: pca_plsda.py SPECTRA.csv SUMMARY.csv OUTDIR [--preproc none|snv|snvdt] [--exclude-folded] [--wl-max 750]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import savgol_filter
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

from stats_by_treatment import holm
from design import (GROUPS, COLORS, DPIS, LABELS, CONTRASTS, SESSIONS, SESSION_COLORS, TIME_COLORS, annotate,
                    short)
BIN_NM = 5
MAX_LV = 12
N_PERM = 200
SEED = 0
MIN_CLASS = 5  # classes with fewer disks than CV folds are left out of PLS-DA models


def preprocess(Xb, wb, how):
    """Per-spectrum normalisation of disk spectra: 'none', 'snv', or 'snvdt' (SNV + 2nd-order detrend)."""
    if how in (None, False, "none", "refl"):
        return Xb
    Z = (Xb - Xb.mean(1, keepdims=True)) / Xb.std(1, keepdims=True)
    if how == "snvdt":
        V = np.vander((wb - wb.mean()) / wb.std(), 3)
        Z = Z - (Z @ np.linalg.pinv(V).T) @ V.T
    elif how not in (True, "snv"):
        raise ValueError(how)
    return Z


def load(spec_csv, sum_csv, snv, wl_max=900, exclude_folded=False):
    """snv: False/'none', True/'snv' or 'snvdt' (applied to each disk spectrum after binning).
    exclude_folded: drop folded disks: confirmed in fold_review.csv, or flagged at their first scan (fold_review.py)."""
    sp = pd.read_csv(spec_csv)
    s = pd.read_csv(sum_csv)
    cols = ["folder", "name", "low_tissue"]
    sp = sp.merge(s[cols], on=["folder", "name"])
    sp = sp[~sp.low_tissue]
    if exclude_folded:   # per disk, decided at the first scan / by eye (fold_review.py), all time points dropped
        from fold_review import exclusion
        drop = exclusion(s, Path(sum_csv).parent)
        sp = sp[[k not in drop for k in zip(sp.folder, sp.name)]]
    wcols = [c for c in sp.columns[5:] if c != "low_tissue"]
    meta = annotate(sp[["folder", "name", "group", "cond"]])  # drops analyse=false folders and unknown series
    sp = sp.loc[meta.index]
    meta = meta.reset_index(drop=True)
    wl = np.array(wcols, float)
    X = sp[wcols].values.astype(float)
    X = savgol_filter(X, 15, 2, axis=1)
    edges = np.arange(400, wl_max + BIN_NM, BIN_NM)
    idx = np.digitize(wl, edges) - 1
    Xb = np.stack([X[:, idx == k].mean(1) for k in range(len(edges) - 1)], 1)
    wb = (edges[:-1] + edges[1:]) / 2
    return meta, preprocess(Xb, wb, snv), wb


# ---------------- PLS-DA helpers ----------------
def plsda_fit(X, y, classes, n_lv):
    Y = (y[:, None] == np.array(classes)[None, :]).astype(float)
    return PLSRegression(n_components=n_lv, scale=False).fit(X, Y)


def plsda_predict(m, X, classes):
    return np.array(classes)[np.argmax(m.predict(X), 1)]


def cv_predict(X, y, ids, classes, n_lv, seed=SEED):
    pred = np.empty_like(y)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, ids):
        pred[te] = plsda_predict(plsda_fit(X[tr], y[tr], classes, n_lv), X[te], classes)
    return pred


def choose_lv(X, y, ids, classes, seed=SEED):
    scores = []
    for n in range(1, MAX_LV + 1):
        scores.append(balanced_accuracy_score(y, cv_predict(X, y, ids, classes, n, seed)))
    return int(np.argmax(scores) + 1), scores


def nested_cv(X, y, ids, classes):
    """Outer 5-fold CV; LV count picked inside each training fold."""
    pred = np.empty_like(y); lvs = []
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED + 1).split(X, y, ids):
        n, _ = choose_lv(X[tr], y[tr], ids[tr], classes)
        lvs.append(n)
        pred[te] = plsda_predict(plsda_fit(X[tr], y[tr], classes, n), X[te], classes)
    return pred, lvs


def permutation_p(X, y, ids, classes, n_lv, observed):
    rng = np.random.default_rng(SEED)
    uid = np.unique(ids)
    null = []
    for _ in range(N_PERM):
        if len(uid) == len(y):            # one scan per disk: plain shuffle
            yp = rng.permutation(y)
        else:                             # paired scans (time model): swap labels within each disk at random
            yp = y.copy()
            for u in uid:
                k = np.nonzero(ids == u)[0]
                yp[k] = y[rng.permutation(k)]
        null.append(balanced_accuracy_score(yp, cv_predict(X, yp, ids, classes, n_lv)))
    null = np.array(null)
    return (1 + (null >= observed).sum()) / (N_PERM + 1), null


def vip(m):
    t, w, q = m.x_scores_, m.x_weights_, m.y_loadings_
    p = w.shape[0]
    ss = (t ** 2).sum(0) * (q ** 2).sum(0)
    wn = w / np.linalg.norm(w, axis=0)
    return np.sqrt(p * (wn ** 2 @ ss) / ss.sum())


def run_model(name, X, y, ids, classes):
    pred, lvs = nested_cv(X, y, ids, classes)
    bacc = balanced_accuracy_score(y, pred)
    n_lv, _ = choose_lv(X, y, ids, classes)
    p, null = permutation_p(X, y, ids, classes, n_lv, balanced_accuracy_score(y, cv_predict(X, y, ids, classes, n_lv)))
    m = plsda_fit(X, y, classes, n_lv)
    cm = confusion_matrix(y, pred, labels=classes)
    print(f"  {name}: n={len(y)}, LV={n_lv} (outer folds {lvs}), balanced acc={bacc:.3f} "
          f"(chance {1 / len(classes):.2f}), perm p={p:.3f}", flush=True)
    return dict(model=name, n=len(y), classes=len(classes), chance=1 / len(classes), n_lv=n_lv,
                outer_lvs=str(lvs), balanced_accuracy=bacc, null_mean=null.mean(), null_95=np.quantile(null, .95),
                perm_p=p), m, cm, pred


def main(a):
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    how = "snv" if a.snv else a.preproc
    pix = Path(a.spectra).stem.replace("spectra_", "") if "snv" in Path(a.spectra).stem else ""  # per-pixel SNV file
    tag = f"pix{pix}" if pix else ("refl" if how == "none" else how)
    if pix and how != "none":
        tag += f"_{how}"
    tag += ("" if a.wl_max == 900 else f"_to{a.wl_max}") + ("_nofold" if a.exclude_folded else "")
    meta, X, wb = load(a.spectra, a.summary, how, a.wl_max, a.exclude_folded)
    Xc = X - X.mean(0)
    print(f"{len(meta)} spectra x {X.shape[1]} bands ({tag})", flush=True)

    # ================= PCA =================
    pca = PCA(10).fit(Xc)
    T = pca.transform(Xc)
    ev = pca.explained_variance_ratio_
    pc_rows = []
    for k in range(5):
        for dpi in DPIS:
            sel = meta.dpi == dpi
            H, p = stats.kruskal(*[T[sel & (meta.series == g), k] for g in GROUPS])
            pc_rows.append(dict(PC=k + 1, test="groups (Kruskal-Wallis)", subset=dpi, stat=H, p=p))
        w = meta.assign(s=T[:, k]).pivot_table(index="id", columns="dpi", values="s").dropna()
        if len(DPIS) > 1:
            t0, t1 = DPIS[0], DPIS[-1]
            pc_rows.append(dict(PC=k + 1, test="time, paired (Wilcoxon)", subset=f"{t0}→{t1}, {len(w)} disks",
                                stat=np.median(w[t1] - w[t0]), p=stats.wilcoxon(w[t1], w[t0]).pvalue))
        if len(SESSIONS) > 1:
            H, p = stats.kruskal(*[T[meta.session == s, k] for s in SESSIONS])
            pc_rows.append(dict(PC=k + 1, test="session (Kruskal-Wallis)", subset=f"{len(SESSIONS)} sessions", stat=H, p=p))
    pcs = pd.DataFrame(pc_rows); pcs["p_holm"] = holm(pcs.p); pcs["explained_var"] = pcs.PC.map(lambda k: ev[k - 1])
    pcs.to_csv(out / f"pca_tests_{tag}.csv", index=False)
    pd.DataFrame(T[:, :5], columns=[f"PC{k}" for k in range(1, 6)]).join(meta).to_csv(out / f"pca_scores_{tag}.csv", index=False)

    fig = plt.figure(figsize=(17, 10))
    gs = fig.add_gridspec(2, 4)
    mk = {d: "o^sDvP<>hX*pd8H"[i % 15] for i, d in enumerate(DPIS)}  # cycles beyond 15 time points
    for j, (i1, i2) in enumerate([(0, 1), (0, 2)]):
        ax = fig.add_subplot(gs[0, j])
        for dpi in DPIS:
            for g in GROUPS:
                s = (meta.dpi == dpi) & (meta.series == g)
                ax.scatter(T[s, i1], T[s, i2], s=14, marker=mk[dpi], color=COLORS[g], alpha=0.65, lw=0,
                           label=f"{LABELS[g]}, {dpi}")
        ax.set(xlabel=f"PC{i1 + 1} ({ev[i1]:.0%})", ylabel=f"PC{i2 + 1} ({ev[i2]:.0%})", title="Scores by group (" + ", ".join(f"{m} {t}" for t, m in mk.items()) + ")")
        ax.grid(alpha=0.3)
        if j == 0:
            ax.legend(fontsize=6.5, ncol=1, loc="best")
    ax = fig.add_subplot(gs[0, 2])
    for s, c in SESSION_COLORS.items():
        sel = meta.session == s
        ax.scatter(T[sel, 0], T[sel, 1], s=12, color=c, alpha=0.6, lw=0, label=s)
    ax.set(xlabel=f"PC1 ({ev[0]:.0%})", ylabel=f"PC2 ({ev[1]:.0%})", title="Scores by scan session"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax = fig.add_subplot(gs[0, 3])
    ax.bar(range(1, 11), ev * 100, color="#2a78d6"); ax.plot(range(1, 11), np.cumsum(ev) * 100, "k.-", lw=1)
    ax.set(xlabel="PC", ylabel="% variance", title="Explained variance (bars) and cumulative"); ax.grid(alpha=0.3)
    ax = fig.add_subplot(gs[1, :2])
    for k, c in zip(range(4), ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]):
        ax.plot(wb, pca.components_[k], color=c, lw=1.8, label=f"PC{k + 1} ({ev[k]:.0%})")
    ax.axhline(0, color="0.5", lw=0.8)
    ax.set(xlabel="Wavelength (nm)", ylabel="loading", title="PCA loadings"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax = fig.add_subplot(gs[1, 2:])
    P = pcs.pivot_table(index="PC", columns=["test", "subset"], values="p_holm")
    im = ax.imshow(-np.log10(P.values.clip(1e-12)), cmap="Blues", vmin=0, vmax=8, aspect="auto")
    for i in range(P.shape[0]):
        for j in range(P.shape[1]):
            v = P.values[i, j]
            ax.text(j, i, f"{v:.1g}", ha="center", va="center", fontsize=8.5, color="white" if v < 1e-4 else "black")
    ax.set_xticks(range(P.shape[1]), [f"{t.split(' (')[0]}\n{s}" for t, s in P.columns], fontsize=8)
    ax.set_yticks(range(P.shape[0]), [f"PC{k}" for k in P.index])
    ax.set_title("Which PCs separate what? (Holm-corrected p)"); fig.colorbar(im, ax=ax, label="−log10 p", shrink=0.8)
    fig.suptitle(f"PCA of disk spectra, 400–{a.wl_max} nm ({'SNV-normalised' if a.snv else 'reflectance'}, mean-centred, n={len(meta)})", fontsize=13)
    fig.tight_layout(); fig.savefig(out / f"pca_{tag}.png", dpi=110); plt.close(fig)

    # ================= PLS-DA =================
    rows, models = [], {}
    y_all = meta.series.to_numpy(object)
    # CV groups: the disk id by default; with --cv-group REGEX, the unit captured from the sample name
    # (e.g. the leaf/genotype when several disks come from one leaf), so no leaf is in train and test at once.
    if a.cv_group:
        unit = meta["name"].str.extract(a.cv_group)[0]
        if unit.isna().any():
            raise SystemExit(f"--cv-group did not match: {meta['name'][unit.isna()].tolist()[:5]}")
        ids_all = pd.factorize(unit)[0]
        print(f"CV grouped by {unit.nunique()} units from --cv-group")
    else:
        ids_all = meta.id.values
    main_models = []
    for dpi in DPIS:
        s = (meta.dpi == dpi).values
        cnt = meta.series[s].value_counts()
        cls = [g for g in GROUPS if cnt.get(g, 0) >= MIN_CLASS]
        if len(cls) < 2:
            continue
        if len(cls) < len(GROUPS):
            print(f"{dpi}: groups with < {MIN_CLASS} disks left out of the group model: {[g for g in GROUPS if g not in cls]}")
        s = s & meta.series.isin(cls).values
        r, m, cm, _ = run_model(f"{len(cls)} groups, {dpi}", Xc[s], y_all[s], ids_all[s], cls)
        rows.append(r); models[r["model"]] = (m, cm, cls, s); main_models.append(r["model"])
    if len(DPIS) > 1:
        paired = meta.groupby("id").dpi.transform("nunique").eq(len(DPIS)).values
        tname = f"time {' vs '.join(DPIS)} (paired disks)"
        r, m, cm, _ = run_model(tname, Xc[paired], meta.dpi.to_numpy(object)[paired], ids_all[paired], DPIS)
        rows.append(r); models[r["model"]] = (m, cm, DPIS, paired); main_models.append(tname)
    # session check: same time point, different scan sessions. If this separates as well as time does,
    # the time effect is confounded with scan day.
    for dpi in DPIS:
        ss = [x for x in SESSIONS if x in set(meta.session[meta.dpi == dpi])]
        if len(ss) > 1:
            sess = (meta.dpi == dpi).values
            r, m, cm, _ = run_model(f"session check: {dpi}, {' vs '.join(ss)}", Xc[sess], meta.session.to_numpy(object)[sess],
                                    ids_all[sess], ss)
            rows.append(r)
    for title, A, B in CONTRASTS:
        for dpi in DPIS:
            s = ((meta.dpi == dpi) & meta.series.isin([A, B])).values
            cnt = meta.series[s].value_counts()
            if min(cnt.get(A, 0), cnt.get(B, 0)) < MIN_CLASS:
                rows.append(dict(model=f"{title}, {dpi}", note=f"skipped: < {MIN_CLASS} disks in a class ({cnt.get(A,0)} vs {cnt.get(B,0)})"))
                continue
            r, *_ = run_model(f"{title}, {dpi}", Xc[s], y_all[s], ids_all[s], [A, B])
            rows.append(r)
    res = pd.DataFrame(rows); res.to_csv(out / f"plsda_summary_{tag}.csv", index=False)

    # figure: scores, confusion matrices, VIP for the three main models
    fig, axes = plt.subplots(len(main_models), 3, figsize=(17, 4.7 * len(main_models)), squeeze=False)
    for row, name in zip(axes, main_models):
        m, cm, classes, sel = models[name]
        lab = meta.dpi.to_numpy(object)[sel] if classes == DPIS else y_all[sel]
        col = {**COLORS, **TIME_COLORS}
        t = m.x_scores_
        for c in classes:
            k = lab == c
            row[0].scatter(t[k, 0], t[k, 1] if t.shape[1] > 1 else np.zeros(k.sum()), s=14, color=col[c], alpha=0.65, lw=0,
                           label=LABELS.get(c, c))
        r_ = res[res.model == name].iloc[0]
        row[0].set(xlabel="LV1", ylabel="LV2", title=f"{name}\nPLS-DA scores ({int(r_.n_lv)} LV, fitted on all data)")
        row[0].legend(fontsize=7); row[0].grid(alpha=0.3)
        cmn = cm / cm.sum(1, keepdims=True)
        row[1].imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(classes)):
            for j in range(len(classes)):
                row[1].text(j, i, f"{cm[i, j]}\n{cmn[i, j]:.0%}", ha="center", va="center", fontsize=9,
                            color="white" if cmn[i, j] > 0.6 else "black")
        sh = [short(c) for c in classes]
        row[1].set_xticks(range(len(classes)), sh, fontsize=8); row[1].set_yticks(range(len(classes)), sh, fontsize=8)
        row[1].set(xlabel="predicted", ylabel="true",
                    title=f"Cross-validated confusion (nested CV)\nbalanced acc {r_.balanced_accuracy:.0%} vs chance {r_.chance:.0%}, perm p={r_.perm_p:.3f}")
        v = vip(m)
        row[2].plot(wb, v, color="#2a78d6", lw=1.6); row[2].axhline(1, color="#eb6834", ls="--", lw=1, label="VIP = 1")
        row[2].fill_between(wb, 1, v, where=v > 1, color="#2a78d6", alpha=0.2)
        row[2].set(xlabel="Wavelength (nm)", ylabel="VIP", title="Variable importance (VIP > 1 = important)")
        row[2].legend(fontsize=8); row[2].grid(alpha=0.3)
    fig.suptitle(f"PLS-DA ({'SNV-normalised' if a.snv else 'reflectance'} spectra, 400–{a.wl_max} nm)", fontsize=13)
    fig.tight_layout(); fig.savefig(out / f"plsda_{tag}.png", dpi=105); plt.close(fig)

    # figure: accuracy summary for all models
    fig, ax = plt.subplots(figsize=(11, 2 + 0.3 * len(res)))
    yy = np.arange(len(res))[::-1]
    ax.barh(yy, res.balanced_accuracy * 100, color=["#2a78d6" if p < 0.05 else "#b8b8b8" for p in res.perm_p], height=0.6)
    ax.scatter(res.null_95 * 100, yy, marker="|", s=250, color="black", label="95th pct of permutation null")
    ax.scatter(res.chance * 100, yy, marker="|", s=250, color="#eb6834", label="chance")
    for y_, (_, r_) in zip(yy, res.iterrows()):
        ax.text(r_.balanced_accuracy * 100 + 1, y_, f"{r_.balanced_accuracy:.0%}  p={r_.perm_p:.3f}", va="center", fontsize=8.5)
    ax.set_yticks(yy, res.model, fontsize=9); ax.set_xlim(0, 112)
    ax.set(xlabel="cross-validated balanced accuracy (%)", title="How well can the spectra tell the classes apart? (blue = beats permutation, p<0.05)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2); ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(out / f"plsda_summary_{tag}.png", dpi=110); plt.close(fig)

    pd.set_option("display.width", 220)
    print(pcs[pcs.PC <= 3].round(4).to_string())
    print(res[["model", "n", "n_lv", "balanced_accuracy", "chance", "null_95", "perm_p"]].round(3).to_string())

    from fold_note import flag_note_summary
    flag_note_summary(a.summary, set(meta.id), a.exclude_folded, out, f"pca_plsda ({tag})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("spectra"); p.add_argument("summary"); p.add_argument("outdir"); p.add_argument("--snv", action="store_true", help="same as --preproc snv")
    p.add_argument("--preproc", choices=["none", "snv", "snvdt"], default="none",
                   help="per-disk SNV or SNV+detrend (use the spectra_snv*.csv files for per-PIXEL SNV, with none)")
    p.add_argument("--exclude-folded", action="store_true", help="drop disks flagged folded in summary.csv")
    p.add_argument("--cv-group", default=None, help="regex with one capture group: CV unit from the sample name (e.g. the leaf)")
    p.add_argument("--wl-max", type=int, default=900, help="drop bands above this (e.g. 750 to exclude the NIR ripple)")
    main(p.parse_args())
