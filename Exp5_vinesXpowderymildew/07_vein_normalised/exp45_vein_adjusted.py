"""Does the spectral signal of defence vs disease survive after normalising for leaf veins?

Per genotype, per experiment:
  severity index = per-disk slope of BlackBird hyphae % over 1-10 dpi (from exp45_genotype_perday load()).
  vein measure   = vein_len (vein skeleton length per 1000 px, 0 dpi NDVI map, leaf_traits/leaf_traits_0dpi.csv).
Four versions of the severity-spectrum correlation (Spearman, per feature x column, within genotype):
  raw      severity as is
  iso      severity with isolate means removed (OLS residual on isolate)              -> "same genotype + isolate"
  vein     severity residual on isolate + vein_len (what the user asked: severity normalised for veins)
  partial  feature AND severity both residualised on isolate + vein_len (does the spectrum add anything beyond veins?)
Grouping: within genotype, top vs bottom third of the vein-adjusted severity ("more / less diseased than its veins
predict"); mean +- SE of key features on each dpi.
Out (vein_adjusted/): rho_versions.csv, counts.csv, vein_vs_spectra.csv, fig_vein_rho_compare.png,
     fig_vein_counts.png, fig_vein_groups_levels.png
Usage: exp45_vein_adjusted.py OUT
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

SA = Path("/path/to/analysis/Exp5_analysis")
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
argv = sys.argv; sys.argv = [argv[0], str(out)]
src = open(SA / "exp45_genotype_perday.py").read(); src = src[:src.index("rows = []")]
ns = {}; exec(compile(src.replace("out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)", "out = None"), "perday", "exec"), ns)
DATA = {e: ns["load"](r) for e, r in ns["EXP"].items()}
LT = pd.read_csv(SA / "leaf_traits/leaf_traits_0dpi.csv")
VINES = ["Karadzhandal", "LateVavilov", "OlmoO35-11", "SochalKaraKash", "Chardonnay"]
T = ["0 dpi", "1 dpi", "2 dpi", "3 dpi", "6 dpi"]; TN = [0, 1, 2, 3, 6]
COLS = T + ["Δ0→1", "Δ0→2", "Δ0→3", "Δ0→6"]
VEIN = "vein_len"


def resid(y, X):
    """OLS residual of y on design X (rows with NaN -> NaN)."""
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    r = np.full(len(y), np.nan)
    if ok.sum() > X.shape[1] + 3:
        b, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None); r[ok] = y[ok] - X[ok] @ b
    return r


rows, vv, SEVADJ = [], [], {}
for e, (m, F) in DATA.items():
    lt = LT[LT.exp == e].set_index("id")
    m = m.join(lt[[VEIN]], how="left")
    for v in VINES:
        d = m[(m.group == v) & m.rate.notna() & m[VEIN].notna()]
        iso = pd.get_dummies(d.cond, dtype=float).values
        Xi = iso; Xv = np.column_stack([iso, d[VEIN].values])
        sev = {"raw": d.rate.values, "iso": resid(d.rate.values, Xi), "vein": resid(d.rate.values, Xv)}
        SEVADJ[(e, v)] = pd.Series(sev["vein"], index=d.index)
        # how much of severity (after isolate) do veins explain
        r2 = 1 - np.nanvar(sev["vein"]) / np.nanvar(sev["iso"])
        for c in COLS:
            X = F[c].reindex(d.index)
            for f in X.columns:
                x = X[f].values.astype(float)
                if np.isfinite(x).sum() < 12 or np.nanstd(x) == 0: continue
                r = dict(exp=e, vine=v, column=c, feature=f, n=int(np.isfinite(x).sum()), vein_r2=r2)
                for k, y in sev.items():
                    ok = np.isfinite(x) & np.isfinite(y); r[f"rho_{k}"], r[f"p_{k}"] = stats.spearmanr(x[ok], y[ok])
                xp = resid(x, Xv); ok = np.isfinite(xp) & np.isfinite(sev["vein"])
                r["rho_partial"], r["p_partial"] = stats.spearmanr(xp[ok], sev["vein"][ok])
                rows.append(r)
                if c == "0 dpi":
                    xi = resid(x, Xi); vi = resid(d[VEIN].values, Xi); ok = np.isfinite(xi) & np.isfinite(vi)
                    vv.append(dict(exp=e, vine=v, feature=f, rho_vein_feature=stats.spearmanr(xi[ok], vi[ok])[0]))
R = pd.DataFrame(rows); R.to_csv(out / "rho_versions.csv", index=False)
VV = pd.DataFrame(vv); VV.to_csv(out / "vein_vs_spectra.csv", index=False)

# counts of features p < 0.05 per version
K = ["raw", "iso", "vein", "partial"]
C = R.groupby(["exp", "vine", "column"]).apply(lambda g: pd.Series({k: int((g[f"p_{k}"] < 0.05).sum()) for k in K})).reset_index()
C.to_csv(out / "counts.csv", index=False)

pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
print("\nShare of severity variance (after isolate) explained by vein_len:")
print(R.groupby(["exp", "vine"]).vein_r2.first().round(2).unstack(0).to_string())
print("\nrho of vein_len with key 0 dpi features (after isolate):")
print(VV[VV.feature.isin(["R855", "CIgreen", "dR745", "VOG2", "dR825", "PRIn", "NDVI", "dR555", "R715"])].pivot_table(
    index="feature", columns=["vine", "exp"], values="rho_vein_feature").round(2).to_string())
KEY = ["R855", "dR745", "CIgreen", "VOG2", "dR825", "dR555", "PRIn", "R715"]
print("\nKey features, rho by version (raw / iso / vein-adjusted severity / partial):")
for c in ["0 dpi", "6 dpi", "Δ0→2", "Δ0→6"]:
    x = R[(R.column == c) & R.feature.isin(KEY)]
    x = x.assign(s=x.rho_raw.round(2).astype(str) + " / " + x.rho_iso.round(2).astype(str) + " / " + x.rho_vein.round(2).astype(str) + " / " + x.rho_partial.round(2).astype(str))
    print(f"\n-- {c}"); print(x.pivot_table(index="feature", columns=["vine", "exp"], values="s", aggfunc="first").to_string())
print("\nFeatures with p < 0.05 (sum over the 4 resistant genotypes), per column and version:")
print(C[C.vine != "Chardonnay"].groupby(["exp", "column"])[K].sum().to_string())

# ---------- figures
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
ECOL = {"Exp4": "#1baf7a", "Exp5": "#6250d6"}; ELS = {"Exp4": "-", "Exp5": "--"}
SCOL = {"high": "#eb6834", "low": "#2a78d6"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "savefig.facecolor": SURF, "axes.titleweight": "bold", "axes.titlesize": 9.5, "legend.frameon": False})

# 1) scatter: rho iso (same genotype + isolate) vs rho with vein-adjusted severity, every feature x column
fig, axs = plt.subplots(1, 2, figsize=(13, 6))
for ax, (k, lab) in zip(axs, [("vein", "severity normalised for veins"), ("partial", "partial (feature and severity both adjusted for veins)")]):
    x = R[R.vine != "Chardonnay"]
    for e in ("Exp4", "Exp5"):
        y = x[x.exp == e]
        ax.scatter(y.rho_iso, y[f"rho_{k}"], s=3, alpha=0.25, color=ECOL[e], lw=0, label=e)
    ax.plot([-1, 1], [-1, 1], color=INK2, lw=0.8); ax.axhline(0, color=GRID); ax.axvline(0, color=GRID)
    ax.set_xlim(-0.9, 0.9); ax.set_ylim(-0.9, 0.9)
    ax.set_xlabel("ρ with severity (genotype + isolate removed)"); ax.set_ylabel(f"ρ with {lab}")
    ax.set_title(f"After vein adjustment: {lab}", loc="left")
    sl = np.polyfit(x.rho_iso, x[f"rho_{k}"], 1)[0]
    ax.text(0.02, 0.97, f"slope {sl:.2f} (1 = unchanged)", transform=ax.transAxes, va="top", color=INK2)
    ax.legend(markerscale=4, loc="lower right")
fig.suptitle("Every feature × day × resistant genotype: correlation with severity before and after normalising for vein density",
             x=0.01, ha="left", fontweight="bold")
fig.tight_layout(); fig.savefig(out / "fig_vein_rho_compare.png", dpi=130); plt.close(fig)

# 2) counts per genotype, column, version
fig, axs = plt.subplots(2, 5, figsize=(19, 7), sharey="row")
VC = {"raw": "#b8b6af", "iso": "#52514e", "vein": "#eb6834", "partial": "#2a78d6"}
VL = {"raw": "raw severity", "iso": "+ isolate removed", "vein": "+ veins removed (severity)", "partial": "+ veins removed (both)"}
for i, e in enumerate(("Exp4", "Exp5")):
    for j, v in enumerate(VINES):
        ax = axs[i, j]; x = C[(C.exp == e) & (C.vine == v)].set_index("column").reindex(COLS)
        w = 0.2
        for q, k in enumerate(K):
            ax.bar(np.arange(len(COLS)) + (q - 1.5) * w, x[k], width=w * 0.9, color=VC[k], label=VL[k])
        ax.set_xticks(range(len(COLS))); ax.set_xticklabels([c.replace(" dpi", "") for c in COLS], fontsize=7.5)
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.set_title(f"{v} · {e}", loc="left")
        if j == 0: ax.set_ylabel("features with p < 0.05\n(of 167)")
axs[0, 0].legend(fontsize=7.5, loc="upper left")
fig.suptitle("How many spectral features track severity, before and after normalising for veins (level on 0–6 dpi; change 0→1…0→6)",
             x=0.01, ha="left", fontweight="bold")
fig.tight_layout(); fig.savefig(out / "fig_vein_counts.png", dpi=125); plt.close(fig)

# 3) groups by vein-adjusted severity: top vs bottom third within genotype
FEAT = [("R855", "NIR (R855)"), ("dR745", "red-edge slope (dR745)"), ("CIgreen", "CIgreen"), ("dR825", "NIR-plateau slope (dR825)"),
        ("dR555", "green slope (dR555)"), ("PRIn", "PRIn")]
fig, axs = plt.subplots(len(FEAT), len(VINES), figsize=(19, 20))
for j, v in enumerate(VINES):
    for i, (f, lab) in enumerate(FEAT):
        ax = axs[i, j]
        for e, (m, F) in DATA.items():
            s = SEVADJ[(e, v)].dropna()
            lo, hi = s.quantile([1 / 3, 2 / 3])
            for g, ids in (("high", s.index[s >= hi]), ("low", s.index[s <= lo])):
                mu = [F[t][f].reindex(ids).mean() for t in T]; se = [F[t][f].reindex(ids).sem() for t in T]
                mu, se = np.array(mu), np.array(se)
                ax.plot(TN, mu, color=SCOL[g], ls=ELS[e], lw=1.8, marker="o", ms=3.5, label=f"{e} {g} (n={len(ids)})")
                ax.fill_between(TN, mu - se, mu + se, color=SCOL[g], alpha=0.12, lw=0)
        ax.set_xticks(TN); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        if i == 0: ax.set_title(v, loc="left", fontsize=11)
        if j == 0: ax.set_ylabel(f"{lab}\nvalue")
        if i == len(FEAT) - 1: ax.set_xlabel("dpi")
        ax.legend(fontsize=6.5, loc="best")
fig.suptitle("Groups by vein-normalised severity: top third (more disease than isolate + veins predict) vs bottom third, within genotype",
             x=0.01, y=0.995, ha="left", fontsize=12, fontweight="bold")
fig.text(0.01, 0.003, "Vein-normalised severity = residual of the hyphae progress rate on isolate + vein density (vein_len), per genotype and experiment. "
         "Orange = top third, blue = bottom third; solid Exp4, dashed Exp5; mean ± SE.", fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0.01, 1, 0.975)); fig.savefig(out / "fig_vein_groups_levels.png", dpi=120); plt.close(fig)
print("ok")
