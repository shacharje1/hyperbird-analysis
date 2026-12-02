"""Exp5: the first scan (0 dpi = 1.5 h after inoculation + position in the ~5 h scan) and the first day (0->1 dpi).

1  Chance test. Every leaf carries all isolates, so isolates cannot have landed on 'weaker leaves'. What could still happen
   by accident is that, inside each leaf, the disks that received the virulent isolates were the ones with a given spectrum.
   Permutation: shuffle which disk of a leaf got which isolate (i.e. shuffle the first-scan values among the disks of the
   same leaf), 5,000 times, and ask how often the link between first-scan spectrum and later disease is as strong as observed.
   Statistic: mean over leaves of the within-leaf Spearman correlation between the first-scan value and hyphae at 10 dpi.
   Also done separately for the part that is NOT the isolate: within accession x isolate, across leaves (shuffle leaves).
2  First-scan value against hours since inoculation (1.5 h + scan time), leaf-centred, by isolate block.
3  Figure of the 0->1 dpi near-infrared change: Chardonnay disease / resistant disease / resistant defense.
Usage: exp5_first_day.py DISK_MEASURES.csv SPECTRA_MEAN.csv INDICES.csv SCAN_TIMES.csv OUTDIR
"""
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from design import TIMES

warnings.filterwarnings("ignore")
meas, sp_csv, ix_csv, st_csv, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], Path(sys.argv[5]); out.mkdir(parents=True, exist_ok=True)
rep = open(out / "first_day_report.txt", "w")


def P(*x):
    s = " ".join(str(v) for v in x); print(s); rep.write(s + "\n")


ISO = ["258", "281", "287", "288", "300", "301", "G19"]
ICOL = {"258": "#c0392b", "281": "#e67e22", "287": "#d4ac0d", "288": "#2a78d6", "300": "#4bb5c9", "301": "#7a7a7a", "G19": "#1baf7a"}
SC, WC, CC = "#c0392b", "#2a78d6", "#6b3fa0"
m = pd.read_csv(meas, dtype={"cond": str}).set_index("id")
m["cls"] = np.where(m.hyphae_10dpi >= 50, "disease", np.where(m.hyphae_10dpi < 25, "defense", "mid"))
d = pd.read_csv(ix_csv, dtype={"cond": str}); d = d[d.id.isin(m.index)]
sp = pd.read_csv(sp_csv); wl = sp.columns[5:].astype(float).values
S = d[["folder", "name", "id", "dpi"]].merge(sp.drop(columns=["group", "cond", "rep"]), on=["folder", "name"])
X = {tp: pd.DataFrame(S[S.dpi == tp].iloc[:, 4:].values.astype(float), index=S[S.dpi == tp].id.values) for tp in TIMES}
band = lambda tp, lo, hi: X[tp].iloc[:, np.where((wl >= lo) & (wl <= hi))[0]].mean(1)
t0, t1 = TIMES[0], TIMES[1]
F = m[["group", "cond", "leaf", "cls", "hyphae_10dpi", "spores_10dpi"]].copy()
F["NIR0"] = band(t0, 760, 880); F["VIS0"] = band(t0, 580, 660); F["NIR1"] = band(t1, 760, 880)
i0 = d[d.dpi == t0].set_index("id")
for c in ("CIgreen", "NDVI", "ARI", "a*"):
    F[c + "0"] = i0[c]
F["dNIR"] = F.NIR1 - F.NIR0
st = pd.read_csv(st_csv); st0 = st[st.folder.str.contains("0dpi")].copy(); st0["id"] = st0.name.str.extract(r"^(\d+)").astype(int)
F["hours"] = 1.5 + st0.set_index("id")["min"].reindex(F.index) / 60
res = F.group != "Chardonnay"
rng = np.random.default_rng(1)

# ---------- 1. chance tests
def perm(df, var, by, n=5000):
    """Mean within-group Spearman rho (rank both variables inside the group, then Pearson); null shuffles v inside groups."""
    df = df.dropna(subset=[var, "hyphae_10dpi"])
    gs = []
    for _, x in df.groupby(by):
        if len(x) >= 4 and np.ptp(x.hyphae_10dpi.values) > 0 and np.ptp(x[var].values) > 0:
            rv, ry = stats.rankdata(x[var].values), stats.rankdata(x.hyphae_10dpi.values)
            gs.append(((rv - rv.mean()) / rv.std(), (ry - ry.mean()) / ry.std()))
    obs = np.mean([(a_ * b_).mean() for a_, b_ in gs])
    null = np.array([np.mean([(rng.permutation(a_) * b_).mean() for a_, b_ in gs]) for _ in range(n)])
    return obs, len(gs), (np.sum(np.abs(null) >= abs(obs)) + 1) / (n + 1), null.std()


P("1. Could the link between the first scan and later disease be an accident of which disk got which isolate?")
P("   Every leaf carries all isolates, so 'virulent isolates on weaker leaves' cannot happen at the leaf level by design.")
P("   (a) inside each leaf: first-scan value vs hyphae at 10 dpi across the leaf's disks; null = shuffle disks within the leaf")
rows = []
for scope, sel in (("resistant vines", res), ("resistant vines, without 258", res & (F.cond != "258")), ("Karadzhandal", F.group == "Karadzhandal"),
                   ("Chardonnay", F.group == "Chardonnay")):
    for var in ("NIR0", "CIgreen0", "NDVI0", "ARI0", "VIS0"):
        o, nb, pv, sd = perm(F[sel], var, "leaf")
        rows.append(dict(test="within leaf (isolate assignment)", scope=scope, variable=var, n_units=nb, mean_rho=o, z=o / sd, p_perm=pv))
P(pd.DataFrame(rows).round(4).to_string(index=False))
P("\n   (b) inside each accession x isolate (same isolate, different leaves): null = shuffle leaves within the cell")
rows2 = []
F["cell"] = F.group + "|" + F.cond
for scope, sel in (("resistant vines", res), ("Chardonnay", F.group == "Chardonnay")):
    for var in ("NIR0", "CIgreen0", "NDVI0", "ARI0", "VIS0"):
        o, nb, pv, sd = perm(F[sel], var, "cell")
        rows2.append(dict(test="within accession x isolate (leaf)", scope=scope, variable=var, n_units=nb, mean_rho=o, z=o / sd, p_perm=pv))
P(pd.DataFrame(rows2).round(4).to_string(index=False))
pd.DataFrame(rows + rows2).to_csv(out / "chance_tests.csv", index=False)

# ---------- 2. hours since inoculation
P("\n2. First scan against time since inoculation (1.5 h + position in the scan). Leaf-centred values, main isolate blocks (id <= 280)")
G = F[F.index <= 280].copy()
for v in ("NIR0", "CIgreen0"):
    G[v + "_c"] = G[v] - G.groupby("leaf")[v].transform("mean")
tb = G.groupby("cond").agg(hours=("hours", "mean"), NIR_c=("NIR0_c", "mean"), CIgreen_c=("CIgreen0_c", "mean"), hyphae_10dpi=("hyphae_10dpi", "mean")).reindex(ISO)
P(tb.round(3).to_string())
for v in ("NIR0_c", "CIgreen0_c"):
    r = stats.spearmanr(G.hours, G[v], nan_policy="omit"); P(f"   {v} vs hours since inoculation: rho={r[0]:+.2f} p={r[1]:.2g}")
T = F[(F.index > 280)]
P(f"   Disks scanned at the very end of the tray (ids > 280; Olmo / Sochal x 258, 281, 288, 300; {T.hours.min():.1f}-{T.hours.max():.1f} h after inoculation) vs the same accession x isolate in its main block:")
for iso in ("258", "281", "288", "300"):
    for v in ("CIgreen0", "NIR0"):
        a_ = F[(F.index > 280) & (F.cond == iso)][v].dropna(); b_ = F[(F.index <= 280) & (F.cond == iso) & F.group.isin(["OlmoO35-11", "SochalKaraKash"])][v].dropna()
        if len(a_) >= 2 and len(b_) >= 2:
            P(f"      {iso} {v:9s} end-of-tray {a_.mean():.3f} (n={len(a_)})   main block {b_.mean():.3f} (n={len(b_)})   p={stats.mannwhitneyu(a_, b_)[1]:.2g}")

# ---------- 3. figure of the 0->1 dpi near-infrared change
grp = {"Chardonnay,\ndisease": (F.group == "Chardonnay") & (F.cls == "disease"), "resistant vines,\ndisease": res & (F.cls == "disease"),
       "resistant vines,\ndefense": res & (F.cls == "defense")}
gcol = dict(zip(grp, (CC, SC, WC)))
fig, axs = plt.subplots(2, 3, figsize=(15, 8.2))
ax = axs[0, 0]
ids = X[t1].index.intersection(X[t0].index); D = X[t1].loc[ids] - X[t0].loc[ids]
for gname, sel in grp.items():
    ii = ids.intersection(F.index[sel]); mu, se = D.loc[ii].mean(0).values, D.loc[ii].sem(0).values
    ax.plot(wl, mu, color=gcol[gname], lw=1.4, label=gname.replace("\n", " ") + f" (n={len(ii)})"); ax.fill_between(wl, mu - se, mu + se, color=gcol[gname], alpha=0.18, lw=0)
ax.axhline(0, color="k", lw=0.5); ax.axvspan(760, 880, color="#eee", zorder=0); ax.legend(fontsize=7.5, frameon=False, loc="lower left")
ax.set_xlabel("wavelength (nm)"); ax.set_ylabel("change in reflectance, 0→1 dpi"); ax.set_title("A. change spectrum (grey band = near-infrared 760–880 nm)", fontsize=9.5)

ax = axs[0, 1]
for k, (gname, sel) in enumerate(grp.items()):
    v = F.dNIR[sel].dropna(); ax.scatter(k + rng.uniform(-0.18, 0.18, len(v)), v, s=9, color=gcol[gname], alpha=0.45, lw=0)
    ax.boxplot(v, positions=[k], widths=0.5, showfliers=False, medianprops=dict(color="k"))
    ax.text(k, ax.get_ylim()[1], "", ha="center")
    P(f"\n3. 0->1 dpi NIR change, {gname.replace(chr(10), ' ')}: mean {v.mean():+.4f}, median {v.median():+.4f}, n={len(v)}") if k == 0 else P(f"   {gname.replace(chr(10), ' ')}: mean {v.mean():+.4f}, median {v.median():+.4f}, n={len(v)}")
g3 = [F.dNIR[s].dropna() for s in grp.values()]
P(f"   Mann-Whitney: resistant defense vs resistant disease p={stats.mannwhitneyu(g3[2], g3[1])[1]:.2g};  defense vs Chardonnay p={stats.mannwhitneyu(g3[2], g3[0])[1]:.2g};  resistant disease vs Chardonnay p={stats.mannwhitneyu(g3[1], g3[0])[1]:.2g}")
ax.axhline(0, color="k", lw=0.5); ax.set_xticks(range(3)); ax.set_xticklabels(list(grp), fontsize=8.5); ax.set_ylabel("change in near-infrared reflectance, 0→1 dpi")
ax.set_title("B. every disk", fontsize=9.5)

ax = axs[0, 2]; vines = [g for g in sorted(F.group.unique())]
for k, g in enumerate(vines):
    for off, c, col in ((-0.2, "disease", SC), (0.2, "defense", WC)):
        v = F.dNIR[(F.group == g) & (F.cls == c)].dropna()
        if len(v) >= 3:
            ax.bar(k + off, v.mean(), 0.38, yerr=v.sem(), color=col, capsize=2, label=c if k == 1 else None); ax.text(k + off, 0.0006, f"{len(v)}", ha="center", fontsize=6.5)
ax.axhline(0, color="k", lw=0.5); ax.set_xticks(range(len(vines))); ax.set_xticklabels([v[:11] for v in vines], fontsize=8); ax.legend(fontsize=8, frameon=False, loc="lower left")
ax.set_ylabel("change in near-infrared, 0→1 dpi (mean ± SE)"); ax.set_title("C. per vine (number of disks above bars)", fontsize=9.5)

ax = axs[1, 0]
Fr = F[res]
for k, iso in enumerate(ISO):
    for off, c, mk in ((-0.2, "disease", "o"), (0.2, "defense", "s")):
        v = Fr.dNIR[(Fr.cond == iso) & (Fr.cls == c)].dropna()
        if len(v) >= 3:
            ax.errorbar(k + off, v.mean(), v.sem(), color=SC if c == "disease" else WC, marker=mk, ms=6, capsize=2); ax.text(k + off, v.mean() + v.sem() + 0.0006, f"{len(v)}", ha="center", fontsize=6.5)
ax.axhline(0, color="k", lw=0.5); ax.set_xticks(range(len(ISO))); ax.set_xticklabels(ISO); ax.set_xlabel("isolate (scan order, left = first)")
ax.set_ylabel("change in near-infrared, 0→1 dpi"); ax.set_title("D. resistant vines, by isolate: disease (red ●) vs defense (blue ■)", fontsize=9.5)

ax = axs[1, 1]
for label, Fk, x0 in (("all isolates", F, 0), ("without 258", F[F.cond != "258"], 1)):
    kk = Fk[(Fk.cls != "mid")].dropna(subset=["dNIR"]); w = kk.groupby(["leaf", "cls"]).dNIR.mean().unstack().dropna()
    dfn = w.disease - w.defense; t_, pv = stats.ttest_1samp(dfn, 0); wp = stats.wilcoxon(dfn)[1]
    ax.scatter(x0 + rng.uniform(-0.12, 0.12, len(dfn)), dfn, s=22, color="#555", alpha=0.7, lw=0); ax.errorbar(x0 + 0.3, dfn.mean(), dfn.sem(), color="k", marker="D", capsize=3)
    ax.text(x0, ax.get_ylim()[0], "", ha="center")
    P(f"   same leaf, disease minus defense, {label}: mean {dfn.mean():+.4f} ± {dfn.sem():.4f}, {len(dfn)} leaves, {int((dfn > 0).sum())} positive; t-test p={pv:.3g}, Wilcoxon p={wp:.3g}")
    ax.annotate(f"{len(dfn)} leaves\n{int((dfn > 0).sum())} above 0\np={pv:.2g}", (x0 + 0.3, dfn.mean()), xytext=(x0 + 0.38, dfn.mean() + 0.006), fontsize=7.5)
ax.axhline(0, color="k", lw=0.5); ax.set_xticks([0, 1]); ax.set_xticklabels(["all isolates", "without isolate 258"]); ax.set_xlim(-0.5, 1.9)
ax.set_ylabel("disease − defense on the same leaf:\nchange in near-infrared, 0→1 dpi"); ax.set_title("E. same-leaf comparison (one point per leaf)", fontsize=9.5)

ax = axs[1, 2]
Fr = F[res & F.dNIR.notna()]
ax.scatter(Fr.hyphae_10dpi, Fr.dNIR, s=12, c=[ICOL[c] for c in Fr.cond], alpha=0.7, lw=0)
r = stats.spearmanr(Fr.hyphae_10dpi, Fr.dNIR); fc = Fr.dNIR - Fr.groupby("leaf").dNIR.transform("mean"); hc = Fr.hyphae_10dpi - Fr.groupby("leaf").hyphae_10dpi.transform("mean"); r2 = stats.spearmanr(hc, fc)
P(f"   resistant vines, NIR change 0->1 vs hyphae at 10 dpi: rho={r[0]:+.2f} (p={r[1]:.2g}); within leaf rho={r2[0]:+.2f} (p={r2[1]:.2g})")
for iso in ISO:
    ax.scatter([], [], color=ICOL[iso], s=14, label=iso)
ax.axhline(0, color="k", lw=0.5); ax.legend(fontsize=7, frameon=False, ncol=4, loc="lower right", title="isolate", title_fontsize=7)
ax.set_xlabel("hyphae at 10 dpi (%)"); ax.set_ylabel("change in near-infrared, 0→1 dpi"); ax.set_title(f"F. resistant vines, every disk (ρ = {r[0]:+.2f}; within leaf {r2[0]:+.2f})", fontsize=9.5)
fig.suptitle("Exp5 – the near-infrared drop in the first day after inoculation (0 dpi scan = 1.5–6.5 h after inoculation → 1 dpi scan)", fontsize=11)
fig.tight_layout(); fig.savefig(out / "nir_drop_first_day.png", dpi=140); plt.close(fig)

# hours figure
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, v, lab in zip(axs, ("NIR0_c", "CIgreen0_c"), ("near-infrared reflectance", "CIgreen")):
    for iso in ISO:
        s = G[G.cond == iso]; ax.scatter(s.hours, s[v], s=9, color=ICOL[iso], alpha=0.5, lw=0)
        ax.errorbar(s.hours.mean(), s[v].mean(), s[v].sem(), color=ICOL[iso], marker="D", ms=7, mec="k", capsize=3, label=iso)
    ax.axhline(0, color="k", lw=0.5); ax.set_xlabel("hours since inoculation at the first scan"); ax.set_ylabel(f"{lab} at first scan,\nminus the leaf mean")
axs[0].legend(fontsize=7, frameon=False, ncol=4, title="isolate block", title_fontsize=7)
fig.suptitle("Exp5 – first scan vs time since inoculation: each isolate was scanned as one block (diamonds = block mean ± SE)", fontsize=10)
fig.tight_layout(); fig.savefig(out / "first_scan_vs_hours.png", dpi=140); plt.close(fig)
rep.close()
