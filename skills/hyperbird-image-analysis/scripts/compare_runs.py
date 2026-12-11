"""Do the preliminary results (HyperBird spectra) hold in the final run (our pixel pipeline)?
Compares two run_downstream.sh output folders step by step and writes A_vs_B/ (CSV tables + summary.md).
Disks are matched by name; agreement is computed on disks present in both runs, and the disks that only the
final run has (HyperBird segmentation failures) are reported separately.
Usage: compare_runs.py PRELIM_DIR FINAL_DIR OUTDIR [--summary FINAL_SUMMARY.csv]   (summary adds glare/fold flags)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score


def rd(p, **kw):
    p = Path(p)
    return pd.read_csv(p, **kw) if p.exists() else None


def main(a):
    A, B, out = Path(a.prelim), Path(a.final), Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    md = [f"# Do the preliminary results hold?\n\nPreliminary: `{A}`  \nFinal: `{B}`\n"]
    flags = None
    if a.summary and Path(a.summary).exists():
        s = pd.read_csv(a.summary)
        s["disk"] = s["name"].str.split("_", n=1).str[1].str.replace("sKarad_", "", regex=False)
        agg = {c: "mean" for c in ("frac_offangle", "saturated_px") if c in s}
        if "folded" in s: agg["folded"] = "sum"
        flags = s.groupby("disk").agg(agg) if agg else None

    # 1. TS-like / opposite categories
    ca, cb = rd(A / "per_index/ts_like_vs_opposite.csv"), rd(B / "per_index/ts_like_vs_opposite.csv")
    if ca is not None and cb is not None:
        m = ca.merge(cb, on="disk", suffixes=("_prelim", "_final"), how="outer")
        both = m.dropna(subset=["category_prelim", "category_final"])
        agree = (both.category_prelim == both.category_final).mean()
        kap = cohen_kappa_score(both.category_prelim, both.category_final)
        strong = both[both.strength_prelim == "strong"]
        held = (strong.category_prelim == strong.category_final).mean() if len(strong) else np.nan
        if flags is not None:
            m = m.merge(flags, left_on="disk", right_index=True, how="left")
        m.to_csv(out / "ts_like_categories.csv", index=False)
        md.append(f"## 1. Like TS / opposite (per-index trends)\n- same category: {agree:.0%} of {len(both)} disks (Cohen's kappa {kap:.2f})\n"
                  f"- strong preliminary calls that kept their category: {held:.0%} ({int((strong.category_prelim == strong.category_final).sum())}/{len(strong)})\n")
        md.append(pd.crosstab(both.category_prelim, both.category_final).to_markdown() + "\n")
        for _, r in strong.iterrows():
            md.append(f"- {r.disk}: prelim {r.category_prelim} ({int(r.n_ts_way_prelim)} TS-way/{int(r.n_opposite_prelim)} opp) -> final "
                      f"{r.category_final} ({int(r.n_ts_way_final)}/{int(r.n_opposite_final)}), {r.strength_final or 'not strong'}")
        new = m[m.category_prelim.isna() | (m.n_timepoints_prelim.fillna(0) < 5)]
        if len(new):
            md.append("\nDisks that were missing or incomplete in the preliminary run: " +
                      ", ".join(f"{r.disk} -> {r.category_final}{' (strong)' if r.strength_final == 'strong' else ''}" for _, r in new.iterrows()))
        md.append("")

    # 2. TS position per index
    sa, sb = rd(A / "per_index/per_index_summary.csv"), rd(B / "per_index/per_index_summary.csv")
    if sa is not None and sb is not None:
        cols = [c for c in sa.columns if c.endswith("pct")] + [c for c in sa.columns if c.startswith("r 0.5")] + ["above", "close", "below", "spread 10/0.5", "trend up", "trend down"]
        cols = [c for c in cols if c in sb.columns]
        t = sa.set_index("index")[cols].join(sb.set_index("index")[cols], lsuffix=" prelim", rsuffix=" final")
        t = t[[f"{c} {s}" for c in cols for s in ("prelim", "final")]]
        t.to_csv(out / "per_index_summary_compare.csv")
        md.append("## 2. Each index: TS percentile early/late, persistence, sides\n" + t.to_markdown() + "\n")

    # 3. per-index firm sides agreement
    pa, pb = rd(A / "per_index/per_index_sides.csv", index_col=0), rd(B / "per_index/per_index_sides.csv", index_col=0)
    if pa is not None and pb is not None:
        rows = []
        for ix in pa.columns:
            j = pd.concat([pa[ix], pb[ix]], axis=1, keys=["a", "b"]).dropna()
            firm = j[j.a.str.contains("firm") & j.b.str.contains("firm")]
            rows.append(dict(index=ix, n=len(j), same_side_all=round((j.a == j.b).mean(), 2),
                             firm_both=len(firm), firm_flipped=int((firm.a != firm.b).sum())))
        R = pd.DataFrame(rows); R.to_csv(out / "per_index_sides_agreement.csv", index=False)
        md.append("## 3. Firm sides per index (0.5-3 dpi)\n" + R.to_markdown(index=False) +
                  "\n(firm_flipped = disks firmly above in one run and firmly below in the other)\n")

    # 4. spectral-shape axis-1 sides and trends
    xa, xb = rd(A / "sides/sides_spectral_shape_axis1.csv", index_col=0), rd(B / "sides/sides_spectral_shape_axis1.csv", index_col=0)
    if xa is not None and xb is not None:
        j = xa[["early_mean_pos", "early_side", "trend"]].join(xb[["early_mean_pos", "early_side", "trend"]], lsuffix="_prelim", rsuffix="_final", how="outer")
        jj = j.dropna(subset=["early_mean_pos_prelim", "early_mean_pos_final"])
        r = spearmanr(jj.early_mean_pos_prelim, jj.early_mean_pos_final)[0]
        j.to_csv(out / "spectral_axis1_sides.csv")
        md.append(f"## 4. Spectral shape, main axis\n- early position rank r prelim vs final: {r:.2f} (n={len(jj)})\n"
                  f"- same early side: {(jj.early_side_prelim == jj.early_side_final).mean():.0%}\n")
        md.append(pd.crosstab(jj.early_side_prelim, jj.early_side_final).to_markdown() + "\n")

    # 5. grouping significance and persistence
    ga, gb = rd(A / "groups/significance_structure.csv"), rd(B / "groups/significance_structure.csv")
    if ga is not None and gb is not None:
        g = ga.merge(gb, on=["features", "dpi"], suffixes=(" prelim", " final"))[["features", "dpi", "k prelim", "k final", "p prelim", "p final"]]
        g.to_csv(out / "group_structure.csv", index=False)
        md.append("## 5. Real group structure? (p vs no-group null)\n" + g.to_markdown(index=False) + "\n")
    ha, hb = rd(A / "groups/significance_persistence.csv"), rd(B / "groups/significance_persistence.csv")
    if ha is not None and hb is not None:
        h = ha.merge(hb, on=["features", "from_dpi", "to_dpi"], suffixes=(" prelim", " final"))
        h = h[h.from_dpi.astype(str) == "0.5"][["features", "to_dpi", "ARI prelim", "ARI final", "p prelim", "p final"]]
        h.to_csv(out / "group_persistence.csv", index=False)
        md.append("## 6. Does the split from 0.5 dpi persist?\n" + h.to_markdown(index=False) + "\n")

    # 7. axis persistence
    aa, ab = rd(A / "axes/axis_persistence.csv"), rd(B / "axes/axis_persistence.csv")
    if aa is not None and ab is not None:
        c = ["features", "axis", "var_pct", "peak", "r 0.5->1", "r 0.5->3", "r 0.5->10"]
        ax = aa[c].merge(ab[c], on=["features", "axis"], suffixes=(" prelim", " final"))
        ax.to_csv(out / "axis_persistence.csv", index=False)
        md.append("## 7. Persistent axes (note: axes are refitted, so compare peaks before comparing r)\n" + ax.to_markdown(index=False) + "\n")

    # 8. disease-likeness score and early prediction
    da, db = rd(A / "disease/disease_score.csv"), rd(B / "disease/disease_score.csv")
    if da is not None and db is not None:
        for d_ in (da, db):
            d_["disk"] = d_["name"].str.split("_", n=1).str[1]
        j = da.merge(db, on=["disk", "t"], suffixes=("_a", "_b"))
        lines = [f"- {t:g} dpi: r = {spearmanr(g.score_a, g.score_b)[0]:.2f} (n={len(g)})" for t, g in ((t, g.dropna(subset=["score_a", "score_b"])) for t, g in j.groupby("t")) if len(g) > 5 and g.score_a.std() > 0]
        md.append("## 8. TS-direction disease score, prelim vs final (rank r per time point)\n" + "\n".join(lines) + "\n")
    ea, eb = rd(A / "early/early_to_late_plsr.csv"), rd(B / "early/early_to_late_plsr.csv")
    if ea is not None and eb is not None:
        c = [x for x in ("early", "n", "q2", "perm_p", "persistence_r", "brightness_r") if x in ea and x in eb]
        e = ea[c].merge(eb[c], on="early", suffixes=(" prelim", " final")); e.to_csv(out / "early_prediction.csv", index=False)
        md.append("## 9. Early (1-3 dpi) -> late prediction\n" + e.to_markdown(index=False) + "\n")

    # 10. paired isolate (PSRI etc.)
    ia, ib = rd(A / "paired/paired_isolate.csv"), rd(B / "paired/paired_isolate.csv")
    if ia is not None and ib is not None:
        k = ["family", "index", "dpi"]
        pi = ia[k + ["n_pairs", "median_diff", "p_holm"]].merge(ib[k + ["n_pairs", "median_diff", "p_holm"]], on=k, suffixes=(" prelim", " final"))
        sig = pi[(pi["p_holm prelim"] < 0.1) | (pi["p_holm final"] < 0.1)]
        pi.to_csv(out / "paired_isolate.csv", index=False)
        md.append("## 10. Paired 258 - G19 within leaf (Holm p < 0.1 in either run)\n" + (sig.to_markdown(index=False) if len(sig) else "none") + "\n")

    if flags is not None:
        md.append("## Glare / fold flags (final run, mean over time points) for the strong calls\n")
        if ca is not None:
            st = m[(m.strength_final == "strong") | (m.strength_prelim == "strong")][["disk", "category_final"] + list(flags.columns)]
            md.append(st.round(3).to_markdown(index=False) + "\n")
    (out / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("prelim"); p.add_argument("final"); p.add_argument("outdir"); p.add_argument("--summary")
    main(p.parse_args())
