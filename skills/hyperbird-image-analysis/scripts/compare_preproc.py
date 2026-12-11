"""Does spectral normalisation help early detection? Same inoculated-vs-mock PLS-DA as early_detection.py,
run on several versions of the same disks, side by side:

  reflectance              per-disk mean reflectance (the default input)
  SNV (disk mean)          SNV applied to each disk's mean spectrum
  SNV+detrend (disk mean)  SNV, then a 2nd-order polynomial baseline removed
  SNV (per pixel)          spectra_snv.csv from batch_spectra.py: every pixel normalised before averaging
  SNV+detrend (per pixel)  spectra_snvdt.csv
  (+ any extra --input NAME=FILE, e.g. a --trim-nir batch output)

For each: nested-CV AUC per time point (raw and session-centred), and the transfer tests (train on other scan
sessions / on the other time point with different disks), which are the honest test of robustness.
SNV removes overall brightness; part of an early infection signal can be a brightness change, so SNV can also
LOWER the AUC. Read the table, don't assume.

Usage: compare_preproc.py BATCH_OUT OUTDIR [--wl-max 750] [--exclude-folded] [--input NAME=FILE ...]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pca_plsda import load
from early_detection import MAX_LV, evaluate, transfer, transfer_disjoint
from design import DPIS, POS, NEG, SESSIONS, short

COLS = ["#8c8c8c", "#2a5d8f", "#7aa6d6", "#c45a1b", "#f0a868", "#5b8c3a", "#a05195"]


def centre(X, meta):
    Xs = X.copy()
    for s in meta.session.unique():
        k = (meta.session == s).values
        Xs[k] -= X[k].mean(0)
    return Xs


def run_variant(name, spec, summary, how, wl_max, excl):
    meta, X, wb = load(spec, summary, how, wl_max, excl)
    Xs = centre(X, meta)
    gs = meta.series.isin([POS, NEG]).values
    y = (meta.series == POS).values
    rows = []
    print(f"== {name}: {gs.sum()} {short(POS)}/{short(NEG)} spectra", flush=True)
    for dpi in DPIS:
        sel = gs & (meta.dpi == dpi).values
        if len(set(y[sel])) < 2:
            continue
        for lab, XX in [("within time, CV", X), ("within time, CV, session-centred", Xs)]:
            r, _ = evaluate(f"{name} | {dpi} | {lab}", XX[sel], y[sel], MAX_LV, perm=False)
            rows.append(dict(variant=name, test=f"{dpi}: {lab}", AUC=r["AUC"], balanced_accuracy=r["balanced_accuracy"], n=r["n"]))
        ss = [x for x in SESSIONS if x in set(meta.session[meta.dpi == dpi])]
        for x in ss if len(ss) > 1 else []:
            k_ = sel & (meta.session == x).values
            rest = sel & ~k_
            r = transfer(f"{name} | {dpi}: other sessions -> {x}", Xs[rest], y[rest], Xs[k_], y[k_])
            rows.append(dict(variant=name, test=f"{dpi}: other sessions -> {x}", AUC=r["AUC"],
                             balanced_accuracy=r["balanced_accuracy"], n=r["n"]))
    if len(DPIS) > 1:
        tA, tB = gs & (meta.dpi == DPIS[0]).values, gs & (meta.dpi == DPIS[-1]).values
        for a_, b_, lab in [(tA, tB, f"{DPIS[0]} -> {DPIS[-1]} (other disks)"), (tB, tA, f"{DPIS[-1]} -> {DPIS[0]} (other disks)")]:
            r = transfer_disjoint(f"{name} | {lab}", Xs, y, meta, gs, a_, b_)
            rows.append(dict(variant=name, test=lab, AUC=r["AUC"], balanced_accuracy=r["balanced_accuracy"], n=r["n"]))
    return rows


def main(a):
    b, out = Path(a.batch_out), Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    summary = b / "summary.csv"
    green = b / "spectra_mean_green.csv"
    variants = [("reflectance", green, "none"), ("SNV (disk mean)", green, "snv"),
                ("SNV+detrend (disk mean)", green, "snvdt")]
    for nm, f in [("SNV (per pixel)", "spectra_snv.csv"), ("SNV+detrend (per pixel)", "spectra_snvdt.csv")]:
        if (b / f).exists():
            variants.append((nm, b / f, "none"))
        else:
            print(f"(no {f} in {b}: per-pixel variant skipped -- older batch output)")
    for x in a.input or []:
        nm, f = x.split("=", 1)
        variants.append((nm, Path(f), "none"))
    rows = []
    for nm, f, how in variants:
        rows += run_variant(nm, f, summary, how, a.wl_max, a.exclude_folded)
    df = pd.DataFrame(rows)
    df.to_csv(out / "preproc_comparison.csv", index=False)
    wide = df.pivot_table(index="test", columns="variant", values="AUC", sort=False)[[v[0] for v in variants]]
    wide.to_csv(out / "preproc_comparison_wide.csv")
    print("\nAUC (inoculated vs mock), rows = test, columns = input:")
    print(wide.round(3).to_string(), flush=True)

    fig, ax = plt.subplots(figsize=(max(8, 1.6 * len(wide)), 4.8))
    k = len(wide.columns); bw = 0.8 / k
    for j, v in enumerate(wide.columns):
        ax.bar(np.arange(len(wide)) + (j - (k - 1) / 2) * bw, wide[v], bw * 0.92, color=COLS[j % len(COLS)], label=v)
    ax.axhline(0.5, color="#444", lw=1, ls=":")
    ax.set_xticks(np.arange(len(wide)), [t.replace(": ", ":\n") for t in wide.index], fontsize=8)
    ax.set(ylim=(0.3, 1.02), ylabel="AUC", title=f"{short(POS)} vs {short(NEG)}: does normalisation help?"
           + (" (folded disks excluded)" if a.exclude_folded else ""))
    ax.legend(fontsize=8, ncol=min(k, 3), loc="lower left"); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "preproc_comparison.png", dpi=115); plt.close(fig)

    from fold_note import flag_note_summary
    flag_note_summary(summary, set(load(variants[0][1], summary, "none", a.wl_max, a.exclude_folded)[0].id), a.exclude_folded, out, "compare_preproc")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("batch_out"); p.add_argument("outdir")
    p.add_argument("--wl-max", type=int, default=750)
    p.add_argument("--exclude-folded", action="store_true")
    p.add_argument("--input", action="append", help="extra input NAME=FILE (spectra CSV, used as is)")
    main(p.parse_args())
