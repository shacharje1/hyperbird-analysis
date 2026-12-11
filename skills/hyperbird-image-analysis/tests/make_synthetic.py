"""Synthetic batch output with KNOWN effects, to test the analysis scripts end to end.

Builds spectra_mean.csv, spectra_mean_green.csv, summary.csv (same columns as batch_spectra.py) and a
matching design.json, from a realistic leaf base spectrum. Planted truth:
  * groups (series "<group> <cond>"): Ctrl Mock (mock), Ctrl Inoc, TrtA Inoc, TrtB Inoc
  * infection: inoculated disks lose reflectance at 450-720 nm by INF[t] (grows with time); TrtB Inoc gets half
  * TrtA Inoc == Ctrl Inoc exactly (null contrast)
  * the first time point is scanned in two sessions; session B has a different lamp/calibration:
    brightness tilted from +0% at 400 nm to +6% at 900 nm, like the VG3 scan-day effect
  * the same disks are re-imaged at every time point (disk-specific variation persists)
  * natural disk-to-disk variation in the same 450-720 nm region (sd VIS_SD) so detection is not trivial
  * one empty-well cube (low_tissue) and one sample with an unknown code (must be excluded)
  * one folder marked analyse=false
  * 25% of disks "folded" (exactly the same number in every group) -> fold columns in summary.csv. Labels come from
    a separate random stream, so the spectra are identical to a run without folds. --fold-darken makes folded disks
    darker overall (a pure brightness effect that SNV removes); --fold-bias makes folding unequal between groups;
    --late-flags flags some inoculated disks at the last scan only (a flag reacting to infection)
  * spectra_snv.csv / spectra_snvdt.csv as batch_spectra.py writes them (per-pixel SNV == SNV of the mean here,
    because the synthetic distortions are pure brightness)
Sample names use a different pattern from VG3 ("P012_Ctrl-Inoc_r2") to test the design's name_regex.

Usage: make_synthetic.py OUTDIR [--times 3] [--n 30] [--seed 1] [--base spectra_mean_green.csv]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

GROUPS = [("Ctrl", "Mock", 0.0), ("Ctrl", "Inoc", 1.0), ("TrtA", "Inoc", 1.0), ("TrtB", "Inoc", 0.5)]
INF = [0.03, 0.05, 0.08, 0.10, 0.12]
VIS_SD = 0.03  # natural disk-to-disk variation in the same 450-720 nm region (makes detection realistic)


def base_spectrum(wl, base_csv=None):
    if base_csv:
        sp = pd.read_csv(base_csv)
        X = sp.iloc[:, 5:].astype(float)
        return np.interp(wl, X.columns.astype(float), np.nanmedian(X.values, 0))
    # smooth generic green-leaf curve
    g = 0.08 + 0.17 * np.exp(-((wl - 555) / 35) ** 2) - 0.03 * np.exp(-((wl - 670) / 15) ** 2)
    return g + 0.38 / (1 + np.exp(-(wl - 715) / 12))


def snv(spec, wl, detrend=False):
    r = (wl >= 420) & (wl <= 900)
    z = (spec - spec[r].mean()) / spec[r].std()
    if detrend:
        x = (wl - wl[r].mean()) / wl[r].std(); V = np.vander(x, 3)
        z = z - V @ (np.linalg.pinv(V[r]) @ z[r])
    return z


def main(a):
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    frng = np.random.default_rng(a.seed + 7919)  # separate stream for fold labels: the spectra stay as without folds
    wl = np.round(np.arange(400.61, 900, 0.635), 2)
    base = base_spectrum(wl, a.base)
    vis = ((wl >= 450) & (wl <= 720)).astype(float)
    vis = np.convolve(vis, np.ones(15) / 15, "same")  # soft edges
    times = [f"{t} dpi" for t in range(1, a.times + 1)]
    folders = []
    for k, t in enumerate(times):
        if k == 0:
            folders += [dict(path=f"day1/{t}_partA", time=t, session=f"{t} (A)"),
                        dict(path=f"day2/{t}_partB", time=t, session=f"{t} (B)")]
        else:
            folders.append(dict(path=f"scan_{t.replace(' ', '')}", time=t, session=t))
    for f in folders:
        f.update(white=f"{f['path']}/WHITE.hdr", black=f"{f['path']}/DARK.hdr")
    folders.append(dict(path="day1/roi_test", time=times[0], white="x", black="y", analyse=False))

    # disks: id, group; persistent disk-specific variation (brightness + 2 smooth shape components)
    disks = []
    did = 1
    for g, c, w in GROUPS:
        # exactly the same number of folded disks in every group (unless --fold-bias), so folding cannot bias contrasts
        nf = int(round(a.n * (0.25 + (a.fold_bias if c == "Mock" else -a.fold_bias))))
        fold = frng.permutation(np.arange(a.n) < nf)
        for k in range(a.n):
            disks.append(dict(id=did, group=g, cond=c, w=w, rep=int(rng.integers(0, 4)),
                              scale=rng.normal(1, 0.04), s1=rng.normal(0, 1), s2=rng.normal(0, 1),
                              s3=rng.normal(0, VIS_SD), folded=bool(fold[k])))
            did += 1
    lrng = np.random.default_rng(a.seed + 104729)  # own stream: --late-flags leaves spectra and fold set unchanged
    for d in disks:
        d["late"] = bool(d["w"] > 0 and not d["folded"] and lrng.random() < a.late_flags)
    order = rng.permutation(len(disks))
    half = len(disks) // 2
    shape1 = np.sin((wl - 400) / 500 * np.pi) * 0.006
    shape2 = np.exp(-((wl - 700) / 25) ** 2) * 0.008

    rows, rows_g, rows_s, rows_d, summ = [], [], [], [], []
    for k, t in enumerate(times):
        for pos, i in enumerate(order):
            d = disks[i]
            if k == 0:
                f = folders[0] if pos < half else folders[1]
            else:
                f = folders[k + 1]
            spec = base * d["scale"] + d["s1"] * shape1 + d["s2"] * shape2
            spec = spec * (1 - d["w"] * INF[k] * vis) * (1 + (d["s3"] + rng.normal(0, VIS_SD / 2)) * vis)
            if f.get("session", "").endswith("(B)"):
                spec = spec * (1 + 0.06 * (wl - 400) / 500)
            spec = spec * rng.normal(1, 0.01) + rng.normal(0, 0.002, len(wl)) + rng.normal(0, 0.003) * shape1 / 0.006
            if d["folded"]:
                spec = spec * (1 - a.fold_darken)
            name = f"P{d['id']:03d}_{d['group']}-{d['cond']}_r{d['rep']}"
            meta = dict(folder=f["path"], name=name, group=d["group"], cond=d["cond"], rep=d["rep"])
            low = k == 1 and pos == 0  # one empty well
            rows.append({**meta, **dict(zip([f"{w:.2f}" for w in wl], np.round(spec * (0.3 if low else 1), 5)))})
            rows_g.append({**meta, **dict(zip([f"{w:.2f}" for w in wl], np.round(spec * (0.3 if low else 1) * 1.001, 5)))})
            rows_s.append({**meta, **dict(zip([f"{w:.2f}" for w in wl], np.round(snv(spec, wl), 5)))})
            rows_d.append({**meta, **dict(zip([f"{w:.2f}" for w in wl], np.round(snv(spec, wl, True), 5)))})
            late = d["late"] and k == len(times) - 1   # flag "reacting to infection": only at the last scan
            fo = round(float(frng.uniform(0.15, 0.4) if d["folded"] else frng.uniform(0, 0.05)), 4)
            summ.append(dict(**meta, header_borrowed=False, tissue_px=int(2e6 * (0.05 if low else 1)),
                             green_px=int(2e6 * (0.05 if low else 1)), lesion_px=0,
                             lesion_frac=round(float(rng.uniform(0, 0.002) if d["w"] else 0), 4), low_tissue=low,
                             circle_fill=round(float(frng.uniform(0.70, 0.88) if d["folded"] else frng.uniform(0.95, 1.0)), 4),
                             frac_offangle=fo, frac_bright=fo, frac_dark=round(0.3 if late else fo / 4, 4),
                             folded=d["folded"] or late,
                             fold_reason="circle_fill<0.9" if d["folded"] else ("simulated late flag" if late else "")))
    # an unknown code and a cube in the analyse=false folder
    for extra_folder, nm in [(folders[0]["path"], "P999_Odd-Thing_r0"), ("day1/roi_test", "P001_Ctrl-Inoc_r0")]:
        meta = dict(folder=extra_folder, name=nm, group=nm.split("_")[1].split("-")[0], cond=nm.split("-")[1].split("_")[0], rep=0)
        rows.append({**meta, **dict(zip([f"{w:.2f}" for w in wl], np.round(base, 5)))})
        rows_g.append(rows[-1])
        rows_s.append({**meta, **dict(zip([f"{w:.2f}" for w in wl], np.round(snv(base, wl), 5)))})
        rows_d.append({**meta, **dict(zip([f"{w:.2f}" for w in wl], np.round(snv(base, wl, True), 5)))})
        summ.append(dict(**meta, header_borrowed=False, tissue_px=2000000, green_px=2000000, lesion_px=0,
                         lesion_frac=0.0, low_tissue=False, circle_fill=0.98, frac_offangle=0.01, folded=False))
    pd.DataFrame(rows).to_csv(out / "spectra_mean.csv", index=False)
    pd.DataFrame(rows_g).to_csv(out / "spectra_mean_green.csv", index=False)
    pd.DataFrame(rows_s).to_csv(out / "spectra_snv.csv", index=False)
    pd.DataFrame(rows_d).to_csv(out / "spectra_snvdt.csv", index=False)
    pd.DataFrame(summ).to_csv(out / "summary.csv", index=False)

    design = dict(
        experiment=f"synthetic test, {a.times} time points, seed {a.seed}",
        notes="planted: inoculation darkens 450-720 nm, growing with time; TrtA == Ctrl Inoc; TrtB half effect",
        name_regex=r"^P(?P<id>\d+)_(?P<group>[A-Za-z]+)-(?P<cond>[A-Za-z]+)",
        aliases={}, display={}, series_format="{group} {cond}",
        folders=folders, times=times,
        groups=[dict(series=f"{g} {c}", label=f"{g} {c}", treatment=g, inoculated=c == "Inoc") for g, c, _ in GROUPS],
        contrasts=[dict(title="TrtA vs control (null)", a="TrtA Inoc", b="Ctrl Inoc"),
                   dict(title="TrtB vs control (half infection)", a="TrtB Inoc", b="Ctrl Inoc"),
                   dict(title="Inoculated vs mock", a="Ctrl Inoc", b="Ctrl Mock")],
        infection=dict(inoculated="Ctrl Inoc", mock="Ctrl Mock", mock_treatment="water"))
    (out / "design.json").write_text(json.dumps(design, indent=1))
    print(f"{len(rows)} spectra, {len(disks)} disks, times {times} -> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("outdir"); p.add_argument("--times", type=int, default=3); p.add_argument("--n", type=int, default=30)
    p.add_argument("--seed", type=int, default=1); p.add_argument("--base")
    p.add_argument("--fold-bias", type=float, default=0.0, help="more folded mock disks (+bias) than inoculated (-bias)")
    p.add_argument("--late-flags", type=float, default=0.0,
                   help="this fraction of non-folded inoculated disks is flagged folded at the LAST scan only "
                        "(simulates a fold flag that reacts to infection)")
    p.add_argument("--fold-darken", type=float, default=0.0, help="folded disks this much darker overall (e.g. 0.07)")
    main(p.parse_args())
