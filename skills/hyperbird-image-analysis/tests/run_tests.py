"""End-to-end tests of the analysis scripts (steps 4-7) on several designs, each run twice to check that the
results are identical, plus checks that planted effects in synthetic data are recovered.

Scenarios:
  syn3        synthetic, 3 time points, 2 sessions at the first, mock pair, 3 contrasts
  syn1        synthetic, single time point (no paired change / time model)
  syn2_bare   synthetic, 2 time points, no contrasts and no mock pair (those steps must skip cleanly)
  syn3_foldbias  as syn3 but folded disks far more common among mock disks (fold check must flag it)
  syn3_lateflags as syn3 but 40% of inoculated disks flagged "folded" at the last scan only (a flag reacting to
                 infection): the rising-flag warning must fire and --exclude-folded must keep those disks
  real_*      only with --real BATCH_OUT (a real batch_spectra.py output + design.json in --real-design)

Usage: python run_tests.py WORKDIR [--real BATCH_OUT --real-design design.json] [--jobs 4] [--repeats 2] [--seed 0]
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

SKILL = Path(__file__).resolve().parents[1]
SCRIPTS = SKILL / "scripts"
PY = sys.executable


def sh(args, cwd, log):
    r = subprocess.run([PY, *map(str, args)], cwd=cwd, capture_output=True, text=True)
    log.write(f"$ {' '.join(map(str, args))}\n{r.stdout}\n{r.stderr}\n")
    return r.returncode, (r.stdout + r.stderr)


def pipeline(work, data):
    """Steps 4-7 in WORK with data (spectra/summary) from DATA; returns per-step status."""
    for f in SCRIPTS.glob("*.py"):
        shutil.copy(f, work)
    log = open(work / "log.txt", "w")
    D = json.loads((work / "design.json").read_text())
    has_mock = bool(D.get("infection"))
    steps = [
        ("indices disk", ["compute_indices.py", data / "spectra_mean.csv", data / "summary.csv", "ind_disk.csv"]),
        ("indices healthy", ["compute_indices.py", data / "spectra_mean_green.csv", data / "summary.csv", "ind.csv"]),
        ("stats", ["stats_by_treatment.py", "ind.csv", data / "summary.csv", "stats"]),
        ("planned contrasts", ["planned_contrasts.py", "ind.csv", "stats", "healthy"]),
        ("inoculated vs mock", ["inoc_contrast.py", "ind.csv", "stats"]),
        ("pca/pls-da", ["pca_plsda.py", data / "spectra_mean.csv", data / "summary.csv", "multivariate", "--wl-max", "750"]),
        ("early detection", ["early_detection.py", data / "spectra_mean_green.csv", data / "summary.csv", "ind.csv", "early"]),
    ]
    if (data / "spectra_snv.csv").exists():  # newer batch outputs: normalisation + fold steps
        steps += [
            ("pca snv+detrend", ["pca_plsda.py", data / "spectra_mean.csv", data / "summary.csv", "multivariate",
                                 "--wl-max", "750", "--preproc", "snvdt"]),
            ("fold review", ["fold_review.py", data]),
            ("early, no folded", ["early_detection.py", data / "spectra_mean_green.csv", data / "summary.csv", "ind.csv",
                                  "early_nofold", "--exclude-folded"]),
            ("compare preproc", ["compare_preproc.py", data, "preproc"]),
        ]
    status = {}
    for name, args in steps:
        code, txt = sh(args, work, log)
        expect_skip = (name == "planned contrasts" and not D.get("contrasts")) or \
                      (name in ("inoculated vs mock", "early detection", "early, no folded", "compare preproc") and not has_mock) or \
                      (name == "fold review" and not has_mock)
        if code == 0:
            status[name] = "ok"
        elif expect_skip and ("design.json has no" in txt):
            status[name] = "skipped (as designed)"
        else:
            status[name] = "FAIL: " + txt.strip().splitlines()[-1][:200]
    return status


def digest(work):
    """sha1 of every CSV output; PNG list."""
    h = {}
    for p in sorted(work.rglob("*.csv")):
        h[str(p.relative_to(work))] = hashlib.sha1(p.read_bytes()).hexdigest()
    return h, sorted(str(p.relative_to(work)) for p in work.rglob("*.png"))


def run_scenario(sc):
    name, root, data, design, repeats = sc
    res = dict(scenario=name, runs=[])
    for k in range(repeats):
        work = root / name / f"run{k + 1}"
        shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)
        shutil.copy(design, work / "design.json")
        st = pipeline(work, data)
        h, pngs = digest(work)
        res["runs"].append(dict(status=st, hashes=h, pngs=pngs, work=str(work)))
    return res


def colour_checks():
    """colour.py against known values and against a direct port of HyperBird's hsi2color_zarr maths."""
    import numpy as np
    import scipy.io as spio
    from scipy.interpolate import PchipInterpolator as P
    sys.path.insert(0, str(SCRIPTS))
    import colour
    out = []
    wl = np.arange(395.0, 1000, 0.635)
    lab_w = colour.to_lab(np.ones_like(wl), wl)
    out.append(("perfect white reflector -> L*a*b* = (100, 0, 0)", lab_w.round(3).tolist(),
                bool(np.allclose(lab_w, [100, 0, 0], atol=1e-6))))
    rng = np.random.default_rng(0)
    R = np.clip(0.1 + 0.3 * rng.random((50, 1)) * np.exp(-((wl - rng.uniform(450, 650, (50, 1))) / 60) ** 2)
                + 0.05 * rng.random((50, len(wl))), 0, 1)
    m = spio.loadmat(colour.MAT); w = wl[wl <= 780]; Rc = R[:, wl <= 780]
    I = P(m["D"][:, 0], m["D"][:, 1], extrapolate=True)(w)
    xx, yy, zz = [P(m["wxyz"][:, 0], m["wxyz"][:, k], extrapolate=True)(w) for k in (1, 2, 3)]
    k = 1 / np.trapezoid(I * yy, w)
    XYZ = np.stack([k * np.trapezoid(Rc * I * c, w, axis=1) for c in (xx, yy, zz)], 1)
    ref = colour.xyz_to_lab(XYZ, (k * np.trapezoid(I * xx, w), 1.0, k * np.trapezoid(I * zz, w)))
    err = float(np.abs(colour.to_lab(R, wl) - ref).max())
    out.append(("Lab identical to HyperBird hsi2color maths (50 random spectra), max |diff|", round(err, 6), err < 1e-6))
    return out


def truth_checks(work):
    """Planted-effect checks for the synthetic 3-time-point scenario."""
    w = Path(work); out = []
    pc = pd.read_csv(w / "stats/planned_contrasts_healthy.csv")
    sig = pc[pc.p_holm < 0.05].groupby("contrast").size()
    null_hits = int(sig.get("TrtA vs control (null)", 0))
    out.append(("null contrast TrtA vs Ctrl: significant tests", null_hits, null_hits <= 1))
    # direction/size checks (not "number of p < 0.05", which swings with n = 30 per group): the planted infection
    # lowers 450-720 nm reflectance, so inoculated disks have higher CIgreen / NDVI / CRI1 and lower ARI
    last = pc.when.loc[pc.when != "change"].unique()[-1]
    L = pc[pc.when == last].set_index(["contrast", "index"])
    iv = L.loc["Inoculated vs mock"]
    out.append((f"inoculated vs mock at {last}: CIgreen δ>0.5 & p<.05, NDVI/CRI1 δ>0, ARI δ<0",
                iv.cliffs_delta[["CIgreen", "NDVI", "CRI1", "ARI"]].round(2).to_dict(),
                iv.cliffs_delta.CIgreen > 0.5 and iv.p_holm.CIgreen < 0.05 and iv.cliffs_delta.NDVI > 0
                and iv.cliffs_delta.CRI1 > 0 and iv.cliffs_delta.ARI < 0))
    cl = pd.read_csv(w / "early/classifiers.csv")
    full = cl[cl.input == "full spectrum, session-centred"].set_index("dpi").AUC
    out.append(("early detection AUC per time (session-centred): all > 0.6, last > 0.85", full.round(3).to_dict(),
                bool((full > 0.6).all() and full.iloc[-1] > 0.85)))
    out.append(("AUC increases with planted effect (first < last)", (round(full.iloc[0], 3), round(full.iloc[-1], 3)),
                full.iloc[-1] > full.iloc[0]))
    ds = pd.read_csv(w / "early/diff_spectra.csv")
    lt = ds[ds.dpi == ds.dpi.unique()[-1]]
    inside = lt[(lt.wavelength > 500) & (lt.wavelength < 700)].rel_diff_pct.median()
    outside = lt[lt.wavelength > 735].rel_diff_pct.abs().median()
    out.append(("planted −8% (450–720 nm, 3rd time point) recovered: median rel. diff inside / |outside|",
                (round(inside, 2), round(outside, 2)), -10 < inside < -6 and outside < 1.5))
    pl = pd.read_csv(w / "multivariate/plsda_summary_refl_to750.csv")
    ses = pl[pl.model.str.startswith("session check")].balanced_accuracy
    out.append(("session check finds the planted session (lamp) difference", ses.round(3).tolist(), bool((ses > 0.8).all())))
    tb = L.loc["TrtB vs control (half infection)"]
    out.append((f"TrtB (half infection) less infected-looking than Ctrl Inoc at {last}: CIgreen δ<0",
                round(tb.cliffs_delta.CIgreen, 2), tb.cliffs_delta.CIgreen < 0))
    cd = pd.read_csv(w / "early/colour_dE.csv")
    out.append(("colour difference (ΔE00) grows with the planted effect (first < last time)",
                cd.dE00_group_means.round(2).tolist(), cd.dE00_group_means.iloc[-1] > cd.dE00_group_means.iloc[0]))
    gen = pd.read_csv(w / "early/model_on_other_groups.csv")
    a = gen[gen.group == "TrtA Inoc"].called_inoculated_pct.mean()
    b = gen[gen.group == "TrtB Inoc"].called_inoculated_pct.mean()
    out.append(("model applied: TrtA (full infection) called inoculated more than TrtB (half)", (round(a), round(b)), a > b))
    pw = pd.read_csv(w / "preproc/preproc_comparison_wide.csv", index_col=0)
    lastrow = pw.loc[[i for i in pw.index if i.startswith(last) and i.endswith("session-centred")][0]]
    out.append((f"normalisation keeps the planted (shape) signal: AUC at {last}, session-centred, every input > 0.8",
                lastrow.round(3).to_dict(), bool((lastrow > 0.8).all())))
    out.append(("per-pixel SNV file == SNV of disk mean on synthetic data (same AUCs)",
                (round(lastrow["SNV (per pixel)"], 3), round(lastrow["SNV (disk mean)"], 3)),
                abs(lastrow["SNV (per pixel)"] - lastrow["SNV (disk mean)"]) < 0.03))
    fb = pd.read_csv(w / "early/fold_balance.csv")
    out.append(("fold balance check: folding planted equally in both groups -> balanced", fb.balanced.tolist(),
                bool(fb.balanced.mean() >= 0.66)))
    nf = pd.read_csv(w / "early_nofold/classifiers.csv")
    nf = nf[nf.input == "full spectrum, session-centred"].set_index("dpi")
    n_all, n_nf = int(cl[cl.input == "full spectrum, session-centred"].n.iloc[-1]), int(nf.n.iloc[-1])
    out.append(("--exclude-folded drops the folded disks (n last time, all vs no-fold)", (n_all, n_nf), n_nf < 0.85 * n_all))
    return out


def main(a):
    root = Path(a.workdir).resolve(); root.mkdir(parents=True, exist_ok=True)
    syn = root / "data"
    scenarios = []
    for nm, times, seed in [("syn3", 3, 1 + a.seed), ("syn1", 1, 2 + a.seed), ("syn2_bare", 2, 3 + a.seed),
                            ("syn3_foldbias", 3, 1 + a.seed), ("syn3_lateflags", 3, 1 + a.seed)]:
        d = syn / nm
        subprocess.run([PY, SKILL / "tests/make_synthetic.py", d, "--times", str(times), "--seed", str(seed)]
                       + (["--fold-bias", "0.2", "--fold-darken", "0.07"] if nm == "syn3_foldbias" else [])
                       + (["--late-flags", "0.4"] if nm == "syn3_lateflags" else [])
                       + (["--base", str(Path(a.real) / "spectra_mean_green.csv")] if a.real else []), check=True)
        if nm == "syn2_bare":
            D = json.loads((d / "design.json").read_text()); D["contrasts"] = []; D.pop("infection")
            (d / "design.json").write_text(json.dumps(D, indent=1))
        scenarios.append((nm, root, d, d / "design.json", a.repeats))
    if a.real:
        real = Path(a.real).resolve()
        D = json.loads(Path(a.real_design).read_text())
        variants = {"real_full": D}
        alt = json.loads(json.dumps(D))  # 3 groups, one session per time point
        alt["folders"] = [f for f in alt["folders"] if f.get("session", "") != alt["folders"][1].get("session")]
        alt["groups"] = alt["groups"][:2] + alt["groups"][3:]
        alt["contrasts"] = [c for c in alt["contrasts"] if {c["a"], c["b"]} <= {g["series"] for g in alt["groups"]}]
        alt["infection"] = {"inoculated": alt["groups"][1]["series"], "mock": alt["groups"][2]["series"]}
        variants["real_3groups_1session"] = alt
        one = json.loads(json.dumps(D))  # first time point only
        one["times"] = one["times"][:1]
        one["folders"] = [f for f in one["folders"] if f["time"] == one["times"][0]]
        variants["real_first_time_only"] = one
        for nm, dd in variants.items():
            p = root / "designs" / f"{nm}.json"; p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(dd, indent=1))
            scenarios.append((nm, root, real, p, a.repeats))

    with ProcessPoolExecutor(a.jobs) as ex:
        results = list(ex.map(run_scenario, scenarios))

    ok_all = True
    report = []
    for r in results:
        runs = r["runs"]
        same = all(x["hashes"] == runs[0]["hashes"] for x in runs[1:])
        diff_files = sorted({f for x in runs[1:] for f in set(x["hashes"]) | set(runs[0]["hashes"])
                             if x["hashes"].get(f) != runs[0]["hashes"].get(f)})
        fails = {k: v for x in runs for k, v in x["status"].items() if v.startswith("FAIL")}
        ok_all &= same and not fails
        report.append(dict(scenario=r["scenario"], status=runs[0]["status"], identical=same, n_csv=len(runs[0]["hashes"]),
                           n_png=len(runs[0]["pngs"]), differing=diff_files, fails=fails, work=runs[0]["work"]))
    truth = colour_checks()
    for r in results:
        if r["scenario"] == "syn3" and not any(v.startswith("FAIL") for v in r["runs"][0]["status"].values()):
            truth += truth_checks(r["runs"][0]["work"])
        if r["scenario"] == "syn3_foldbias" and not any(v.startswith("FAIL") for v in r["runs"][0]["status"].values()):
            fb = pd.read_csv(Path(r["runs"][0]["work"]) / "early/fold_balance.csv")
            truth.append(("fold balance check flags folding planted unequally (67% mock vs 10% inoculated)",
                          fb.balanced.tolist(), not fb.balanced.any()))
    by = {r["scenario"]: Path(r["runs"][0]["work"]) for r in results
          if not any(v.startswith("FAIL") for v in r["runs"][0]["status"].values())}
    if "syn3_lateflags" in by and "syn3" in by:
        log = (by["syn3_lateflags"] / "log.txt").read_text()
        truth.append(("late-only flags in inoculated disks -> 'flag rate rises with dpi' warning",
                      "rises with dpi" in log, "rises with dpi" in log))
        n = [int(pd.read_csv(by[k] / "early_nofold/classifiers.csv").query("input == 'full spectrum, session-centred'").n.iloc[-1])
             for k in ("syn3", "syn3_lateflags")]
        truth.append(("--exclude-folded keeps disks flagged only at later scans (n last time: syn3 vs late flags)",
                      n, n[0] == n[1]))
        rv = pd.read_csv(by["syn3_lateflags"].parent.parent / "data/syn3_lateflags/fold_review.csv") \
            if (by["syn3_lateflags"].parent.parent / "data/syn3_lateflags/fold_review.csv").exists() else None
        if rv is not None:
            truth.append(("fold_review.csv is blind (no group/series column) and lists late-only disks as 'review'",
                          (list(rv.columns), int(rv.suggestion.str.startswith("review").sum())),
                          "series" not in rv and "disk" not in rv and rv.suggestion.str.startswith("review").any()))
    ok_all &= all(t[2] for t in truth)
    (root / "report.json").write_text(json.dumps(dict(report=report, truth=[list(map(str, t)) for t in truth]), indent=1))
    for r in report:
        print(f"\n== {r['scenario']}: {r['n_csv']} CSV, {r['n_png']} PNG, repeats identical: {r['identical']}")
        for k, v in r["status"].items():
            print(f"   {k:<20} {v}")
        if r["differing"]:
            print("   differing files:", r["differing"])
    if truth:
        print("\n== colour checks + planted-effect checks (syn3)")
        for name, val, ok in truth:
            print(f"   [{'PASS' if ok else 'FAIL'}] {name}: {val}")
    print("\nALL PASSED" if ok_all else "\nSOME CHECKS FAILED")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("workdir"); p.add_argument("--real"); p.add_argument("--real-design")
    p.add_argument("--jobs", type=int, default=4); p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--seed", type=int, default=0, help="offset for the synthetic data seeds (new random datasets)")
    main(p.parse_args())
