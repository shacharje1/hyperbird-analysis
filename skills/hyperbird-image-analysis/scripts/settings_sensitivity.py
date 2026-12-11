"""Would another edge-shrink / trim / fold setting change the results?  Answered from the reduced per-pixel cubes
(pixel_export.py), WITHOUT reading the raw cubes again (minutes instead of ~3 min per cube per setting).

For every cube with a reduced cube and a batch mask it repeats the lines of batch_spectra.process() that depend on the
settings (shrink, bright/dark shares, one-sided trim, fold flag) on the reduced cube re-binned to the batch grid, for each
setting, and writes one "route" per setting: spectra_mean.csv (batch spectrum + the setting's difference from the batch
setting, interpolated to the bands) and summary.csv, ready for compute_indices.py and every downstream script.

Always checks itself: the batch setting rebuilt from the reduced cubes must match the batch spectra (10 nm bands).
The report answers what matters for results: a uniform shift does not change comparisons; a shift that differs
between groups / classes, or a low correlation of the per-disk CHANGES, does.

Usage: settings_sensitivity.py BATCH_OUT PIXELS OUTDIR [--settings "0:0,0.05:0,0.05:0.2"] [--classes CLASSES.csv] [--jobs 6]
  --settings   edge_shrink:trim_nir[:bg] entries (":bg3" = with the mask fix, ":bg0" = without it; an entry without this field uses what the batch was run with; ":bg" and ":bg2" are the older rules 1 and 2, only to compare); the FIRST must be the setting the batch was run with
  --classes    CSV with columns id,class (optional unit): outcome classes per disk (e.g. defense / disease).
               Without it the design's series are used as groups.
"""
import argparse, json
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy import stats
import batch_spectra as SK
from design import annotate, TIMES
from compute_indices import compute

FEATS = ["NIR", "CIgreen", "NDVI", "PSRI", "PRI", "L*", "a*", "b*"]; NIRWIN = (760, 880); CHECK_TOL = 5e-4; MANY_FLAGS = 0.30
unpack = lambda z, k: np.unpackbits(z[k])[:z["shape_bin"][0] * z["shape_bin"][1]].reshape(z["shape_bin"]).astype(bool)

def one(a):
    key, batch, px, sets = a
    try:
        z = np.load(batch / "masks" / f"{key}.npz"); j = json.loads((batch / "cubes" / f"{key}.json").read_text())
        disk_b, les_b, green_b = unpack(z, "disk"), unpack(z, "lesion"), unpack(z, "green"); Lb, Sb = disk_b.shape
        p = np.load(px / f"{key}.npz"); R = p["R"].astype(np.float32); wl = p["band_nm"].astype(float)
        f = SK.BIN // int(p["bin"]); H, W = R.shape[0] // f * f, R.shape[1] // f * f
        b4 = R[:H, :W].reshape(H // f, f, W // f, f, -1).mean((1, 3)); r0, c0 = int(p["y0"]) // SK.BIN, int(p["x0"]) // SK.BIN
        binned = np.zeros((Lb, Sb, len(wl)), np.float32); valid = np.zeros((Lb, Sb), bool)
        binned[r0:r0 + H // f, c0:c0 + W // f] = b4; valid[r0:r0 + H // f, c0:c0 + W // f] = True
        nir = binned[..., (wl >= SK.NIR_PLATEAU[0]) & (wl <= SK.NIR_PLATEAU[1])].mean(-1)
        shp = nir / np.maximum(binned[..., (wl >= SK.VIS_GREEN[0]) & (wl <= SK.VIS_GREEN[1])].mean(-1), 1e-6)
        circle = j.get("circle")
        fill = SK.tissue_fill(np.where(valid[..., None], binned, np.nan), wl, green_b | ~valid, disk_b, circle) if circle else None
        rec = dict(key=key, circle_fill=fill, batch_folded=bool(j.get("folded"))); spec = []
        ndvi_bin = z["ndvi_bin"].astype(np.float32); dishes = {}
        for k, (es, tr, bg) in enumerate(sets):
            dk, lk = disk_b, les_b
            if bg:
                if bg not in dishes: dishes[bg] = SK.dish_like(np.where(valid[..., None], binned, np.nan), wl, ndvi_bin, green_b | ~valid, disk_b, circle, bg)
                dish = dishes[bg]
                dk = disk_b & ~dish; lk = les_b & dk
            rec[f"s{k}_dish_share"] = float(dish.sum() / max(disk_b.sum(), 1)) if bg else 0.0
            core_b = SK.shrink(dk, es); healthy = core_b & ~lk
            if not healthy.any(): return dict(key=key, error="no healthy pixels"), None, None
            ratio = nir / np.median(nir[healthy]); sratio = shp / np.median(shp[healthy]); up_dev = np.maximum(ratio, sratio) - 1
            bright_b = healthy & (up_dev > SK.OFFANGLE_QC); dark_b = healthy & (ratio < 1 - SK.OFFANGLE_QC)
            trim_b = healthy & (up_dev > tr) if tr > 0 else np.zeros_like(healthy)
            use_b = core_b & ~trim_b; nh = healthy.sum(); spec.append(np.nanmean(binned[use_b], 0))
            fb = float(bright_b.sum() / nh)
            rec.update({f"s{k}_px_share": float(use_b.sum() / max(disk_b.sum(), 1)), f"s{k}_frac_bright": fb, f"s{k}_frac_dark": float(dark_b.sum() / nh),
                        f"s{k}_trimmed_frac": float(trim_b.sum() / nh), f"s{k}_folded": bool((fill is not None and fill < SK.FOLD_FILL) or fb > SK.FOLD_OFF)})
        return rec, np.array(spec), wl
    except Exception as e:  # noqa: BLE001
        return dict(key=key, error=repr(e)), None, None

def main(a):
    batch, px, out = Path(a.batch), Path(a.pixels), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cj = next(iter(sorted((batch / "cubes").glob("*.json"))), None); batch_bg = int(json.loads(cj.read_text()).get("bg_fix", 0) or 0) if cj else 0   # mask-fix rule the batch was run with
    sets = [(float(x[0]), float(x[1]), {"bg0": 0, "bg": 1, "bg2": 2, "bg3": 3}.get(x[2], 0) if len(x) > 2 else batch_bg) for x in (s.split(":") for s in a.settings.split(","))]
    names = [f"shrink{es:g}_trim{tr:g}" + ("_bgfix" + (str(bg) if bg > 1 else "") if bg else "") for es, tr, bg in sets]
    rep = open(out / "report.txt", "w")
    def P(*x):
        s = " ".join(str(v) for v in x); print(s, flush=True); rep.write(s + "\n")
    sp = pd.read_csv(batch / "spectra_mean.csv"); sp["key"] = sp.folder.str.replace("/", "__") + "__" + sp.name
    summ = pd.read_csv(batch / "summary.csv"); summ["key"] = summ.folder.str.replace("/", "__") + "__" + summ.name
    meta = annotate(summ[~summ.low_tissue][["folder", "name", "key"]]) if "low_tissue" in summ else annotate(summ[["folder", "name", "key"]])
    meta = meta[[(px / f"{k}.npz").exists() and (batch / "masks" / f"{k}.npz").exists() for k in meta.key]]
    P(f"settings (edge_shrink, trim_nir): {dict(zip(names, sets))}; first = batch setting")
    P(f"{len(meta)} scans with a reduced cube and a mask, {meta.id.nunique()} disks, times {[t for t in TIMES if t in set(meta.dpi)]}")
    with Pool(a.jobs) as pool: res = pool.map(one, [(k, batch, px, sets) for k in meta.key], chunksize=4)
    bad = [r for r, s, _ in res if s is None]; ok = [(r, s) for r, s, _ in res if s is not None]; wl10 = next(w for _, s, w in res if s is not None)
    if bad: P(f"WARNING {len(bad)} scans failed, e.g. {bad[0]}")
    keys = [r["key"] for r, _ in ok]; S = np.array([s for _, s in ok])                                 # (scan, setting, band)
    rec = pd.DataFrame([r for r, _ in ok]).merge(meta[["key", "folder", "name", "id", "dpi", "series"]], on="key")
    spk = sp.set_index("key").loc[keys]; wl = spk.columns[5:].astype(float).values; V = spk.iloc[:, 5:].values.astype(float)
    step = float(np.median(np.diff(wl10)))
    V10 = np.stack([V[:, (wl >= c - step / 2) & (wl < c + step / 2)].mean(1) for c in wl10], 1); rel = np.abs(S[:, 0] / V10 - 1)
    P(f"\nCHECK batch setting rebuilt from reduced cubes vs batch spectra: median |rel diff| {100 * np.median(rel):.4f} %, max {100 * rel.max():.4f} %"
      + ("  OK" if rel.max() < CHECK_TOL else f"  WARNING above {100 * CHECK_TOL} %: reduced cubes, masks and batch do not belong together, or the first setting is not the batch setting"))
    I = []
    for k, nm in enumerate(names):
        r = out / nm; r.mkdir(exist_ok=True)
        o = spk.copy(); o.iloc[:, 5:] = V + np.stack([np.interp(wl, wl10, x) for x in (S[:, k] - S[:, 0])]); o.reset_index(drop=True).to_csv(r / "spectra_mean.csv", index=False)
        # the route's summary carries THIS setting's fold numbers and the relative flag, so later analyses can report flagged disks
        fc = {f"s{k}_frac_bright": "frac_bright", f"s{k}_frac_dark": "frac_dark", f"s{k}_trimmed_frac": "trimmed_frac", f"s{k}_folded": "folded"}
        sm = summ[summ.key.isin(keys)].rename(columns={"folded": "folded_batch"}).drop(columns=[c for c in ("frac_bright", "frac_dark", "trimmed_frac") if c in summ])
        fc[f"s{k}_dish_share"] = "dish_share"; sm = sm.drop(columns=[c for c in ("dish_share",) if c in sm])
        sm = sm.merge(rec[["key"] + list(fc)].rename(columns=fc), on="key", how="left")
        fbk = sm.frac_bright.astype(float); cut = fbk.median() + 3 * 1.4826 * (fbk - fbk.median()).abs().median()
        sm["bright_cut_rel"] = round(float(cut), 4); sm["folded_rel"] = (fbk > cut) | (sm.circle_fill.astype(float) < SK.FOLD_FILL)
        sm.drop(columns="key").to_csv(r / "summary.csv", index=False)
        d = compute(r / "spectra_mean.csv", r / "summary.csv"); d.to_csv(r / "indices.csv", index=False)
        nirv = pd.Series(o.iloc[:, 5:].values[:, (wl >= NIRWIN[0]) & (wl <= NIRWIN[1])].mean(1), index=pd.MultiIndex.from_frame(o.reset_index()[["folder", "name"]]))
        d["NIR"] = nirv.reindex(pd.MultiIndex.from_frame(d[["folder", "name"]])).values; I.append(d.drop_duplicates(["id", "dpi"]).set_index(["id", "dpi"])[FEATS])
    idx = I[0].index; times = [t for t in TIMES if t in set(idx.get_level_values("dpi"))]
    if a.classes:
        c = pd.read_csv(a.classes).drop_duplicates("id").set_index("id")["class"]; glab = "class"
    else:
        c = rec.drop_duplicates("id").set_index("id").series; glab = "series"
    grp = c.reindex(idx.get_level_values("id")).values; rec["grp"] = c.reindex(rec.id).values
    P(f"groups compared ({glab}): {pd.Series(grp).value_counts().to_dict()}")
    for k in range(1, len(names)):
        P(f"\n===== {names[k]} minus {names[0]} =====")
        if sets[k][2]: P(f"dish-like area removed (--bg-fix): {int((rec[f's{k}_dish_share'] > 0).sum())} of {len(rec)} scans; share of the disk where removed: median {rec.loc[rec[f's{k}_dish_share'] > 0, f's{k}_dish_share'].median():.3f}, max {rec[f's{k}_dish_share'].max():.3f}; by {glab}: " + ", ".join(f"{g} {int((v > 0).sum())}/{len(v)}" for g, v in rec.groupby("grp")[f"s{k}_dish_share"]))
        P(f"pixels used, median share of the disk: {rec[f's{k}_px_share'].median():.3f}; trimmed share of healthy pixels: median {rec[f's{k}_trimmed_frac'].median():.3f}, max {rec[f's{k}_trimmed_frac'].max():.3f}")
        dl = I[k] - I[0]
        P("level: mean shift per time (in between-disk SD) | per-disk correlation with the batch setting")
        for f in FEATS:
            row = []
            for t in times:
                m = idx.get_level_values("dpi") == t; x = dl[f].values[m]; a0 = I[0][f].values[m]; g = np.isfinite(x) & np.isfinite(a0)
                row.append(f"{t}: {np.nanmean(x):+.4f} ({np.nanmean(x) / np.nanstd(a0):+.2f} SD) r={np.corrcoef(a0[g], I[k][f].values[m][g])[0, 1]:.3f}")
            P(f"  {f:8s}" + " | ".join(row))
        P(f"does the shift differ between groups? (per-disk mean shift; share of the between-disk SD between the extreme groups; Kruskal-Wallis p)")
        for f in FEATS:
            pdk = pd.DataFrame(dict(x=dl[f].values, g=grp, id=idx.get_level_values("id"))).dropna().groupby("id").agg(x=("x", "mean"), g=("g", "first"))
            mg = pdk.groupby("g").x.mean(); sd = I[0][f].groupby("id").mean().std(); gs = [v.x.values for _, v in pdk.groupby("g") if len(v) >= 3]
            pv = stats.kruskal(*gs).pvalue if len(gs) > 1 else np.nan; share = (mg.max() - mg.min()) / sd
            P(f"  {f:8s}" + ", ".join(f"{g} {v:+.4f}" for g, v in mg.items()) + f" | spread {100 * share:.1f} % of SD, p={pv:.2g}" + ("  <-- group-dependent" if pv < 0.01 and share > 0.1 else ""))
        P("changes over time (what paired tests use): correlation of the per-disk change with the batch setting, and its shift per group")
        for t0, t1 in [(times[i], times[i + 1]) for i in range(len(times) - 1)] + ([(times[0], times[-1])] if len(times) > 2 else []):
            for f in ("NIR", "CIgreen", "NDVI"):
                ch = lambda X: (X[f].xs(t1, level="dpi") - X[f].xs(t0, level="dpi")).dropna()
                c0, ck = ch(I[0]), ch(I[k]); j = c0.index.intersection(ck.index); r = np.corrcoef(c0[j], ck[j])[0, 1]
                mg = (ck[j] - c0[j]).groupby(c.reindex(j).values).mean()
                P(f"  {f} {t0}->{t1}: r={r:.3f}" + ("  <-- low" if r < 0.9 else "") + " | shift of the change: " + ", ".join(f"{g} {v:+.4f}" for g, v in mg.items()) + f" (SD of the change {c0[j].std():.4f})")
    P("\n===== fold flags and bright / dark shares (skill rule, per setting) =====")
    tnum = rec.dpi.map({t: i for i, t in enumerate(times)})
    for k, nm in enumerate(names):
        fr = rec[f"s{k}_folded"].mean()
        P(f"{nm}: flagged {int(rec[f's{k}_folded'].sum())} of {len(rec)} scans ({100 * fr:.0f} %); median bright share {rec[f's{k}_frac_bright'].median():.3f} (flag threshold {SK.FOLD_OFF}), median dark share {rec[f's{k}_frac_dark'].median():.3f}"
          + (f"\n  WARNING more than {100 * MANY_FLAGS:.0f} % of scans are flagged: the fixed thresholds do not suit this tissue; the flag cannot separate folded disks here. Calibrate on review sheets (fold_review.py) or use the relative flag below before excluding or trimming anything." if fr > MANY_FLAGS else ""))
    k = 0; fb = rec["s0_frac_bright"]; hi = fb.median() + 3 * 1.4826 * (fb - fb.median()).abs().median()
    P(f"relative flag (bright share above median + 3 robust SD = {hi:.3f}, or circle_fill < {SK.FOLD_FILL}): {int(((fb > hi) | (rec.circle_fill < SK.FOLD_FILL)).sum())} scans")
    rec["rel_folded"] = (fb > hi) | (rec.circle_fill < SK.FOLD_FILL)
    P("by time:"); P(rec.groupby("dpi").agg(n=("key", "size"), flagged=("s0_folded", "sum"), relative_flag=("rel_folded", "sum"), bright=("s0_frac_bright", "mean"), dark=("s0_frac_dark", "mean")).reindex(times).round(4).to_string())
    P(f"by {glab}:"); P(rec.groupby("grp").agg(n=("key", "size"), flagged=("s0_folded", "sum"), relative_flag=("rel_folded", "sum"), bright=("s0_frac_bright", "mean"), dark=("s0_frac_dark", "mean")).round(4).to_string())
    for nm, col in (("flag", "s0_folded"), ("bright share", "s0_frac_bright"), ("dark share", "s0_frac_dark")):
        r = stats.spearmanr(tnum, rec[col].astype(float)); P(f"{nm} vs time order: Spearman {r.statistic:+.3f}, p={r.pvalue:.2g}" + ("  <-- flag rises with time: it may be reacting to infection" if nm == "flag" and r.statistic > 0.1 and r.pvalue < 0.01 else ""))
    kt = [k for k, (_, tr, _) in enumerate(sets) if tr > 0]
    if kt:
        k = kt[0]; w = rec.pivot_table(index=["id", "grp"], columns="dpi", values=f"s{k}_trimmed_frac").reset_index()
        P(f"trimmed share ({names[k]}) by {glab} and time (a trim that removes more from one group, or whose share changes differently over time, changes results):")
        P(rec.pivot_table(index="grp", columns="dpi", values=f"s{k}_trimmed_frac")[times].round(3).to_string())
        gs = [g[times[0]].dropna().values for _, g in w.groupby("grp") if len(g) >= 3]
        if len(gs) > 1: P(f"  first time point, difference between groups: Kruskal-Wallis p={stats.kruskal(*gs).pvalue:.2g}")
        if len(times) > 1:
            w["ch"] = w[times[1]] - w[times[0]]; gs = [g.ch.dropna().values for _, g in w.groupby("grp") if len(g) >= 3]
            if len(gs) > 1: P(f"  change {times[0]}->{times[1]}: " + ", ".join(f"{g} {v:+.4f}" for g, v in w.groupby("grp").ch.mean().items()) + f"; Kruskal-Wallis p={stats.kruskal(*gs).pvalue:.2g}")
    rec.to_csv(out / "scans.csv", index=False)
    P(f"\nroutes for downstream scripts: {[str(out / n) for n in names]}")

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("batch"); p.add_argument("pixels"); p.add_argument("out")
    p.add_argument("--settings", default="0:0,0.05:0,0.05:0.2"); p.add_argument("--classes"); p.add_argument("--jobs", type=int, default=6)
    main(p.parse_args())
