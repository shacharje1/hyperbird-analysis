"""Fold review: which disks are folded, decided per DISK at the first scan and confirmed by eye, BLIND to group.

Why: the automatic flag (batch_spectra.py: circle_fill / frac_bright) is built so infection cannot trigger it,
but the final say is yours. A fold is visible in the true-colour image; a pre-symptomatic change is invisible by
definition -- so if you cannot see a fold, the disk stays in.

Rules (per disk = series + id, all its time points together):
  flagged at the first scan  -> suggested "exclude": at the first time point there is no infection effect yet,
                                so a flag there can only be geometry
  flagged only at later scans -> "review", NOT excluded automatically: that is where biology could hide
                                (or the disk curled while drying -- you decide from the images)
  never flagged               -> "keep"

Writes into BATCH_OUT:
  fold_review.csv            one row per flagged disk, BLIND (no group): code, scans flagged, reasons, suggestion,
                             and an empty column confirmed_folded -> fill in yes / no (blank = follow the suggestion)
  fold_review_key.csv        code -> disk/series (the un-blinding key; don't open it before you have reviewed)
  fold_review_sheet_N.png    contact sheets: each flagged disk across all time points (untitled thumbnails,
                             labelled with the blind code only -- group is not shown)
Re-running keeps what you already filled in.

--exclude-folded in pca_plsda.py / early_detection.py / compare_preproc.py uses exclusion() below: confirmed
"yes" disks, plus unreviewed disks flagged at the first scan; all time points of an excluded disk are dropped.

Usage: fold_review.py BATCH_OUT
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from design import TIMES, annotate

ROWS_PER_SHEET = 10


def _disk_table(s):
    """s: annotated summary (needs folded, fold_reason optional). One row per flagged disk."""
    s = s.copy()
    s["disk"] = s.series + "#" + s.id.astype(str)
    order = {t: i for i, t in enumerate(TIMES)}
    s["t_ix"] = s.dpi.map(order)
    rows = []
    for d, g in s.sort_values("t_ix").groupby("disk", sort=False):
        if not g.folded.astype(bool).any():
            continue
        first = g.iloc[0]
        f_first = bool(first.folded)
        later = [t for t, f in zip(g.dpi, g.folded.astype(bool)) if f and t != first.dpi]
        reasons = sorted({r for r in g.get("fold_reason", pd.Series(dtype=str)).fillna("") if r})
        rows.append(dict(disk=d, series=first.series, id=int(first.id), first_scan=first.dpi,
                         flagged_first_scan=f_first, flagged_later=";".join(map(str, later)),
                         reasons=" | ".join(reasons),
                         suggestion="exclude (folded at first scan)" if f_first else "review (flagged only later)"))
    return pd.DataFrame(rows, columns=["disk", "series", "id", "first_scan", "flagged_first_scan", "flagged_later",
                                       "reasons", "suggestion"])


def use_rel(summary):
    """The relative flag (batch_spectra collect(): folded_rel) replaces the fixed one when the batch wrote it."""
    return summary.assign(folded=summary.folded_rel.astype(bool)) if "folded_rel" in summary else summary


def exclusion(summary, batch_dir=None, verbose=True):
    """Return the set of (folder, name) scans to drop for --exclude-folded.
    summary: raw summary.csv DataFrame (must have 'folded'). Uses BATCH_OUT/fold_review.csv if present."""
    if "folded" not in summary:
        raise SystemExit("--exclude-folded: summary.csv has no 'folded' column (re-run batch_spectra.py)")
    s = annotate(use_rel(summary))
    s["disk"] = s.series + "#" + s.id.astype(str)
    tab = _disk_table(s)
    conf = {}
    rv = Path(batch_dir) / "fold_review.csv" if batch_dir else None
    if rv is not None and rv.exists() and (rv.parent / "fold_review_key.csv").exists():
        r = pd.read_csv(rv, dtype=str).fillna("").merge(pd.read_csv(rv.parent / "fold_review_key.csv", dtype=str),
                                                        on="code")
        conf = {d: v.strip().lower() for d, v in zip(r.disk, r.confirmed_folded) if v.strip()}
    drop_disks, n_conf, n_auto = set(), 0, 0
    for _, t in tab.iterrows():
        c = conf.get(t.disk)
        if c in ("yes", "y", "1", "true"):
            drop_disks.add(t.disk); n_conf += 1
        elif c in ("no", "n", "0", "false"):
            continue
        elif t.flagged_first_scan:
            drop_disks.add(t.disk); n_auto += 1
    if verbose:
        n_later = int((~tab.flagged_first_scan).sum()) if len(tab) else 0
        print(f"[folds] excluding {len(drop_disks)} disks ({n_conf} confirmed by eye, {n_auto} flagged at the first "
              f"scan and not yet reviewed); {n_later} disks flagged only later are KEPT"
              + ("" if conf else " -- no fold_review.csv decisions yet: run fold_review.py and check the sheets"),
              file=sys.stderr)
    keep = s[s.disk.isin(drop_disks)]
    return set(zip(keep.folder, keep.name))


def sheets(out, s, tab):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    thumbs = out / "thumbs"
    for f in out.glob("fold_review_sheet_*.png"):
        f.unlink()
    for k in range(0, len(tab), ROWS_PER_SHEET):
        part = tab.iloc[k:k + ROWS_PER_SHEET]
        fig, axs = plt.subplots(len(part), len(TIMES), figsize=(2.2 * len(TIMES), 2.3 * len(part)), squeeze=False)
        for i, (_, t) in enumerate(part.iterrows()):
            for j, tp in enumerate(TIMES):
                ax = axs[i, j]; ax.axis("off")
                hit = s[(s.disk == t.disk) & (s.dpi == tp)]
                if not len(hit):
                    continue
                h = hit.iloc[0]
                p = thumbs / f"{h.folder.replace('/', '__')}__{h['name']}.png"
                if p.exists():
                    ax.imshow(plt.imread(p))
                flag = " FLAG" if bool(h.folded) else ""
                ax.set_title(f"{t.code}  {tp}{flag}", fontsize=8, color="#b5470b" if flag else "black")
        fig.suptitle("Fold review (blind): is the disk physically folded / doubled over? Answer in fold_review.csv",
                     fontsize=9)
        fig.tight_layout(); fig.savefig(out / f"fold_review_sheet_{k // ROWS_PER_SHEET + 1}.png", dpi=90)
        plt.close(fig)


def main(a):
    out = Path(a.batch_out)
    summary = pd.read_csv(out / "summary.csv")
    if "folded" not in summary:
        raise SystemExit("summary.csv has no 'folded' column (re-run batch_spectra.py)")
    s = annotate(use_rel(summary))
    s["disk"] = s.series + "#" + s.id.astype(str)
    tab = _disk_table(s)
    rng = np.random.default_rng(12345)          # blind codes in random order, so code order says nothing about group
    tab = tab.iloc[rng.permutation(len(tab))].reset_index(drop=True)
    tab.insert(0, "code", [f"F{i + 1:03d}" for i in range(len(tab))])
    rv, kf = out / "fold_review.csv", out / "fold_review_key.csv"
    tab["confirmed_folded"] = ""
    if rv.exists() and kf.exists():              # keep decisions and codes already made
        old = pd.read_csv(rv, dtype=str).fillna("").merge(pd.read_csv(kf, dtype=str), on="code")
        prev = dict(zip(old.disk, old.confirmed_folded)); prev_code = dict(zip(old.disk, old.code))
        tab["confirmed_folded"] = tab.disk.map(prev).fillna("")
        used = set(prev_code.values())
        nxt = (f"F{i:03d}" for i in range(1, 10 ** 4) if f"F{i:03d}" not in used)
        tab["code"] = [prev_code.get(d) or next(nxt) for d in tab.disk]
        tab = tab.sort_values("code").reset_index(drop=True)
    blind = ["code", "first_scan", "flagged_first_scan", "flagged_later", "reasons", "suggestion", "confirmed_folded"]
    tab[blind].to_csv(rv, index=False)
    tab[["code", "disk", "series", "id"]].to_csv(kf, index=False)
    sheets(out, s, tab)
    n1 = int(tab.flagged_first_scan.sum()) if len(tab) else 0
    print(f"{len(tab)} of {s.disk.nunique()} disks flagged ({n1} at the first scan, {len(tab) - n1} only later) -> "
          f"{rv.name} + {(len(tab) + ROWS_PER_SHEET - 1) // ROWS_PER_SHEET} contact sheet(s), blind to group. "
          f"Fill confirmed_folded (yes/no) from the sheets; {kf.name} is the un-blinding key.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("batch_out")
    main(p.parse_args())
