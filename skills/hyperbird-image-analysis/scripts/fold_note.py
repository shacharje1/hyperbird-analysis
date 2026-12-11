"""Flagged disks: at the end of EVERY analysis, say how many disks carry a fold flag, which ones, and what was done
with them in that analysis (kept, left out, or not part of it for another reason). Printed and written to
OUTDIR/flagged_disks.csv, so no analysis hides a silent exclusion.

Which flag: 'folded_rel' from the batch (bright share unusual for this experiment, or circle fill < 0.90) when the
input has it; else the same rule computed from 'frac_bright' / 'circle_fill' of the input; else the batch's fixed
'folded' column. The rule used is printed.

  flag_note(table, used, left_out, out, what, why)     table: one row per scan with id, dpi and the fold columns
  flag_note_summary(summary.csv, used, exclude_folded, out, what)   for scripts that read summary.csv
Also: fold_note.py TABLE.csv [OUTDIR]   prints the list for a summary.csv or an indices CSV (every disk counted as kept).
"""
import sys
from pathlib import Path

import pandas as pd

FOLD_FILL = 0.90      # same as batch_spectra.FOLD_FILL
DISH_BIG = 0.10       # mask fix: scans with more than this share of the disk removed are listed
MANY = 0.30
SHOW = 40             # disks listed on screen; the CSV always has all of them


def rel_flag(t):
    """(flag per scan, the rule in words) or (None, '') when the table has no fold information."""
    if "folded_rel" in t:
        return t.folded_rel.astype(bool), "relative rule of the batch run (bright share unusual for this experiment, or circle fill < 0.90)"
    if "frac_bright" in t and t.frac_bright.notna().any():
        fb = t.frac_bright.astype(float); med = fb.median(); cut = med + 3 * 1.4826 * (fb - med).abs().median()
        f = fb > cut
        if "circle_fill" in t:
            f = f | (t.circle_fill.astype(float) < FOLD_FILL)
        return f.fillna(False), f"bright share above {cut:.3f} (median + 3 robust SD of the scans in this table) or circle fill below {FOLD_FILL}"
    if "folded" in t:
        return t.folded.fillna(False).astype(bool), "fixed thresholds of the batch run (the input has no bright share, so the relative rule could not be used)"
    return None, ""


def maskfix_note(t, out=None, what="analysis", P=print):
    """Mask fix (--bg-fix): how many scans had plate or agar removed from inside the disk outline, and which lost a lot."""
    if "dish_share" not in t or not (t.dish_share.fillna(0).astype(float) > 0).any():
        return None
    v = t.dish_share.fillna(0).astype(float); lab = "series" if "series" in t else "group" if "group" in t else None
    big = t[v > DISH_BIG].assign(removed_pct=(100 * v[v > DISH_BIG]).round(1)).sort_values("removed_pct", ascending=False)
    P(f"\n[mask fix] {what}: plate or agar inside the disk outline was removed in {int((v > 0).sum())} of {len(t)} scans "
      f"(median {100 * v[v > 0].median():.1f} % of the disk where removed, max {100 * v.max():.1f} %). "
      f"More than {100 * DISH_BIG:.0f} % removed: {len(big)} scans on {big.id.nunique()} disks. These disks stay in the analysis with the tissue that is left.")
    cols = ["id"] + ([lab] if lab else []) + ["dpi", "removed_pct"]
    if len(big):
        P(big[cols].head(SHOW).to_string(index=False))
        if len(big) > SHOW:
            P(f"  ... and {len(big) - SHOW} more scans (all in mask_fix_removed.csv)")
    if out is not None:
        Path(out).mkdir(parents=True, exist_ok=True)
        t[v > 0].assign(removed_pct=(100 * v[v > 0]).round(1))[cols].sort_values("removed_pct", ascending=False).to_csv(Path(out) / "mask_fix_removed.csv", index=False)
        P(f"  List: {Path(out) / 'mask_fix_removed.csv'}")
    return big


def flag_note(table, used=None, left_out=None, out=None, what="analysis", why="", P=print):
    """used: ids that went into the analysis (None = every id of the table). left_out: ids dropped BECAUSE of the flag."""
    t = table.copy()
    if "id" not in t or "dpi" not in t:
        from design import annotate
        t = annotate(t)
    maskfix_note(t, out, what, P)
    f, rule = rel_flag(t)
    if f is None:
        P(f"[flagged disks] {what}: the input has no fold columns, so flagged disks could not be listed. Nothing was left out because of folding.")
        return None
    t["_f"] = f.values
    left_out = set(left_out or []); used = set(t.id) - left_out if used is None else set(used)
    lab = "series" if "series" in t else "group" if "group" in t else None
    rows = []
    for i, g in t[t._f].groupby("id"):
        st = (f"left out, all time points ({why})" if i in left_out else "kept" if i in used
              else "not in this analysis for another reason (not in the compared groups, or a scan missing)")
        rows.append(dict(id=i, group=g[lab].iloc[0] if lab else "", flagged_at="; ".join(map(str, g.dpi)), n_scans_flagged=len(g),
                         max_bright_share=round(float(g.frac_bright.max()), 3) if "frac_bright" in g else None,
                         min_circle_fill=round(float(g.circle_fill.min()), 3) if "circle_fill" in g else None, in_this_analysis=st))
    R = pd.DataFrame(rows, columns=["id", "group", "flagged_at", "n_scans_flagged", "max_bright_share", "min_circle_fill", "in_this_analysis"])
    n_kept = int((R.in_this_analysis == "kept").sum()); n_out = int(R.in_this_analysis.str.startswith("left out").sum()); n_other = len(R) - n_kept - n_out
    P(f"\n[flagged disks] {what}: {int(t._f.sum())} of {len(t)} scans flagged, on {len(R)} of {t.id.nunique()} disks. Rule: {rule}.")
    if t._f.mean() > MANY:
        P(f"  NOTE {100 * t._f.mean():.0f} % of scans are flagged: this rule does not suit the tissue and cannot single out folded disks here.")
    if len(R) and t._f.mean() > MANY:
        P(f"  {len(R)} disks carry a flag; they are not listed here (all in flagged_disks.csv).")
    elif len(R):
        P(R.head(SHOW).to_string(index=False))
        if len(R) > SHOW:
            P(f"  ... and {len(R) - SHOW} more disks (all in flagged_disks.csv)")
    P(f"  What was done: {n_kept} flagged disks kept in the analysis, {n_out} left out"
      + (f", {n_other} not part of this analysis for another reason" if n_other else "")
      + ("." if n_out else ". No disk was left out because of a flag."))
    if out is not None:
        Path(out).mkdir(parents=True, exist_ok=True); R.to_csv(Path(out) / "flagged_disks.csv", index=False)
        P(f"  List: {Path(out) / 'flagged_disks.csv'}")
    return R


def flag_note_summary(sum_csv, used=None, exclude_folded=False, out=None, what="analysis", P=print):
    from design import annotate
    s = pd.read_csv(sum_csv); t = annotate(s); left = set()
    if exclude_folded:
        from fold_review import exclusion
        drop = exclusion(s, Path(sum_csv).parent, verbose=False)
        left = set(t.id[[k in drop for k in zip(t.folder, t.name)]])
    return flag_note(t, used, left, out, what, "--exclude-folded: confirmed in fold_review.csv, or flagged at the first scan and not reviewed", P)


if __name__ == "__main__":
    flag_note(pd.read_csv(sys.argv[1]), out=sys.argv[2] if len(sys.argv) > 2 else None, what=Path(sys.argv[1]).name)
