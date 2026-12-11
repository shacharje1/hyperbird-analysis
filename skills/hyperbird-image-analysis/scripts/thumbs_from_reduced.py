"""True-colour thumbnails of each disk from the reduced cubes, for the blind fold review when the batch pass wrote no
thumbs/ (older batches) or the raw cubes are gone. Same colour maths as the batch previews (colour.to_srgb, no stretching).
Writes OUT/thumbs/<key>.png and copies BATCH_OUT/summary.csv to OUT, so `fold_review.py OUT` works without touching BATCH_OUT.
With --flag-rel the copied summary's 'folded' column is replaced by the relative flag (bright share above the experiment's
median + 3 robust SD, or circle_fill < 0.90), computed from SCANS.csv of settings_sensitivity.py.
Usage: thumbs_from_reduced.py BATCH_OUT PIXELS OUT [--flag-rel SCANS.csv] [--only-flagged]"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from colour import to_srgb
from design import annotate

def main(a):
    batch, px, out = Path(a.batch), Path(a.pixels), Path(a.out); (out / "thumbs").mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(batch / "summary.csv"); s["key"] = s.folder.str.replace("/", "__") + "__" + s.name
    if a.flag_rel:
        r = pd.read_csv(a.flag_rel).set_index("key"); s["folded"] = s.key.map(r.rel_folded).fillna(False).astype(bool)
    ann = annotate(s); ann["disk"] = ann.series + "#" + ann.id.astype(str)
    keep = ann[ann.disk.isin(ann.disk[ann.folded.astype(bool)])] if a.only_flagged else ann
    s[s.key.isin(ann.key)].drop(columns="key").to_csv(out / "summary.csv", index=False)
    n = 0
    for k in keep.key:
        dst = out / "thumbs" / f"{k}.png"; f = px / f"{k}.npz"
        if dst.exists() or not f.exists(): continue
        z = np.load(f); R = z["R"][::2, ::2].astype(np.float32); wl = z["band_nm"].astype(float); vis = wl <= 780
        plt.imsave(dst, np.nan_to_num(np.clip(to_srgb(np.nan_to_num(R[..., vis]), wl[vis]), 0, 1))); n += 1
    print(f"{n} thumbnails written to {out / 'thumbs'} ({len(keep)} scans of {keep.disk.nunique()} disks" + (f"; {int(ann.folded.sum())} scans flagged" if "folded" in ann else "") + ")")

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("batch"); p.add_argument("pixels"); p.add_argument("out"); p.add_argument("--flag-rel"); p.add_argument("--only-flagged", action="store_true")
    main(p.parse_args())
