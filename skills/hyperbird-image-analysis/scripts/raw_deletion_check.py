"""Before raw cubes are deleted: is everything that later work needs already extracted?  Reads only; deletes nothing.

Per cube of the inventory (analysed folders of design.json) it checks:
  spectrum   a row in BATCH_OUT/spectra_mean.csv
  record     BATCH_OUT/cubes/<key>.json (masks statistics, circle, fold QC)
  mask       BATCH_OUT/masks/<key>.npz
  preview    BATCH_OUT/previews/<key>.png and thumbs/<key>.png (needed by fold_review.py; cannot be rebuilt without raw)
  reduced    PIXELS/<key>.npz, the reduced per-pixel cube (pixel_export.py); with --load each file is opened and its
             size checked (catches files cut short by a network-drive error)
and per folder: cached references BATCH_OUT/refs/<folder>.npz.
A cube with no leaf tissue (tissue_px = 0) or a truncated .raw cannot have a reduced cube; these are listed, not counted as gaps.
Exit code 0 only if nothing is missing.  What is lost after deletion even then: any reprocessing from raw (other masks,
calibration, full spectral or spatial resolution below the reduced cube's 10 nm / 2x2 pixels).

Writes raw_deletion_check.csv to the working folder.
Usage: raw_deletion_check.py INVENTORY.csv BATCH_OUT PIXELS [--load]
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from design import ANALYSE

inv = pd.read_csv(sys.argv[1]); batch, px = Path(sys.argv[2]), Path(sys.argv[3]); load = "--load" in sys.argv
inv = inv[inv.folder.isin(ANALYSE) & ~inv.name.str.contains("white|black", case=False)]
sp = pd.read_csv(batch / "spectra_mean.csv", usecols=["folder", "name"]); have = set(sp.folder + "/" + sp.name)
rows = []
for r in inv.itertuples():
    key = f"{r.folder.replace('/', '__')}__{r.name}"; jp = batch / "cubes" / f"{key}.json"
    rec = dict(folder=r.folder, name=r.name, raw_ok=bool(r.has_raw and (r.size_ok is True or r.size_ok == True or not r.has_hdr)), spectrum=f"{r.folder}/{r.name}" in have, record=jp.exists(),
               mask=(batch / "masks" / f"{key}.npz").exists(), preview=(batch / "previews" / f"{key}.png").exists(), thumb=(batch / "thumbs" / f"{key}.png").exists(),
               reduced=(px / f"{key}.npz").exists(), no_tissue=False, reduced_loads=None)
    if rec["record"]:
        rec["no_tissue"] = json.loads(jp.read_text()).get("tissue_px", 1) == 0
    if load and rec["reduced"]:
        try:
            z = np.load(px / f"{key}.npz"); rec["reduced_loads"] = tuple(z["R"].shape[:2]) == tuple(int(v) for v in z["shape"])
        except Exception:  # noqa: BLE001
            rec["reduced_loads"] = False
    rows.append(rec)
d = pd.DataFrame(rows); table = Path("raw_deletion_check.csv"); d.to_csv(table, index=False)   # working folder, never BATCH_OUT
usable = d[d.raw_ok & ~d.no_tissue]
print(f"{len(d)} cubes in analysed folders; {int((~d.raw_ok).sum())} truncated or missing raw; {int(d.no_tissue.sum())} with no leaf tissue; {len(usable)} usable")
gaps = 0
for col, why in (("spectrum", "mean spectrum"), ("record", "cube record"), ("mask", "mask"), ("reduced", "reduced per-pixel cube"), ("preview", "preview (fold review)"), ("thumb", "thumbnail (blind fold review)")):
    m = usable[~usable[col]]; soft = col in ("preview", "thumb")
    print(f"  {why:30s} missing for {len(m):5d}" + ("  (review sheets only; decide whether you need them)" if soft and len(m) else "") + ("  e.g. " + ", ".join((m.folder + "/" + m.name).head(3)) if len(m) else ""))
    gaps += 0 if soft else len(m)
if load:
    bad = usable[usable.reduced & (usable.reduced_loads == False)]  # noqa: E712
    print(f"  reduced cubes that do not load   {len(bad):5d}" + ("  e.g. " + ", ".join((bad.folder + "/" + bad.name).head(3)) if len(bad) else "")); gaps += len(bad)
for f in sorted(set(d.folder)):
    if not (batch / "refs" / f"{f.replace('/', '__')}.npz").exists(): print(f"  cached references missing for {f}"); gaps += 1
print(f"cubes whose raw is truncated or missing (recover from the source before deleting anything): {', '.join((d[~d.raw_ok].folder + '/' + d[~d.raw_ok].name).head(10)) or 'none'}")
print("RESULT: " + ("nothing missing; raw cubes of the analysed folders can be deleted if a backup policy allows" if gaps == 0 else f"{gaps} gaps; do NOT delete yet") + f"  (table: {table.resolve()})")
sys.exit(0 if gaps == 0 else 1)
