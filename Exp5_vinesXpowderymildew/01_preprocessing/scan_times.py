"""Scan time of every August cube from the .raw file mtime (verified to be the real scan time: 26 s cadence).
Writes scan_times.csv: folder, name, scan (session), minutes since that session's first cube, pos (order in session).
Read-only on the NAS (stat only).
Usage: python scan_times.py ROOT inventory_aug.csv scan_times.csv
"""
import os
import sys

import numpy as np
import pandas as pd

SCAN = {"8-12-2025_0dpi": "Aug12 AM", "8-12-2025_1dpi": "Aug12 PM", "fast try": "Aug12 PM",
        "8-14-2025_3dpi": "Aug14", "5 dpi pt2": "Aug17", "6dpi_pt1": "Aug17"}


def main(root, inv_csv, out):
    inv = pd.read_csv(inv_csv)
    inv = inv[~inv.name.str.contains("white|black", case=False) & inv.has_raw].copy()
    inv["scan"] = inv.folder.map(lambda f: next(v for k, v in SCAN.items() if k in f))
    inv["mtime"] = [os.stat(os.path.join(root, f, n + ".raw")).st_mtime for f, n in zip(inv.folder, inv.name)]
    inv = inv.sort_values("mtime")
    g = inv.groupby("scan").mtime
    inv["minutes"] = (inv.mtime - g.transform("min")) / 60
    inv["pos"] = g.cumcount()
    inv[["folder", "name", "scan", "minutes", "pos", "mtime"]].to_csv(out, index=False)
    print(inv.groupby("scan").minutes.agg(["count", "max"]).round(1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
