"""Exp5 full run, one worker: for chunks of 8 disks -> export HyperBird pixel cubes (0,1,2,3,6 dpi), register BB->HB, zone table.
Usage: bb_align_run.py WORKER NWORKERS"""
import sys, subprocess, time, os
import pandas as pd
w, n = int(sys.argv[1]), int(sys.argv[2]); PY = os.path.expanduser("~/.venvs/hb/bin/python")
ROOT = "/path/to/raw_data/Exp5_11102026"
ms = pd.read_csv("missing_scans_2026-11-26.csv"); ids = ms.pos[ms["6dpi"] == "ok"].tolist()
inv = pd.read_csv("inventory_exp5.csv"); inv = inv[inv.folder.str.endswith("raw") & inv.id.notna()]
chunks = [ids[i:i + 8] for i in range(0, len(ids), 8)][w::n]
env = dict(os.environ, HB_NAME_RE=r"^(?P<id>\d+)_(?P<group>[^_]+)_(?P<rep>\d+)_(?P<cond>[^_]+)$")
for ch in chunks:
    x = inv[inv.id.isin(ch)]; only = ";".join(x.folder + "/" + x.name); s = ",".join(map(str, ch))
    print(time.strftime("%H:%M:%S"), "chunk", s, flush=True)
    subprocess.run([PY, "pixel_export.py", ROOT, "inventory_exp5.csv", "batch_v1", "bb_align/pixels", "--only", only], env=env)
    subprocess.run([PY, "-W", "ignore", "bb_hb_register.py", "bb_align/pixels", "bb_align", "3", s])
    while subprocess.run(["pgrep", "-f", "bb_maps.py"], capture_output=True).returncode == 0: time.sleep(30)
    subprocess.run([PY, "-W", "ignore", "bb_hb_zones.py", "bb_align/pixels", "bb_align/bbmaps", "bb_align/reg", "bb_align/zones.csv", "3", s])
print("WORKER DONE", flush=True)
