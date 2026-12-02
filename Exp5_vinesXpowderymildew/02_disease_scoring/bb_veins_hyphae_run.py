"""Run bb_veins_hyphae.run over all Exp5 BlackBird images of the given days. Resumable.
Usage: bb_veins_hyphae_run.py OUTDIR JOBS DPI[,DPI..]"""
import sys, json
from pathlib import Path
from multiprocessing import Pool
from bb_veins_hyphae import run
BB = Path("/path/to/raw_data/BlackBird/Exp5_11102026")
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
def one(a):
    d, f = a; dst = out / f"{d}dpi__{f.stem}.json"
    if dst.exists(): return "skip"
    try:
        r = run(str(f)); json.dump(r, open(dst, "w")); return "ok"
    except Exception as e:
        return f"err {f.name} {e}"
if __name__ == "__main__":
    jobs = [(d, f) for d in sys.argv[3].split(",") for f in sorted(next(BB.glob(f"*_{d}dpi")).joinpath("1").glob("*.png"))]
    print(len(jobs), flush=True)
    with Pool(int(sys.argv[2])) as p:
        for i, r in enumerate(p.imap_unordered(one, jobs)):
            if r != "skip" and (i % 25 == 0 or r.startswith("err")): print(i, r, flush=True)
    print("DONE", flush=True)
