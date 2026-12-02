"""Exp5: register each BlackBird image onto the HyperBird pixel cube of the SAME disk and SAME day (1, 2, 3, 6 dpi).
bb_register.register_bb (vein maps: BB greenness vs HB NDVI), constrained as found on sKarad: mirrored, angle within +-8 deg,
fixed BB magnification (0.9141 HB px per BB/8 px, refined +-3 %). Writes OUT/reg/bbreg_<d>dpi__<tail>.json and a check image
(HB true colour | BB warped | checkerboard). Usage: bb_hb_register.py PIXELS OUT JOBS [free]"""
import sys, json, re
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from PIL import Image
from scipy import ndimage
from bb_register import register_bb, bb_to_hb
from bb_register2 import register_bb2
from pixel_register import centred
from pixel_features import load
Image.MAX_IMAGE_PIXELS = None
BB = Path("/path/to/raw_data/BlackBird/Exp5_11102026")
SCALE = 0.9141
def frame(hb):
    _, m = load(hb); ca = ndimage.center_of_mass(m["core"]); return dict(ca=[float(x) for x in ca], r=int(max(m["core"].shape) / 2) + 10)
def one(a):
    hb, out, free = a
    d, tail = re.match(r"Exp5_11102026_(\d+)dpi__raw__(.*)", hb.stem).groups(); num, disk = tail.split("_", 1)
    dst = out / "reg" / f"bbreg_{d}dpi__{tail}.json"
    if dst.exists(): return tail, d, "skip"
    f = next(BB.glob(f"*_{d}dpi")) / "1" / f"{num}-{disk}.png"
    if not f.exists(): return tail, d, "no BB image"
    try:
        im = np.asarray(Image.open(f).convert("RGB")); r0 = frame(hb)
        reg = register_bb(im, hb, r0) if free else register_bb2(im, hb, r0)
        json.dump(reg, open(dst, "w"))
        z = np.load(hb); nm = z["band_nm"].astype(float); R = z["R"]; bi = lambda w: int(np.argmin(abs(nm - w)))
        hrgb = np.stack([centred(R[..., bi(w)].astype(np.float32), *reg["ca"], reg["r"]) for w in (640, 550, 460)], -1)
        hrgb = np.clip(hrgb / np.percentile(hrgb[hrgb > 0], 99) * 255, 0, 255).astype(np.uint8)
        blk = im[: (im.shape[0] // 8) * 8, : (im.shape[1] // 8) * 8].reshape(im.shape[0] // 8, 8, im.shape[1] // 8, 8, 3).mean((1, 3))
        brgb = np.stack([bb_to_hb(blk[..., k], reg, 8) for k in range(3)], -1).clip(0, 255).astype(np.uint8)
        chk = hrgb.copy(); Y, X = np.indices(chk.shape[:2]); sq = ((Y // 60 + X // 60) % 2 == 0); chk[sq] = brgb[sq]
        Image.fromarray(np.concatenate([hrgb, brgb, chk], 1)).save(out / "check" / f"bbreg_{d}dpi__{tail}.jpg", quality=85)
        return tail, d, f"ncc {reg['ncc']:.3f} scale {reg['scale']:.4f} angle {reg['angle']:.1f} flip {reg['flip']} shift {reg['shift']}"
    except Exception as e: return tail, d, f"error {e!r}"
if __name__ == "__main__":
    px, out = Path(sys.argv[1]), Path(sys.argv[2]); (out / "reg").mkdir(parents=True, exist_ok=True); (out / "check").mkdir(exist_ok=True)
    free = sys.argv[-1] == "free"
    ids = set(int(x) for x in sys.argv[5].split(",")) if len(sys.argv) > 5 and sys.argv[5] != "free" else None
    todo = [(f, out, free) for f in sorted(px.glob("Exp5_11102026_[1236]dpi__raw__*.npz")) if ids is None or int(f.stem.split("__raw__")[1].split("_")[0]) in ids]
    with Pool(int(sys.argv[3])) as pool:
        for t, d, m in pool.imap_unordered(one, todo): print(d, t, m, flush=True)
