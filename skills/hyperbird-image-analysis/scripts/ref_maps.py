"""2D maps of reference/sample cubes at one band (every STRIDE-th line) to look for
machine-applied masks or shading. Usage: ref_maps.py OUT.png NAME=path.hdr ..."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from spectral.io import envi

STRIDE, NM = 4, 650
out, items = sys.argv[1], [a.split("=", 1) for a in sys.argv[2:]]
maps = {}
for name, hdr in items:
    img = envi.open(hdr)
    wl = np.array([float(w) for w in img.metadata["wavelength"]])
    b = int(np.argmin(np.abs(wl - NM)))
    mm = img.open_memmap(interleave="bip", writable=False)
    maps[name] = np.stack([mm[l, :, b] for l in range(0, mm.shape[0], STRIDE)]).astype(np.float32)
    print(name, "min/median/max", np.percentile(maps[name], [0, 50, 100]).round(1), flush=True)
np.savez_compressed(out.replace(".png", ".npz"), **maps)

n = len(maps)
fig, ax = plt.subplots(2, n, figsize=(4.2 * n, 8))
for i, (k, m) in enumerate(maps.items()):
    im = ax[0, i].imshow(m, aspect=STRIDE ** -1 * 1, cmap="gray",
                         vmin=np.percentile(m, 1), vmax=np.percentile(m, 99))
    ax[0, i].set_title(f"{k} @ {NM} nm (y = line/{STRIDE})"); fig.colorbar(im, ax=ax[0, i], shrink=0.6)
    lines = np.arange(m.shape[0]) * STRIDE
    for c0, c1, lab in [(0, 150, "cols 0-150"), (1020, 1170, "cols 1020-1170"), (2040, 2190, "cols 2040-2190")]:
        ax[1, i].plot(lines, m[:, c0:c1].mean(1), label=lab, lw=1)
    ax[1, i].set(xlabel="scan line", ylabel="counts", title=f"{k}: line profiles"); ax[1, i].legend(fontsize=7)
fig.tight_layout(); fig.savefig(out, dpi=90)
