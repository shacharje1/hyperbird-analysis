# 02_disease_scoring · Disease scoring from BlackBird

BlackBird hyphae and spore percentages per disk and day (1-10 dpi), and mycelium probability maps from the BlackBird images (`hyphae_patch.py` features + random-forest model `hyphae_rf2.pkl`, trained on the sKarad set). The per-disk severity index (slope of hyphae % over 1-10 dpi) is computed by `load()` in `06_genotype_severity/exp45_genotype_perday.py`.


| Script | Purpose |
|---|---|
| `bb_maps.py` | Mycelium probability map of BlackBird PNGs (hyphae_patch features + sKarad model hyphae_rf2.pkl), read from the day folders. Out: OUT/<dpi>dpi__<name>.npz with p (patch grid, 128 full-res px ~150 um), tissue. Resumable. … |
| `bb_veins_hyphae.py` | Do powdery-mildew hyphae follow the leaf veins? BlackBird RGB images (~1.2 um/px), one disk x one day per call. |
| `bb_veins_hyphae_run.py` | Run bb_veins_hyphae.run over all Exp5 BlackBird images of the given days. Resumable. Usage: bb_veins_hyphae_run.py OUTDIR JOBS DPI[,DPI..] |
| `bb_veins_hyphae_stats.py` | Summary of bb_veins_hyphae_run.py: do hyphae concentrate on / near veins, and do they run along them? Exp5, 3-5 dpi. |
| `blackbird_long.py` | Blackbird workbooks (Hyphal2019Net2, SporeNet3) -> one long table (sample, kind, dpi, date, pct, inf, clr, all, id, group, rep, cond). Usage: blackbird_long.py HYPHAL.xlsx SPORE.xlsx OUT.csv |
| `exp5_blackbird.py` | Exp5: Blackbird resistance measures (hyphae, spores) per accession x isolate, and their link to the HyperBird spectra. |
| `hyphae_patch.py` | Patch classifier for powdery-mildew mycelium on BlackBird RGB images (~1.2 um/px). Work at 1/2 res; patches P x P (P=64 -> ~150 um). Per-patch features from: min channel (whiteness), saturation, brightness, Sato ridges (… |

Support files: `hyphae_rf2.pkl`
