# 01_preprocessing · Preprocessing: inventory, calibration, masks

Reads the raw ENVI cubes (BIP, 2180 x 2180 x 950 bands). Reflectance = (raw - black) / (white - black). Finds the disk on a binned NDVI map and saves masks (green, disk = RANSAC circle, core, lesion = NDVI < median - 0.12, offangle = NIR plateau > 20 % from disk median). Writes disk-mean spectra (whole disk and lesion-free), QC columns, previews, and compact per-pixel cubes for pixel-level work.


| Script | Purpose |
|---|---|
| `batch_spectra.py` | Batch: calibrated tissue mean/std spectra (400-900 nm) + RGB previews for every sample cube. |
| `check_new_uploads.sh` | Exp5: look for raw cubes that were missing on 2026-11-26 and are now on the NAS (full size, not still copying). Prints: batch running?, list of usable cubes not yet in batch_v1/cubes, and cubes still growing. |
| `colour.py` | Reflectance spectra -> CIE XYZ, CIELAB, sRGB (what the eye sees), same maths as the HyperBird system's hsi2color_zarr.py: CIE 1931 2-degree colour-matching functions and a CIE D illuminant (default D65) from reference/D_… |
| `design.py` | Experimental design, read from design.json (in the working folder, or the path in $HB_DESIGN). |
| `inventory.py` | Inventory ENVI hyperspectral cubes on a drive: reads headers only, no pixel data. |
| `pixel_export.py` | Export a compact per-pixel reflectance cube for each disk, for pixel-level analysis (e.g. mycelium patches). Same calibration as batch_spectra.py (R = (raw - K) / (W - K), cached refs in BATCH_OUT/refs), then spatial bin… |
| `preview_cube.py` | Calibrated RGB preview + mean spectra for one ENVI cube (read-only on the source drive). |
| `scan_times.py` | Scan time of every August cube from the .raw file mtime (verified to be the real scan time: 26 s cadence). Writes scan_times.csv: folder, name, scan (session), minutes since that session's first cube, pos (order in sessi… |

Support files: `D_illuminants.mat`, `design.json`
