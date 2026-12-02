# 09_mycelium_frontier · Pixel level: tissue at the mycelium frontier (Exp5)

Per-pixel HyperBird cubes (2 x 2 bin, 48 x 10-nm bands) registered to the same-day BlackBird image; zones on the colony and at 10-150, 160-300, 310-600 um from its edge vs tissue > 600 um from any mycelium; 180-degree rotated colony map as null; Wilcoxon across leaves.


| Script | Purpose |
|---|---|
| `bb_add_new.sh` | Exp5: add HyperBird cubes that arrived after the first alignment run (1 dpi 238-291, 2 dpi 045, disks 285-303 on 0-3 dpi) |
| `bb_align_run.py` | Exp5 full run, one worker: for chunks of 8 disks -> export HyperBird pixel cubes (0,1,2,3,6 dpi), register BB->HB, zone table. Usage: bb_align_run.py WORKER NWORKERS |
| `bb_day_rerun.sh` | Helper / run script. |
| `bb_hb_register.py` | Exp5: register each BlackBird image onto the HyperBird pixel cube of the SAME disk and SAME day (1, 2, 3, 6 dpi). bb_register.register_bb (vein maps: BB greenness vs HB NDVI), constrained as found on sKarad: mirrored, an… |
| `bb_hb_zones.py` | Exp5: HyperBird pixels on / around / far from mycelium located on the BlackBird image of the same disk. Mycelium: BB patch map (bb_maps.py, 128 px cells ~150 um), colony = p >= 0.85 in connected groups of >= 4 cells; 'an… |
| `bb_hb_zones_day.py` | Exp5: HyperBird pixels on / around / far from the mycelium seen on the BlackBird image of the SAME day (1, 2, 3, 6 dpi). No information from later days is used. Mycelium = BB patch map (150 um cells), colony = p >= 0.85 … |
| `bb_register.py` | Register a BlackBird RGB image (~1.2 um/px) onto the HyperBird 0.5 dpi centred frame (10.6 um/px) of the same disk. Vein maps: HyperBird = high-pass NDVI (pixel_register.vein_map); BlackBird = high-pass greenness g = G/(… |
| `bb_register2.py` | Exp5 variant of bb_register.register_bb: same vein maps and same output dict (works with bb_register.bb_to_hb), but the translation is searched only within +-MAXSH HB px of the disk centre (masked normalised cross-correl… |
| `bb_zone_analysis.py` | Exp5 zone test: HyperBird pixels on / near / mid-distance from mycelium vs far-away leaf pixels on the same disk and day. contrast = zone / far - 1 (%, bands) or zone - far (indices), per disk, per day null = same footpr… |
| `bb_zone_day_analysis.py` | Exp5 frontier test, same-day mycelium only: HyperBird tissue inside / around the mycelium seen on that day's BlackBird image vs far-away tissue (> 600 um from any mycelium) on the same disk and day. contrast = zone / far… |
| `pixel_features.py` | Pixel-level features per disk from pixel_export.py cubes, aimed at whitish mycelium patches. Per pixel (2x2 binned, 10-nm bands, disk core = edge-shrunk disk from the batch run): blue = R455 whiteness / powder raises blu… |
| `pixel_register.py` | Register two pixel_export cubes of the same disk (different scan days) and map local spectral change. Registration (the disk shifts, rotates a little and grows 2-7% between scans, possibly by different amounts along and … |
| `pixel_within.py` | Within-leaf heterogeneity at each scan: local spots that differ from the rest of the same disk. For every exported cube (pixel_export.py), on disk-core pixels that are not glare and not veins: per-pixel indices: flat = R… |
