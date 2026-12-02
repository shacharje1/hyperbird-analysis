# 03_spectral_indices · Spectral indices

About 80 indices (Zarco-Tejada et al. 2018, Nature Plants, Suppl. Table 1) plus ARI, CIgreen and CIELAB from each disk-mean spectrum. PRI = (R570 - R531) / (R570 + R531) with +-5 nm windows (opposite sign to HyperBird's PRI). The pipeline version is `00_core_pipeline/indices.py`; `hb_*` scripts check whether HyperBird's own ROI outputs could replace the raw-cube route.


| Script | Purpose |
|---|---|
| `compute_indices.py` | Per-cube indices from a batch spectra CSV. |
| `hb_compare.py` | Check whether HyperBird's own processed ROI spectra can stand in for ours (the HyperBird reuse check). |
| `hb_spectra.py` | Fast route: build our batch CSVs from HyperBird's own processed outputs (no cube is re-read). |
