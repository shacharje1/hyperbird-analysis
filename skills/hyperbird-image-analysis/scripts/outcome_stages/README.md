# Outcome stages (from the Exp4 / Exp5 pipeline)

The class-based analyses used for the grapevine powdery-mildew experiments, unchanged:

| Script | Question |
|---|---|
| `05_indices.py ROUTE` | indices incl. the Zarco-Tejada table, per disk and day |
| `06_first_day_nir.py MEASURES.csv ROUTE` | NIR change from the first to the second scan, defense vs disease |
| `07_drop_by_vine.py MEASURES.csv ROUTE` | the same per accession |
| `08_regreening_3to6.py MEASURES.csv BLACKBIRD_LONG.csv ROUTE` | change between the 4th and 5th scan (re-greening) |
| `09_sporulation.py MEASURES.csv ROUTE` | sporulating vs low-spore disks among colonized disks |
| `10_index_screen.py MEASURES.csv ROUTE` | every index x measure, defense vs disease |

ROUTE is a folder with `spectra_mean.csv` and `summary.csv` (a batch output, or one setting written by `settings_sensitivity.py`).
MEASURES.csv has one row per disk: id, group, cond, leaf, hyphae_10dpi, spores_10dpi (BlackBird).

Limits: they assume FIVE time points (`common.py`: first, second, fourth and fifth are used as 0, 1, 3 and 6 dpi), classes
defense < 25 % and disease >= 50 % hyphae at the last BlackBird day, a susceptible check called Chardonnay, and the isolate list in
`common.py`. Run them from this folder with `design.json` beside them. For other designs use `../class_gap_by_day.py`.
