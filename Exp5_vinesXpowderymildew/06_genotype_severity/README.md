# 06_genotype_severity · Severity vs spectra within genotype

Spearman correlation of every spectral feature with the severity index inside each genotype, per scan day and over time. `exp45_genotype_perday.py` also holds the shared loader (`load()`, `EXP`) that later stages import.


| Script | Purpose |
|---|---|
| `exp45_genotype_findings.py` | Per-genotype findings from exp45_genotype_perday.py (severity index vs spectra) and exp45_force_groups.py (forced groups). |
| `exp45_genotype_perday.py` | Inside each genotype, per disk: severity vs every spectral feature, on each scan day separately and over time. |
| `exp45_genotype_regression.py` | Per genotype (vine), all isolates pooled: linear regression of the hyperspectral signal on BlackBird hyphae % at 6 dpi. |
| `exp45_genotype_screen.py` | Which hyperspectral features track disease severity inside each genotype? Exp4 + Exp5, BlackBird hyphae % at 6 dpi. |
| `exp45_genotype_screen_days.py` | Day by day view of exp45_genotype_screen.py: severity fixed = BlackBird hyphae % at 6 dpi; spectra / indices of every scan day. fig_days_spectra.png rho of reflectance and of the spectrum slope with hyphae 6 dpi, mean of… |
| `exp45_recurring_changes_fig.py` | Figure: the change patterns that recur across genotypes, high- vs low-severity disks over time, per genotype, both experiments. |
| `exp45_recurring_levels_fig.py` | Figure (levels, not change from 0 dpi): the patterns that recur across genotypes, high- vs low-severity disks over time, per genotype, both experiments. |
