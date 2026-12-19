# RELiT: reliable imputation of missing modalities with calibrated prediction intervals

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25428820.svg)](https://doi.org/10.5281/zenodo.25428820)

Code for the manuscript *"Reliable imputation of missing modalities in multimodal Alzheimer's disease data using calibrated prediction intervals"* (revised version, December 2026).

RELiT imputes missing modalities in multimodal biomarker data with nuclear-norm low-rank completion (soft-impute, with diagnosis as an always-observed covariate), and attaches to every imputed value a prediction interval calibrated within modality-by-diagnosis groups. Calibration values are created by hiding observed blocks that follow the missingness patterns present in the data, cross-fitted over participant folds. Intervals of groups with too few calibration values receive a fallback quantile and are flagged. Coverage is evaluated empirically; no formal coverage guarantee is claimed.

## Data

**No data are included in this repository.**

- **ADNI.** Data are available to qualified researchers on application at https://adni.loni.usc.edu, under the ADNI Data Use Agreement. ADNI data and any files derived from them (feature matrices, per-value outputs, result tables) must not be redistributed. Download the ADNIMERGE2 R package data yourself and keep it outside version control. The `.gitignore` excludes the usual locations.
- **UCI Multiple Features.** This dataset is public at https://archive.ics.uci.edu/dataset/72/multiple+features. The scripts read the six `mfeat-*.csv` files (one header row, label in the last column), as distributed with the `mvlearn` package, from `data_uci/`.

## Files (`relit/`)

| File | Purpose |
|---|---|
| `relit_core.py` | Masks (MCAR, bounded diagnosis-dependent, real patterns), pattern-matched hiding, soft-impute and out-of-sample fold-in, cross-fitted residuals, feature scales, group quantiles with fallback |
| `run_v6.py` | All experiments: imputers, interval methods, ablations, reliability signals, inductive downstream evaluation, sensitivity analysis |
| `analyze_v6.py` | Builds every reported number, table body and figure from the run outputs (participant-level cluster bootstrap, permutation tests) |
| `fill_tables.py` | Inserts the generated table bodies into the LaTeX manuscript |
| `build_adni_features.py`, `build_adni_views.py` | Build the 805-participant ADNI baseline feature matrix from ADNIMERGE2 |
| `patterns.py` | Empirical baseline modality-availability patterns of ADNI-GO/ADNI-2 by diagnosis |
| `extra_numbers.py` | Feature-level coverage and original-unit interval half-widths |
| `graph_diagnostic.py`, `relit.py`, `run_feat.py`, `relit_feat.py` | Cross-modal kNN-graph overlap diagnostic and its helpers |

## Reproducing the analysis

```bash
pip install -r requirements.txt
cd relit
# 1. Build the ADNI cohort from your own ADNIMERGE2 download (kept private)
python build_adni_features.py <ADNIMERGE2>/data ../data_private/adni_features.npz
python patterns.py <ADNIMERGE2>/data ../data_private/real_patterns.csv
# 2. Run the experiments (single-threaded: export OMP_NUM_THREADS=1)
python run_v6.py --dataset adni --mode mcar
python run_v6.py --dataset adni --mode mar --rates 0.3 0.5 0.7
python run_v6.py --dataset adni --mode real
python run_v6.py --dataset adni --mode mcar --nodx
python run_v6.py --dataset adni --mode mcar --sens --rates 0.5 --seeds 103 107 109 113 127
python run_v6.py --dataset uci --mode mcar
# 3. Tables and figures
python analyze_v6.py ../results_private ../analysis
```

Evaluation seeds are 103, 107, 109, 113, 127, 131, 137, 139, 149 and 151 (ten per masking probability for ADNI, the first five for UCI). These seeds were not used while the method was being developed. Runtime is roughly 3 minutes per ADNI MCAR setting and 10–25 minutes per UCI setting on one CPU core.

## Citation

If you use this code, please cite the manuscript (citation details will be added on publication) and the archived code:

Al-Omairi L, Al-Quraishi T, Albahri OS, Nowrozy R, Alrikaby Z, Hussien NA, Abawajy J. *RELiT: reliable imputation of missing modalities in multimodal Alzheimer's disease data using calibrated prediction intervals (code)*, version 1.0.0. Zenodo; 2026. https://doi.org/10.5281/zenodo.25428820
