# AD-DIFFI

Code and notebooks for **"Enrichment-Based Feature Importance for Isolation Forests with Mixed-Type Data"**
(Yu Hidaka, Toru Imai, Katsuhiro Omae).

AD-DIFFI is an enrichment-based extension of DIFFI (Depth-based Isolation Forest Feature Importance)
for Isolation Forest models fitted to tabular data that contain both continuous and binary features.
It is designed to reduce the feature-type asymmetry of the original DIFFI score.

## Method overview

AD-DIFFI is computed on a fitted Isolation Forest; the trees are not refitted.

1. **Unscaled split imbalance.** Each split is weighted by the imbalance of its training counts, without rescaling.
2. **Node-level outlier enrichment.** For each split, the absolute difference between the proportions of
   model-defined outliers in the two child nodes is used as the contribution.
   Model-defined outliers are identified with `model.predict(X) == -1`.
3. **Inverse path-length weighting.** Contributions are weighted by the inverse of the path length.
4. **Root-Split-Only (RSO) eligibility.** A binary feature is eligible only at the root split of a tree.
   Continuous features are eligible at every split.
5. **Hybrid permutation standardization.** The raw score of each feature is standardized against a
   feature-specific permutation reference, computed with the fitted forest held fixed.
   Model-defined outlier labels are recomputed after each permutation.
   - Binary features: exact enumeration when the number of distinct placements is at most 10,000.
   - Otherwise (and for continuous features): Monte Carlo permutation with B = 100 draws.

Three scores are compared throughout the repository:

| Name in the code and paper | Description |
|---|---|
| Original DIFFI | Depth-based DIFFI with tree-level grouping of in-bag observations |
| Raw AD-DIFFI | Enrichment-based score with RSO eligibility, without standardization |
| Hybrid-standardized AD-DIFFI | Raw AD-DIFFI standardized against the permutation reference |

Features without eligible split support, and features whose reference standard deviation is not positive and finite,
are treated as not evaluable (reported as NA) and are never used to pad the top-k selection.

## Repository structure
```text
AD-DIFFI/
├── notebooks/
│   ├── 01_simulation_feature_type_asymmetry.ipynb
│   ├── 02_simulation_binary_signal_vs_noise.ipynb
│   ├── 03_simulation_Validation_of_Hybrid_Permutation_Standardized_AD_DIFFI.ipynb
│   ├── 04_Real_World_Analysis_Raw_Thyroid.ipynb
│   ├── 05_Real_World_Analysis_Raw_Thyroid_subset.ipynb
│   ├── 06_Real_World_Analysis_Stroke.ipynb
│   ├── 07_Real_World_Analysis_Breast_cancer.ipynb
│   └── 08_Real_World_Analysis_Hepatitis.ipynb
├── scripts/
│   ├── depth_purity_s1.py
│   ├── plot_fig_s2.py
│   └── validate_permutation_budget.py
├── src/ad_diffi/
│   ├── __init__.py
│   ├── baseline_method.py      # Original DIFFI
│   ├── core.py                 # Raw AD-DIFFI
│   ├── permutation.py          # Hybrid permutation standardization
│   └── legacy/                 # Superseded modules kept for reference only
├── tests/
│   ├── test_core.py
│   ├── test_permutation.py
│   └── test_raw_equivalence.py
├── .gitignore
├── requirements.txt
└── README.md
```
The three modules `baseline_method.py`, `core.py`, and `permutation.py` are the public implementation.
Everything under `src/ad_diffi/legacy/` is superseded, is not imported by `ad_diffi`, and is not used by the notebooks.

## Installation

```bash
git clone [https://github.com/yu-hidaka/AD-DIFFI.git](https://github.com/yu-hidaka/AD-DIFFI.git)
cd AD-DIFFI
pip install -r requirements.txt
export PYTHONPATH=src        # Windows (PowerShell): $env:PYTHONPATH = "src"
```

The notebooks are written for Google Colab. The first cell of each notebook clones this repository
into `/content/AD-DIFFI` and adds `src/` to the import path. If a Colab runtime holds an older clone,
delete `/content/AD-DIFFI` and run the first cell again.

## Notebooks

| Notebook | Content |
|---|---|
| 01 | Initial simulation: feature-type asymmetry of Original DIFFI under a null setting |
| 02 | Initial simulation: binary signal versus binary noise |
| 03 | Main simulation: validation of Hybrid-standardized AD-DIFFI across nine scenarios (S1–S9), 100 replications each |
| 04 | Real-world analysis: full Thyroid0387 (UCI) |
| 05 | Real-world analysis: stratified 1,000-observation subset of Thyroid0387 (sample-size sensitivity) |
| 06 | Real-world analysis: Stroke Prediction (Kaggle) |
| 07 | Real-world analysis: Breast Cancer survival (Kaggle, SEER-derived) |
| 08 | Real-world analysis: Hepatitis (UCI) |

### Real-world protocol (notebooks 04–08)

- 20 stratified train/test splits with a 30% test partition; all methods share the same partitions.
- Imputation, attribution, and feature selection use the training partition only
  (median for continuous and most frequent value for binary predictors).
- One Isolation Forest per split: 100 trees, no bootstrap, `max_features = 1.0`,
  maximum subsample size 256 (64 for Hepatitis), contamination fixed at 0.05.
- Each method selects its six highest-scoring columns; ties are resolved by the original column order.
- Downstream evaluation: Isolation Forest and class-balanced logistic regression (ROC-AUC and average precision);
  Cox proportional hazards (C-index) for Breast Cancer survival.
- A full-feature baseline is reported; it is not size-matched to the six-column subsets.

### Datasets

| Dataset | Observations | Positives | Predictors (binary / continuous) |
|---|---|---|---|
| Thyroid0387 | 9,172 | 232 (2.53%) | 21 (15 / 6) |
| Thyroid-subset | 1,000 | 25 (2.50%) | 21 (15 / 6) |
| Stroke | 5,110 | 249 (4.87%) | 21 (18 / 3) |
| Breast Cancer survival | 4,024 | 616 deaths (15.31%) | 38 (34 / 4) |
| Hepatitis | 155 | 32 (20.65%) | 19 (13 / 6) |

The Thyroid-subset is derived from the full Thyroid0387 table and is not an independent dataset.
Raw data are downloaded from their original sources by the notebooks, or must be obtained from
the UCI Machine Learning Repository (Thyroid0387, Hepatitis) and Kaggle (Stroke, Breast Cancer).

### Output directories and resuming

Notebooks 04 and 05 write results to Google Drive under `AD-DIFFI/results/<RUN_ID>/`.
Each completed repeat is stored in its own folder with a completion marker, and the run configuration,
source hashes, and notebook function snapshots are saved with the results.

- `RUN_MODE = "test"` runs a single repeat; `"main"` runs the 20 repeats of the paper.
- `RESUME = True` reuses completed repeats of a run with an identical configuration.
  `RESUME = False` refuses to write into an existing output directory.
- Do not reuse outputs of an older analysis with a different configuration; choose a new `RUN_ID` instead.

## Scripts

| Script | Purpose |
|---|---|
| `scripts/depth_purity_s1.py` | Supplementary depth analysis of binary-feature attribution in the primary simulation scenario (S1) |
| `scripts/plot_fig_s2.py` | Supplementary Figure S2: sensitivity of the Hybrid score to the Monte Carlo permutation budget |
| `scripts/validate_permutation_budget.py` | Check of the permutation-reference budget |

## Tests

```bash
PYTHONPATH=src pytest tests/
```

## Citation

If you use this code, please cite:

> Hidaka, Y., Imai, T., Omae, K. Enrichment-Based Feature Importance for Isolation Forests with Mixed-Type Data. Preprint submitted to Elsevier.

## Contact

Yu Hidaka — see the GitHub profile for contact details.
