# GAIN Missing Data Imputation Project

This project uses GAIN (Generative Adversarial Imputation Nets) to fill in missing values in 26 tabular datasets. It compares GAIN with mean and median imputation, and tunes GAIN's hyperparameters separately for each dataset.

## Project Overview

The project:
- loads incomplete datasets and their complete originals from Excel files
- trains GAIN to impute the missing values
- tunes GAIN's hyperparameters per dataset, without using the original data
- evaluates imputations with NRMS (numeric attributes) and AE (categorical attributes)
- compares GAIN with mean and median imputation
- saves every imputed dataset and writes the scores to `Table-NRMS-AE.xlsx`

## Current Results (grid-search-tuned GAIN)

Averages over all 1,144 dataset variants:

| Metric | Untuned GAIN | Random-search GAIN | **Grid-search GAIN** | Mean | Median |
|---|---|---|---|---|---|
| NRMS (lower is better) | 0.226 | 0.153 | **0.174** | 0.149 | 0.152 |
| AE (higher is better) | 0.490 | 0.524 | **0.532** | 0.560 | 0.560 |
| Median NRMS over variants | 0.108 | 0.089 | **0.091** | 0.104 | 0.107 |

- Grid search lowered GAIN's mean NRMS by 23% and raised its AE by 4 points compared with untuned GAIN. It is better than untuned GAIN on 72% of numeric variants and 67% of categorical variants.
- GAIN has the lowest NRMS of the three methods (GAIN, Mean, Median) on 439 of 855 numeric variants (51%). Its median NRMS (0.091) is below Mean's (0.104).
- Grid search and random search finish about even: grid search is better on 44% of numeric and 47% of categorical variants. The mean NRMS gap comes almost entirely from Spam, where a few variants blow up (for example Spam_AE_10, NRMS 7.5). Excluding Spam, the means are 0.147 (grid) and 0.141 (random). GAN training is noisy, so the same configuration can score differently from one run to the next, which is enough to change which configuration wins.
- On categorical data, GAIN still trails the mode baseline. The likely cause is the encoding: categories are coded as integers, GAIN predicts a continuous value, and that value is rounded back to a category.
- KDD (494,020 rows) was evaluated on a fixed 5,000-row random sample. See [KDD](#kdd).

Results per dataset are in `tuning_results.xlsx` (sheet "Before vs After"), in `comparison_results.xlsx` (sheet "Per Dataset"), and in the summary block at the bottom of `Table-NRMS-AE.xlsx`.

## Folder Structure

```text
gain_project/
├── main.py
├── README.md
├── Instructions.pdf
├── Table-NRMS-AE.xlsx              # final scores (grid-search GAIN) and chosen parameters
├── tuning_results.xlsx             # grid search: before/after comparison and full tuning record
├── comparison_results.xlsx         # grid vs random-search vs untuned GAIN vs Mean vs Median, all variants
├── tuning_results_random_search.xlsx      # earlier random search (kept for comparison)
├── comparison_results_random_search.xlsx  # earlier random search comparison
├── data/
│   ├── incomplete_datasets/        # course input: incomplete datasets
│   ├── original_datasets/          # course input: complete datasets for NRMS/AE
│   ├── results_tuned/              # grid-search imputed datasets (submission)
│   │   └── KDD_sample5k/           # KDD imputed sample files, row indices and matching original rows
│   ├── results_random_search/      # imputed datasets from the earlier random search
│   ├── results/                    # older untuned imputed datasets and comparison outputs
│   ├── tuning_grid/                # grid-search records (JSON cache, Excel copies in excel/, logs)
│   ├── tuning/                     # random-search records
│   └── backups/                    # earlier copies of Table-NRMS-AE.xlsx
├── src/
│   ├── data_loader.py
│   ├── gain.py
│   ├── evaluation.py
│   ├── tuning.py
│   ├── batch_evaluation.py
│   ├── baseline_comparison.py
│   ├── result_store.py
│   ├── analysis.py
│   └── __init__.py
└── venv/
```

`data/` is listed in `.gitignore`, so the datasets and results are not tracked by git. Copy `data/results_tuned/` directly when submitting the imputed datasets.

## Setup

Python 3.10+.

```bash
cd gain_project
source venv/bin/activate
pip install numpy pandas scikit-learn torch openpyxl matplotlib
```

## Hyperparameter Tuning (main workflow)

```bash
python3 main.py --tune                    # grid search + final runs for all datasets (KDD on its 5,000-row sample)
python3 main.py --tune --dataset Iris     # one dataset
python -m src.tuning --kdd-sample         # KDD only, on the 5,000-row sample
python -m src.tuning --summary            # rebuild tuning_results.xlsx, comparison_results.xlsx and tuning_grid/excel/ from saved results
GAIN_SEARCH=random python -m src.tuning --summary   # rebuild the *_random_search.xlsx files
```

Use the dataset names from the table: `Iris`, `Wine`, `Glass`, `Sheart`, `BUPA`, `Ionosphere`, `Sonar`, `4-gauss`, `BCW`, `PID`, `DERM`, `Difdoug`, `CNP`, `Yeast`, `Spam`, `Letter`, `TTTEG`, `HOV`, `MUSH`, `Splice`, `C4`, `Aheart`, `Credit`, `Abalone`, `Adult`.

Results are cached in `data/tuning_grid/`, so finished work is skipped and an interrupted run resumes where it stopped. To retrain a dataset from scratch, delete its cache first:

```bash
rm data/tuning_grid/Iris_tuning.json data/tuning_grid/partial/Iris_*.json data/tuning_grid/variants/Iris_*.json
python3 main.py --tune --dataset Iris
```

For KDD, the cache files are `data/tuning_grid/KDD_tuning.json`, `data/tuning_grid/partial/KDD_*.json` and `data/tuning_grid/variants_kdd_sample/KDD_*.json`.

The search mode is set by the `GAIN_SEARCH` environment variable: `grid` (default, the final method) or `random` (the earlier search, whose cache is in `data/tuning/`).

Do not run two commands at the same time. They all write to `Table-NRMS-AE.xlsx`.

### Method

The original datasets are never used to choose parameters. They are only used for the final NRMS/AE scores.

1. **Tuning variants.** Each dataset uses three of its variants for tuning: `C_5`, `AL_10` and `NN_20`.
2. **Validation set.** In each tuning variant, 10% of the *observed* cells are hidden. Their true values are known from the incomplete file itself. Datasets with more than 5,000 rows are randomly subsampled to 5,000 rows for tuning.
3. **Grid search.** Every combination in the grid below (3 × 3 × 3 × 3 = 81 configurations) is trained on each tuning variant. The old untuned setting is also scored on the same cells, as a reference only.
4. **Scoring.** Each candidate imputes the hidden cells and is scored with NRMS for numeric columns, 1 − AE for categorical columns, or their sum for mixed data. Lower is better.
5. **Selection.** The candidate with the lowest mean score over the three variants is used for every variant of that dataset. Its final scores against the original data go into `Table-NRMS-AE.xlsx`, and its settings into the `Key Parameters` column.

| Parameter | Grid values |
|---|---|
| Training iterations | 2,000 / 5,000 / 10,000 |
| α (reconstruction weight) | 10 / 100 / 1,000 |
| Hint rate | 0.5 / 0.7 / 0.9 |
| Hidden layer width | 1× / 2× / 4× the number of features |
| Batch size | fixed at 256 |
| Learning rate | fixed at 0.002 |

- **Why batch size and learning rate are fixed:** a full grid over all six hyperparameters would be 729 configurations per dataset, about 17–20 hours of compute. In the earlier random search, batch 256 and learning rate 0.002 were the values chosen most often, so they are fixed and the remaining four are searched exhaustively.
- **Search cost:** 81 configurations × 3 variants × 26 datasets = 6,318 training runs, or about 35.8 million training iterations (27 × (2,000 + 5,000 + 10,000) per variant × 78 variants), plus one untuned reference run per variant.
- **Earlier random search (kept for comparison):** 12 candidates per dataset (the untuned setting, the GAIN paper's defaults, and 10 seeded random draws from a 729-point grid that also varied batch size {64, 128, 256} and learning rate {0.0005, 0.001, 0.002}). Its results are in `tuning_results_random_search.xlsx`, `comparison_results_random_search.xlsx` and `data/results_random_search/`.

### Computational complexity

- **Iteration-based training:** O(iterations · b · d · h), where b is the batch size, d the number of features and h the hidden width. This does **not** grow with the number of rows n.
- **Epoch-based training (old setting):** O(epochs · n · d · h), which grows linearly with n. For example, C4 took about 320 s per variant before tuning and about 5 s after.
- **Imputation pass:** O(n · d · h).
- **Memory:** O(n · d) for the data and O(d · h) for the network weights.
- **Tuning:** about 3 × Σ(candidate iterations) × O(b · d · h) per dataset, plus one imputation pass over at most 5,000 rows per candidate. This stays bounded for large datasets because tuning uses at most 5,000 rows.

### KDD

KDD has 494,020 rows. All 44 KDD variants are evaluated on the same 5,000 rows, drawn at random with seed 2026. Training would scale to the full data, but reading and writing the 494,020-row Excel files took about 2.5 minutes per variant.

These files in `data/results_tuned/KDD_sample5k/` let the scores be checked:
- `KDD_sample_row_indices.xlsx`: which original rows were used
- `KDD_original_sample.xlsx`: the matching rows of the complete dataset

`data/results_random_search/` also contains 12 full-size KDD imputed files from an earlier full-data run that was stopped. They are not used anywhere.

### Tuning outputs

| File | Contents |
|---|---|
| `Table-NRMS-AE.xlsx` | Grid-search NRMS/AE, chosen parameters (`Key Parameters`) and runtime for all 1,144 variants. The summary block at the bottom has per-dataset averages and dataset sizes. |
| `tuning_results.xlsx` | Four sheets: Before vs After (untuned, random-search and grid-search GAIN, Mean, Median), Chosen Parameters, Candidate Scores (all 81 × 3 per dataset), Per Variant |
| `comparison_results.xlsx` | Four sheets: Comparison (grid-search GAIN, random-search GAIN, untuned GAIN, Mean and Median for each of the 1,144 variants), Method Summary, Win Rates, Per Dataset |
| `data/results_tuned/<variant>_imputed.xlsx` | Grid-search imputed datasets (1,100 files) |
| `data/results_tuned/KDD_sample5k/` | KDD imputed sample files (44), plus the sample's row indices and original rows |
| `data/tuning_grid/excel/<dataset>_tuning.xlsx` | Per-dataset tuning record: chosen parameters, all candidate scores, variant results |
| `data/tuning_grid/*.json`, `partial/`, `variants*/` | Cache used to resume runs (same information as the Excel files) |
| `data/backups/Table-NRMS-AE.random-search.xlsx`, `comparison_results.random-search.xlsx` | The table and comparison file with random-search results, before grid search |
| `data/backups/Table-NRMS-AE.before-tuning.xlsx` | The table before tuning |
| `data/backups/Table-NRMS-AE.before-summary-rebuild.xlsx` | The table before its summary block was rebuilt |
| `data/backups/comparison_results.before-tuning.xlsx` | The comparison file before tuning |

## Older Untuned Workflow

These commands use the original fixed settings: 200 epochs, batch 32, α = 100, hint 0.9, lr 0.001, hidden width 2×.

> **Warning:** both commands write untuned GAIN scores back into `Table-NRMS-AE.xlsx`, overwriting the tuned scores for the datasets they run. They leave the `Key Parameters` column unchanged, so that column would then no longer match the scores. `--compare` also adds untuned rows to `comparison_results.xlsx` under the method name "GAIN", next to the tuned rows.
>
> To experiment without touching these files, work on a copy of the project. If you do run them here, restore the table afterwards with `git checkout Table-NRMS-AE.xlsx` (after committing the tuned version), and rebuild the comparison with `python -m src.tuning --summary`.

```bash
python3 main.py 4-gauss_NN_1                         # one variant
python3 main.py --datasets 4-gauss_NN_1,4-gauss_NN_10
python3 main.py --start 0 --end 50                    # rows of the results table
python3 main.py                                       # every row in the table

python3 main.py --compare --dataset 4-gauss_NN_1      # GAIN vs Mean vs Median
python3 main.py --compare --dataset 4-gauss_NN_1 --methods Mean,Median
```

Outputs go to `data/results/`:
- Batch runs write `<variant>_imputed.xlsx`.
- Comparison runs write:
  - `comparison_results.xlsx`, in the project root
  - `<variant>_<Method>_imputed.xlsx`
  - `gain_scores.xlsx`, `mean_scores.xlsx` and `median_scores.xlsx`
  - `method_summary.xlsx`
  - the charts `nrms_comparison.png` and `ae_comparison.png`

## Evaluation Metrics

The metrics follow `Instructions.pdf` and are computed only at the missing cells:

```text
NRMS = ||X_original - X_estimated||_F / ||X_original||_F
AE   = correctly imputed categorical values / missing categorical values
```

- Numeric attributes use NRMS, and categorical attributes use AE.
- Mixed datasets report both. A cell is left blank when its metric does not apply.
- Observed cells are copied unchanged, so they contribute zero to the NRMS numerator. Computing it over the missing cells therefore gives the same value as the whole-matrix formula.
- Mean and median baselines use the most frequent category (the mode) for categorical attributes.
- Runtime is recorded separately in `Runtime_s`.

Feature types are inferred automatically:
- **Categorical:** string-valued columns, and integer-valued columns with at most 20 distinct values.
- **Letter:** treated as numeric, because its integer features are pixel measurements.
- **Other exceptions:** add them to `FEATURE_TYPE_OVERRIDES` in `src/data_loader.py`.

## Main Components

| File | Purpose |
|---|---|
| `src/data_loader.py` | Pairs incomplete and original files, builds the missing-value mask, encodes categorical columns, and MinMax-scales using observed values only. |
| `src/gain.py` | The GAIN generator and discriminator and the training loop, in epoch-based or iteration-based mode. The random seed is fixed at 42. |
| `src/evaluation.py` | NRMS/AE computation and the imputation pass. |
| `src/tuning.py` | Hyperparameter search, final tuned runs, the KDD sample run and the summary files. |
| `src/batch_evaluation.py` | Older untuned batch run over the results table. |
| `src/baseline_comparison.py` | Mean and median imputation and the older GAIN vs baseline comparison. |
| `src/result_store.py` | Safe row-by-row updates to Excel tables. |

## Notes

- Datasets are headerless tables (read with `header=None`), so imputed values are written back to the exact original positions.
- All methods are evaluated on the same missing mask and original dataset, so the comparison is fair.
- With the same settings, repeated runs give the same scores and imputed values. Measured runtimes vary from run to run.

## License

This project is intended for academic and research use.
