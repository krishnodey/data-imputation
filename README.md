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

## Current Results (tuned GAIN)

Averages over all 1,144 dataset variants:

| Metric | Untuned GAIN | **Tuned GAIN** | Mean | Median |
|---|---|---|---|---|
| NRMS (lower is better) | 0.226 | **0.153** | 0.149 | 0.152 |
| AE (higher is better) | 0.490 | **0.524** | 0.560 | 0.560 |

- Tuning lowered GAIN's NRMS by 32%. On numeric data, tuned GAIN is now on par with Mean and Median, and beats both on 54% of numeric variants.
- On categorical data, GAIN still trails the mode baseline. The likely cause is the encoding: categories are coded as integers, GAIN predicts a continuous value, and that value is rounded back to a category.
- KDD (494,020 rows) was evaluated on a fixed 5,000-row random sample. See [KDD](#kdd).

Results per dataset are in `tuning_results.xlsx` (sheet "Before vs After") and in the summary block at the bottom of `Table-NRMS-AE.xlsx`.

## Folder Structure

```text
gain_project/
├── main.py
├── README.md
├── Instructions.pdf
├── Table-NRMS-AE.xlsx              # final scores (tuned GAIN) and chosen parameters
├── tuning_results.xlsx             # before/after comparison and full tuning record
├── comparison_results.xlsx         # tuned GAIN vs untuned GAIN vs Mean vs Median, all variants
├── data/
│   ├── incomplete_datasets/        # course input: incomplete datasets
│   ├── original_datasets/          # course input: complete datasets for NRMS/AE
│   ├── results_tuned/              # tuned imputed datasets (submission)
│   │   └── KDD_sample5k/           # KDD imputed sample files, row indices and matching original rows
│   ├── results/                    # older untuned imputed datasets and comparison outputs
│   ├── tuning/                     # tuning records (JSON cache, Excel copies in tuning/excel/, logs)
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
python3 main.py --tune                    # all datasets except full KDD (see below)
python3 main.py --tune --dataset Iris     # one dataset
python -m src.tuning --kdd-sample         # KDD on the 5,000-row sample
python -m src.tuning --summary            # rebuild tuning_results.xlsx, comparison_results.xlsx and tuning/excel/ from saved results
```

Use the dataset names from the table: `Iris`, `Wine`, `Glass`, `Sheart`, `BUPA`, `Ionosphere`, `Sonar`, `4-gauss`, `BCW`, `PID`, `DERM`, `Difdoug`, `CNP`, `Yeast`, `Spam`, `Letter`, `TTTEG`, `HOV`, `MUSH`, `Splice`, `C4`, `Aheart`, `Credit`, `Abalone`, `Adult`.

Results are cached in `data/tuning/`, so a finished dataset is skipped and an interrupted run resumes where it stopped. To retrain a dataset from scratch, delete its cache first:

```bash
rm data/tuning/Iris_tuning.json data/tuning/variants/Iris_*.json
python3 main.py --tune --dataset Iris
```

For KDD, the cache files are `data/tuning/KDD_tuning.json` and `data/tuning/variants_kdd_sample/KDD_*.json`.

Do not run two commands at the same time. They all write to `Table-NRMS-AE.xlsx`.

### Method

The original datasets are never used to choose parameters. They are only used for the final NRMS/AE scores.

1. **Tuning variants.** Each dataset uses three of its variants for tuning: `C_5`, `AL_10` and `NN_20`.
2. **Validation set.** In each tuning variant, 10% of the *observed* cells are hidden. Their true values are known from the incomplete file itself. Datasets with more than 5,000 rows are randomly subsampled to 5,000 rows for tuning.
3. **Candidates.** Twelve configurations are trained on each tuning variant:
   - the previous untuned setting
   - the defaults from the GAIN paper
   - 10 seeded random draws from the grid below
4. **Scoring.** Each candidate imputes the hidden cells and is scored with NRMS for numeric columns, 1 − AE for categorical columns, or their sum for mixed data. Lower is better.
5. **Selection.** The candidate with the lowest mean score over the three variants is used for every variant of that dataset. Its final scores against the original data go into `Table-NRMS-AE.xlsx`, and its settings into the `Key Parameters` column.

| Parameter | Values searched |
|---|---|
| Training iterations | 2,000 / 5,000 / 10,000 (or the old 200 epochs) |
| Batch size | 64 / 128 / 256 (or the old 32) |
| α (reconstruction weight) | 10 / 100 / 1,000 |
| Hint rate | 0.5 / 0.7 / 0.9 |
| Learning rate | 0.0005 / 0.001 / 0.002 |
| Hidden layer width | 1× / 2× / 4× the number of features |

- **Fixed candidates:**
  - Untuned setting: 200 epochs, batch 32, α = 100, hint 0.9, lr 0.001, hidden width 2×.
  - GAIN paper defaults: 10,000 iterations, batch 128, α = 100, hint 0.9, lr 0.001, hidden width 1×.
- **Search cost:** 12 candidates × 3 variants × 26 datasets = 936 training runs, or 4.76 million training iterations. That took about 25 minutes with 6 parallel processes on an Apple M3.

### Computational complexity

- **Iteration-based training:** O(iterations · b · d · h), where b is the batch size, d the number of features and h the hidden width. This does **not** grow with the number of rows n.
- **Epoch-based training (old setting):** O(epochs · n · d · h), which grows linearly with n. For example, C4 took about 320 s per variant before tuning and about 5 s after.
- **Imputation pass:** O(n · d · h).
- **Memory:** O(n · d) for the data and O(d · h) for the network weights.
- **Tuning:** about 3 × Σ(candidate iterations) × O(b · d · h) per dataset. This stays bounded for large datasets because tuning uses at most 5,000 rows.

### KDD

KDD has 494,020 rows. All 44 KDD variants are evaluated on the same 5,000 rows, drawn at random with seed 2026. Training would scale to the full data, but reading and writing the 494,020-row Excel files took about 2.5 minutes per variant.

These files in `data/results_tuned/KDD_sample5k/` let the scores be checked:
- `KDD_sample_row_indices.xlsx`: which original rows were used
- `KDD_original_sample.xlsx`: the matching rows of the complete dataset

`data/results_tuned/` also contains 12 full-size KDD imputed files from an earlier full-data run that was stopped. They are not used in the table.

### Tuning outputs

| File | Contents |
|---|---|
| `Table-NRMS-AE.xlsx` | Tuned NRMS/AE, chosen parameters (`Key Parameters`) and runtime for all 1,144 variants. The summary block at the bottom has per-dataset averages and dataset sizes. |
| `tuning_results.xlsx` | Four sheets: Before vs After, Chosen Parameters, Candidate Scores, Per Variant |
| `comparison_results.xlsx` | Four sheets: Comparison (tuned GAIN, untuned GAIN, Mean and Median for each of the 1,144 variants), Method Summary, Win Rates, Per Dataset |
| `data/results_tuned/<variant>_imputed.xlsx` | Tuned imputed datasets (1,100 files) |
| `data/results_tuned/KDD_sample5k/` | KDD imputed sample files (44), plus the sample's row indices and original rows |
| `data/tuning/excel/<dataset>_tuning.xlsx` | Per-dataset tuning record: chosen parameters, all candidate scores, variant results |
| `data/tuning/*.json`, `data/tuning/variants*/` | Cache used to resume runs (same information as the Excel files) |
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
