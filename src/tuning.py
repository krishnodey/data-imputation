
import itertools
import json
import os
import random
import re
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache

import numpy as np
import pandas as pd
import torch

from src.baseline_comparison import mean_imputation, median_imputation
from src.data_loader import _read_dataframe, prepare_dataset_pair, resolve_dataset_paths, restore_imputed_data
from src.evaluation import calculate_imputation_metrics, run_imputation_pipeline
from src.gain import train_gain
from src.result_store import upsert_rows

RESULTS_TABLE = "Table-NRMS-AE.xlsx"
INCOMPLETE_DIR = "data/incomplete_datasets"
ORIGINAL_DIR = "data/original_datasets"
BACKUP_PATH = "data/backups/Table-NRMS-AE.before-tuning.xlsx"

# Search strategy: "grid" or "random".
# Read from the environment so worker processes use the same mode as the parent.
SEARCH = os.environ.get("GAIN_SEARCH", "grid")
if SEARCH == "grid":
    TUNED_RESULT_DIR = "data/results_tuned"
    TUNING_DIR = "data/tuning_grid"
    SUMMARY_PATH = "tuning_results.xlsx"
else:
    TUNED_RESULT_DIR = "data/results_random_search"
    TUNING_DIR = "data/tuning"
    SUMMARY_PATH = "tuning_results_random_search.xlsx"
RANDOM_TUNING_DIR = "data/tuning"

VALIDATION_FRACTION = 0.10
TUNE_MAX_ROWS = 5000
TUNING_SEED = 2026
PREFERRED_TUNING_VARIANTS = ["C_5", "AL_10", "NN_20"]
VARIANT_PATTERN = re.compile(r"^.+_[A-Z]+_\d+$")

# The configuration used before tuning (epoch-based training).
UNTUNED_CONFIG = {"iterations": None, "epochs": 200, "batch_size": 32, "alpha": 100,
                  "p_hint": 0.9, "lr": 1e-3, "hidden_mult": 2}
# The defaults recommended in the original GAIN paper (Yoon et al., 2018).
PAPER_CONFIG = {"iterations": 10000, "epochs": None, "batch_size": 128, "alpha": 100,
                "p_hint": 0.9, "lr": 1e-3, "hidden_mult": 1}
SEARCH_SPACE = {
    "iterations": [2000, 5000, 10000],
    "batch_size": [64, 128, 256],
    "alpha": [10, 100, 1000],
    "p_hint": [0.5, 0.7, 0.9],
    "lr": [5e-4, 1e-3, 2e-3],
    "hidden_mult": [1, 2, 4],
}
N_RANDOM_CANDIDATES = 10

# Grid search: every combination of these values (3^4 = 81 configurations).
# Batch size and learning rate are fixed at the values most often selected by the random search.
GRID_SPACE = {
    "iterations": [2000, 5000, 10000],
    "alpha": [10, 100, 1000],
    "p_hint": [0.5, 0.7, 0.9],
    "hidden_mult": [1, 2, 4],
}
GRID_FIXED = {"batch_size": 256, "lr": 2e-3, "epochs": None}


def candidate_configs():
    #Grid mode: the full grid. Random mode: two anchors plus a seeded random sample.
    if SEARCH == "grid":
        keys = list(GRID_SPACE)
        return [{**GRID_FIXED, **dict(zip(keys, values))} for values in itertools.product(*GRID_SPACE.values())]
    rng = random.Random(TUNING_SEED)
    candidates = [dict(UNTUNED_CONFIG), dict(PAPER_CONFIG)]
    seen = {json.dumps(c, sort_keys=True) for c in candidates}
    while len(candidates) < 2 + N_RANDOM_CANDIDATES:
        config = {key: rng.choice(values) for key, values in SEARCH_SPACE.items()}
        config["epochs"] = None
        key = json.dumps(config, sort_keys=True)
        if key not in seen:
            seen.add(key)
            candidates.append(config)
    return candidates


def describe_config(config):
    #Readable parameter string for the Key Parameters column.
    if config.get("iterations"):
        budget = f"iterations={config['iterations']}"
    else:
        budget = f"epochs={config['epochs']}"
    return (f"{budget}, batch={config['batch_size']}, alpha={config['alpha']}, "
            f"hint={config['p_hint']}, lr={config['lr']}, hidden={config['hidden_mult']}d")


def _train_kwargs(config):
    return {
        "epochs": config.get("epochs") or 1,
        "iterations": config.get("iterations"),
        "batch_size": config["batch_size"],
        "alpha": config["alpha"],
        "p_hint": config["p_hint"],
        "lr": config["lr"],
        "hidden_mult": config["hidden_mult"],
        "verbose": False,
    }


@lru_cache(maxsize=1)
def _load_original(original_path):
    #Each worker keeps the last original dataset in memory to avoid re-reading it.
    return _read_dataframe(original_path)


def _prepare(dataset_name):
    incomplete_path, original_path = resolve_dataset_paths(dataset_name, INCOMPLETE_DIR, ORIGINAL_DIR)
    original_df = _load_original(original_path)
    return prepare_dataset_pair(incomplete_path, original_path, original_df=original_df.copy())


def _worker_init():
    #Small networks train faster single-threaded
    torch.set_num_threads(1)


def validation_score(prepared, data, mask, holdout, imputed_scaled):
    #Score imputations of hidden observed cells. Uses only the incomplete data.
    reference = restore_imputed_data(data, prepared.scaler, prepared.category_values)
    estimate = restore_imputed_data(imputed_scaled, prepared.scaler, prepared.category_values)
    n_cols = data.shape[1]
    categorical = np.zeros(n_cols, dtype=bool)
    categorical[list(prepared.categorical_columns)] = True
    observed = mask == 1

    nrms = None
    numeric_hold = holdout & ~categorical[None, :]
    if numeric_hold.any():
        ref_num = np.asarray(reference[:, ~categorical], dtype=float)
        est_num = np.asarray(estimate[:, ~categorical], dtype=float)
        hold_num = holdout[:, ~categorical]
        denominator = np.linalg.norm(ref_num[observed[:, ~categorical]])
        numerator = np.linalg.norm((ref_num - est_num)[hold_num])
        nrms = float(numerator / denominator) if denominator > 0 else 0.0

    ae = None
    categorical_hold = holdout & categorical[None, :]
    if categorical_hold.any():
        ae = float(np.mean(reference[categorical_hold] == estimate[categorical_hold]))

    score = (nrms or 0.0) + ((1.0 - ae) if ae is not None else 0.0)
    return score, nrms, ae


def tune_variant(base, variant, v_idx):
    #Score every candidate (and, in grid mode, the untuned reference) on one tuning variant.
    cache_path = os.path.join(TUNING_DIR, "partial", f"{variant}.json")
    if os.path.exists(cache_path):
        with open(cache_path) as handle:
            return json.load(handle)

    start = time.perf_counter()
    candidates = candidate_configs()
    rng = np.random.default_rng([TUNING_SEED, v_idx])
    prepared = _prepare(variant)
    data, mask = prepared.incomplete_data, prepared.mask
    if data.shape[0] > TUNE_MAX_ROWS:
        rows = np.sort(rng.choice(data.shape[0], TUNE_MAX_ROWS, replace=False))
        data, mask = data[rows], mask[rows]
    holdout = (mask == 1) & (rng.random(mask.shape) < VALIDATION_FRACTION)
    train_mask = mask.copy()
    train_mask[holdout] = 0.0
    train_data = data.copy()
    train_data[holdout] = 0.0

    def evaluate(config):
        t0 = time.perf_counter()
        generator = train_gain(train_data, train_mask, **_train_kwargs(config))
        imputed = run_imputation_pipeline(generator, train_data, train_mask)
        score, nrms, ae = validation_score(prepared, data, mask, holdout, imputed)
        return score, nrms, ae, time.perf_counter() - t0

    rows_out, scores = [], []
    for c_idx, config in enumerate(candidates):
        score, nrms, ae, seconds = evaluate(config)
        scores.append(score)
        rows_out.append({
            "Dataset": base, "Candidate": c_idx, "Tuning_Variant": variant,
            "Key Parameters": describe_config(config), "Val_NRMS": nrms, "Val_AE": ae,
            "Val_Score": score, "Train_s": seconds,
        })
    # The untuned setting is scored for reference only; it is not a grid candidate.
    untuned_score = evaluate(UNTUNED_CONFIG)[0] if SEARCH == "grid" else scores[0]

    result = {"Dataset": base, "Tuning_Variant": variant, "scores": scores, "untuned_score": untuned_score,
              "rows_used": int(data.shape[0]), "time_s": time.perf_counter() - start, "candidate_rows": rows_out}
    with open(cache_path, "w") as handle:
        json.dump(result, handle)
    print(f"[tune] {variant}: scored {len(candidates)} candidates in {result['time_s']:.0f}s", flush=True)
    return result


def tune_base(base, tuning_variants, partials=None):
    #Combine the per-variant scores of one dataset and pick the configuration with the lowest mean score.
    cache_path = os.path.join(TUNING_DIR, f"{base}_tuning.json")
    if os.path.exists(cache_path):
        with open(cache_path) as handle:
            return json.load(handle)
    if partials is None:
        partials = [tune_variant(base, variant, v_idx) for v_idx, variant in enumerate(tuning_variants)]

    candidates = candidate_configs()
    scores = np.array([p["scores"] for p in partials]).T  # candidates x variants
    mean_scores = scores.mean(axis=1)
    best = int(np.argmin(mean_scores))
    result = {
        "Dataset": base,
        "search": SEARCH,
        "n_candidates": len(candidates),
        "best_index": best,
        "best_config": candidates[best],
        "best_val_score": float(mean_scores[best]),
        "untuned_val_score": float(np.mean([p["untuned_score"] for p in partials])),
        "tuning_variants": list(tuning_variants),
        "tuning_rows": int(partials[-1]["rows_used"]),
        "tuning_time_s": float(sum(p["time_s"] for p in partials)),
        "candidate_rows": [row for p in partials for row in p["candidate_rows"]],
    }
    with open(cache_path, "w") as handle:
        json.dump(result, handle)
    print(f"[tune] {base}: chose candidate {best} ({describe_config(candidates[best])}) "
          f"val score {mean_scores[best]:.4f} vs untuned {result['untuned_val_score']:.4f}", flush=True)
    return result


def run_variant(dataset_name, config):
    #Final run: train with the chosen configuration on the full variant and evaluate on the original.
    cache_path = os.path.join(TUNING_DIR, "variants", f"{dataset_name}.json")
    if os.path.exists(cache_path):
        with open(cache_path) as handle:
            return json.load(handle)

    prepared = _prepare(dataset_name)
    output_path = os.path.join(TUNED_RESULT_DIR, f"{dataset_name}_imputed.xlsx")
    result = _evaluate_prepared(prepared, dataset_name, config, output_path)
    with open(cache_path, "w") as handle:
        json.dump(result, handle)
    return result


def _evaluate_prepared(prepared, dataset_name, config, output_path, note=None):
    #Train, impute, score against the original, score baselines and save the imputed file.
    data, mask = prepared.incomplete_data, prepared.mask
    original = prepared.original_df.to_numpy(dtype=object)

    start = time.perf_counter()
    generator = train_gain(data, mask, **_train_kwargs(config))
    imputed_scaled = run_imputation_pipeline(generator, data, mask)
    runtime = time.perf_counter() - start

    imputed = restore_imputed_data(imputed_scaled, prepared.scaler, prepared.category_values)
    metrics = calculate_imputation_metrics(original, imputed, mask, prepared.categorical_columns)

    # Baselines on the same mask, for the before/after comparison.
    baselines = {}
    for label, method in (("Mean", mean_imputation), ("Median", median_imputation)):
        filled = method(data, mask, prepared.categorical_columns)
        restored = restore_imputed_data(filled, prepared.scaler, prepared.category_values)
        baselines[label] = calculate_imputation_metrics(original, restored, mask, prepared.categorical_columns)

    df_imputed = prepared.incomplete_df.copy()
    rows_idx, cols_idx = np.nonzero(mask == 0)
    for row_idx, col_idx in zip(rows_idx, cols_idx):
        df_imputed.iat[row_idx, col_idx] = imputed[row_idx, col_idx]
    df_imputed.to_excel(output_path, index=False, header=False)

    key_parameters = describe_config(config)
    if note:
        key_parameters = f"{key_parameters}; {note}"
    return {
        "Datasets": dataset_name,
        "NRMS": metrics["NRMS"],
        "AE": metrics["AE"],
        "Key Parameters": key_parameters,
        "Runtime_s": runtime,
        "Mean_NRMS": baselines["Mean"]["NRMS"],
        "Mean_AE": baselines["Mean"]["AE"],
        "Median_NRMS": baselines["Median"]["NRMS"],
        "Median_AE": baselines["Median"]["AE"],
        "Rows": int(data.shape[0]),
        "Missing_Rate": float((mask == 0).mean()),
    }


KDD_SAMPLE_ROWS = 5000
KDD_SAMPLE_DIR = os.path.join(TUNED_RESULT_DIR, "KDD_sample5k")
KDD_SAMPLE_CACHE = os.path.join(TUNING_DIR, "variants_kdd_sample")
KDD_SAMPLE_NOTE = f"{KDD_SAMPLE_ROWS:,}-row random sample (seed {TUNING_SEED}, same rows for all variants)"


def kdd_sample_rows(n_rows):
    #The same seeded row sample is used for every KDD variant.
    rng = np.random.default_rng(TUNING_SEED)
    return np.sort(rng.choice(n_rows, KDD_SAMPLE_ROWS, replace=False))


def run_sample_variant(dataset_name, config):
    #Final run of one KDD variant on the fixed row sample.
    cache_path = os.path.join(KDD_SAMPLE_CACHE, f"{dataset_name}.json")
    if os.path.exists(cache_path):
        with open(cache_path) as handle:
            return json.load(handle)
    incomplete_path, original_path = resolve_dataset_paths(dataset_name, INCOMPLETE_DIR, ORIGINAL_DIR)
    original_full = _load_original(original_path)
    rows = kdd_sample_rows(len(original_full))
    original_df = original_full.iloc[rows].reset_index(drop=True)
    incomplete_df = _read_dataframe(incomplete_path).iloc[rows].reset_index(drop=True)
    prepared = prepare_dataset_pair(incomplete_path, original_path, original_df=original_df, incomplete_df=incomplete_df)
    output_path = os.path.join(KDD_SAMPLE_DIR, f"{dataset_name}_imputed.xlsx")
    result = _evaluate_prepared(prepared, dataset_name, config, output_path, note=KDD_SAMPLE_NOTE)
    with open(cache_path, "w") as handle:
        json.dump(result, handle)
    return result


def run_kdd_sample(workers=4):
    #Run every KDD variant on a 5,000-row random sample with the tuned KDD configuration.
    os.makedirs(KDD_SAMPLE_DIR, exist_ok=True)
    os.makedirs(KDD_SAMPLE_CACHE, exist_ok=True)
    with open(os.path.join(TUNING_DIR, "KDD_tuning.json")) as handle:
        config = json.load(handle)["best_config"]
    names = _variant_names()["KDD"]

    # Save the sampled rows and the matching original data so the evaluation can be checked.
    original_full = _read_dataframe(resolve_dataset_paths("KDD_C_1", INCOMPLETE_DIR, ORIGINAL_DIR)[1])
    rows = kdd_sample_rows(len(original_full))
    pd.DataFrame({"Original_Row_Index": rows}).to_excel(os.path.join(KDD_SAMPLE_DIR, "KDD_sample_row_indices.xlsx"), index=False)
    original_full.iloc[rows].to_excel(os.path.join(KDD_SAMPLE_DIR, "KDD_original_sample.xlsx"), index=False, header=False)
    del original_full

    print(f"Running {len(names)} KDD variants on a {KDD_SAMPLE_ROWS}-row sample with {describe_config(config)}", flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as pool:
        futures = {pool.submit(run_sample_variant, name, config): name for name in names}
        for future in as_completed(futures):
            name = futures[future]
            try:
                row = future.result()
            except Exception as exc:
                print(f"[kdd-sample] {name} FAILED: {exc}", flush=True)
                continue
            done += 1
            upsert_rows(RESULTS_TABLE, [{k: row[k] for k in ("Datasets", "NRMS", "AE", "Key Parameters", "Runtime_s")}], ["Datasets"])
            print(f"[kdd-sample] {done}/{len(names)} {name} | NRMS {row['NRMS']} | AE {row['AE']} | {row['Runtime_s']:.1f}s", flush=True)
    rebuild_summary()


def rebuild_summary():
    #Rebuild tuning_results.xlsx from all cached results (KDD from the sample run when present).
    tuning = {}
    for path in sorted(os.listdir(TUNING_DIR)):
        if path.endswith("_tuning.json"):
            with open(os.path.join(TUNING_DIR, path)) as handle:
                info = json.load(handle)
            tuning[info["Dataset"]] = info
    results = {}
    for folder in (os.path.join(TUNING_DIR, "variants"), KDD_SAMPLE_CACHE):
        if not os.path.isdir(folder):
            continue
        for path in sorted(os.listdir(folder)):
            if path.endswith(".json"):
                with open(os.path.join(folder, path)) as handle:
                    row = json.load(handle)
                results[row["Datasets"]] = row  # the sample run overrides full-KDD rows
    if os.path.isdir(KDD_SAMPLE_CACHE) and os.listdir(KDD_SAMPLE_CACHE):
        results = {k: v for k, v in results.items() if not k.startswith("KDD_") or KDD_SAMPLE_NOTE in v["Key Parameters"]}
    write_summary(tuning, list(results.values()))
    export_tuning_excel(tuning, list(results.values()))
    write_comparison(list(results.values()))


COMPARISON_PATH = "comparison_results.xlsx" if SEARCH == "grid" else "comparison_results_random_search.xlsx"
RANDOM_RESULT_DIR = "data/results_random_search"
COMPARISON_BACKUP_PATH = "data/backups/comparison_results.before-tuning.xlsx"
UNTUNED_RESULT_DIR = "data/results"


def _existing(path):
    return path if os.path.exists(path) else None


def _random_search_results():
    #Final per-variant results of the earlier random search (KDD from its sample run), keyed by variant.
    if SEARCH != "grid":
        return {}
    results = {}
    for folder in (os.path.join(RANDOM_TUNING_DIR, "variants"), os.path.join(RANDOM_TUNING_DIR, "variants_kdd_sample")):
        if not os.path.isdir(folder):
            continue
        for path in sorted(os.listdir(folder)):
            if path.endswith(".json"):
                with open(os.path.join(folder, path)) as handle:
                    row = json.load(handle)
                if row["Datasets"].startswith("KDD_") and KDD_SAMPLE_NOTE not in row["Key Parameters"]:
                    continue  # full-KDD rows from the stopped run are not used
                results[row["Datasets"]] = row
    return results


def write_comparison(results):
    #Rebuild comparison_results.xlsx with tuned GAIN, untuned GAIN, Mean and Median for every variant.
    if not os.path.exists(COMPARISON_BACKUP_PATH) and os.path.exists(COMPARISON_PATH):
        shutil.copy2(COMPARISON_PATH, COMPARISON_BACKUP_PATH)
    old = pd.read_excel(COMPARISON_BACKUP_PATH) if os.path.exists(COMPARISON_BACKUP_PATH) else pd.DataFrame(
        columns=["Dataset", "Method", "Runtime_s"])
    old_runtime = old.set_index(["Dataset", "Method"])["Runtime_s"].to_dict()
    untuned = pd.read_excel(BACKUP_PATH).set_index("Datasets")
    random_results = _random_search_results()

    rows = []
    for row in sorted(results, key=lambda r: r["Datasets"]):
        name = row["Datasets"]
        is_kdd = name.startswith("KDD_")
        tuned_dir = KDD_SAMPLE_DIR if is_kdd else TUNED_RESULT_DIR
        common = {"Dataset": name, "Missing_Rate": row["Missing_Rate"], "Rows_Evaluated": row["Rows"]}
        rows.append({**common, "Method": "GAIN", "NRMS": row["NRMS"], "AE": row["AE"],
                     "Runtime_s": row["Runtime_s"], "Key Parameters": row["Key Parameters"],
                     "Imputed_File": _existing(os.path.join(tuned_dir, f"{name}_imputed.xlsx"))})
        if name in random_results:
            r = random_results[name]
            random_dir = os.path.join(RANDOM_RESULT_DIR, "KDD_sample5k") if is_kdd else RANDOM_RESULT_DIR
            rows.append({**common, "Method": "GAIN (random search)", "NRMS": r["NRMS"], "AE": r["AE"],
                         "Runtime_s": r["Runtime_s"], "Key Parameters": r["Key Parameters"],
                         "Imputed_File": _existing(os.path.join(random_dir, f"{name}_imputed.xlsx"))})
        if name in untuned.index:
            # Untuned KDD scores came from a different, earlier 5,000-row sample.
            rows.append({**common, "Method": "GAIN (untuned)",
                         "NRMS": untuned.at[name, "NRMS"], "AE": untuned.at[name, "AE"],
                         "Runtime_s": untuned.at[name, "Runtime_s"],
                         "Key Parameters": describe_config(UNTUNED_CONFIG) + ("; earlier 5,000-row sample" if is_kdd else ""),
                         "Imputed_File": None if is_kdd else _existing(os.path.join(UNTUNED_RESULT_DIR, f"{name}_GAIN_imputed.xlsx"))})
        for method in ("Mean", "Median"):
            rows.append({**common, "Method": method, "NRMS": row[f"{method}_NRMS"], "AE": row[f"{method}_AE"],
                         "Runtime_s": old_runtime.get((name, method)),
                         "Key Parameters": "column mean (numeric), mode (categorical)" if method == "Mean"
                         else "column median (numeric), mode (categorical)",
                         "Imputed_File": None if is_kdd else _existing(os.path.join(UNTUNED_RESULT_DIR, f"{name}_{method}_imputed.xlsx"))})
    comparison = pd.DataFrame(rows, columns=["Dataset", "Method", "NRMS", "AE", "Runtime_s", "Missing_Rate",
                                             "Rows_Evaluated", "Key Parameters", "Imputed_File"])

    # Method averages and how often tuned GAIN beats both baselines.
    summary = comparison.groupby("Method", sort=False)[["NRMS", "AE", "Runtime_s"]].mean().reset_index()
    summary.columns = ["Method", "Mean_NRMS", "Mean_AE", "Mean_Runtime_s"]
    wide = comparison.pivot(index="Dataset", columns="Method", values=["NRMS", "AE"])
    nrms, ae = wide["NRMS"].dropna(subset=["GAIN"]), wide["AE"].dropna(subset=["GAIN"])
    wins = pd.DataFrame([
        ("Variants with numeric attributes", len(nrms)),
        ("Tuned GAIN better than untuned GAIN (NRMS)", (nrms["GAIN"] < nrms["GAIN (untuned)"]).mean()),
        ("Tuned GAIN better than both Mean and Median (NRMS)", (nrms["GAIN"] < nrms[["Mean", "Median"]].min(axis=1)).mean()),
        ("Variants with categorical attributes", len(ae)),
        ("Tuned GAIN better than untuned GAIN (AE)", (ae["GAIN"] > ae["GAIN (untuned)"]).mean()),
        ("Tuned GAIN better than both Mean and Median (AE)", (ae["GAIN"] > ae[["Mean", "Median"]].max(axis=1)).mean()),
    ], columns=["Measure", "Value"])
    if "GAIN (random search)" in wide["NRMS"].columns:
        wins = pd.concat([wins, pd.DataFrame([
            ("Grid-search GAIN better than random-search GAIN (NRMS)", (nrms["GAIN"] < nrms["GAIN (random search)"]).mean()),
            ("Grid-search GAIN better than random-search GAIN (AE)", (ae["GAIN"] > ae["GAIN (random search)"]).mean()),
        ], columns=["Measure", "Value"])], ignore_index=True)
    per_dataset = comparison.assign(Base=comparison["Dataset"].str.split("_").str[0]).pivot_table(
        index="Base", columns="Method", values=["NRMS", "AE"], aggfunc="mean")
    per_dataset.columns = [f"{method}_{metric}" for metric, method in per_dataset.columns]

    temp_path = f".tmp_{COMPARISON_PATH}"
    with pd.ExcelWriter(temp_path) as writer:
        comparison.to_excel(writer, sheet_name="Comparison", index=False)
        summary.to_excel(writer, sheet_name="Method Summary", index=False)
        wins.to_excel(writer, sheet_name="Win Rates", index=False)
        per_dataset.reset_index().to_excel(writer, sheet_name="Per Dataset", index=False)
    os.replace(temp_path, COMPARISON_PATH)
    print(f"Saved comparison to {COMPARISON_PATH}", flush=True)


def export_tuning_excel(tuning, results, output_dir=os.path.join(TUNING_DIR, "excel")):
    #Write one readable Excel file per dataset with its tuning record and final variant results.
    os.makedirs(output_dir, exist_ok=True)
    results_df = pd.DataFrame(results)
    for base, info in sorted(tuning.items()):
        chosen = pd.DataFrame([
            ("Dataset", base),
            ("Chosen parameters", describe_config(info["best_config"])),
            ("Chosen candidate", info["best_index"]),
            ("Validation score (tuned)", info["best_val_score"]),
            ("Validation score (untuned)", info["untuned_val_score"]),
            ("Tuning variants", ", ".join(info["tuning_variants"])),
            ("Rows used for tuning", info["tuning_rows"]),
            ("Tuning time (s)", info["tuning_time_s"]),
        ], columns=["Item", "Value"])
        candidates = pd.DataFrame(info["candidate_rows"])
        variants = results_df[results_df["Datasets"].str.split("_").str[0] == base].sort_values("Datasets")
        with pd.ExcelWriter(os.path.join(output_dir, f"{base}_tuning.xlsx")) as writer:
            chosen.to_excel(writer, sheet_name="Chosen Parameters", index=False)
            candidates.to_excel(writer, sheet_name="Candidate Scores", index=False)
            variants.to_excel(writer, sheet_name="Variant Results", index=False)
    print(f"Saved per-dataset tuning records to {output_dir}/", flush=True)


def _variant_names():
    table = pd.read_excel(RESULTS_TABLE)
    names = [str(n).strip() for n in table["Datasets"].dropna()]
    variants = [n for n in names if VARIANT_PATTERN.match(n)]
    by_base = {}
    for name in variants:
        by_base.setdefault(name.split("_")[0], []).append(name)
    return by_base


def _pick_tuning_variants(base, names):
    chosen = [f"{base}_{suffix}" for suffix in PREFERRED_TUNING_VARIANTS if f"{base}_{suffix}" in names]
    for name in names:
        if len(chosen) >= len(PREFERRED_TUNING_VARIANTS):
            break
        if name not in chosen:
            chosen.append(name)
    return chosen


def _base_size(base):
    _, original_path = resolve_dataset_paths(f"{base}_C_1", INCOMPLETE_DIR, ORIGINAL_DIR)
    return os.path.getsize(original_path) if os.path.exists(original_path) else 0


def run_tuning(datasets=None, workers=6):
    os.makedirs(TUNED_RESULT_DIR, exist_ok=True)
    os.makedirs(os.path.join(TUNING_DIR, "variants"), exist_ok=True)
    os.makedirs(os.path.join(TUNING_DIR, "partial"), exist_ok=True)
    if not os.path.exists(BACKUP_PATH):
        shutil.copy2(RESULTS_TABLE, BACKUP_PATH)
        print(f"Backed up {RESULTS_TABLE} to {BACKUP_PATH}")

    by_base = _variant_names()
    if datasets:
        wanted = {d.lower() for d in datasets}
        by_base = {b: v for b, v in by_base.items() if b.lower() in wanted}
    bases = sorted(by_base, key=_base_size, reverse=True)
    print(f"{SEARCH} search: {len(candidate_configs())} candidates, {len(bases)} dataset(s): {', '.join(bases)}", flush=True)

    # Phase 1: score every candidate on every tuning variant (one job per variant for load balance).
    tuning_variants = {b: _pick_tuning_variants(b, by_base[b]) for b in bases}
    partials = {b: [None] * len(v) for b, v in tuning_variants.items()}
    tuning = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as pool:
        futures = {
            pool.submit(tune_variant, b, variant, v_idx): (b, v_idx)
            for b in bases for v_idx, variant in enumerate(tuning_variants[b])
        }
        for future in as_completed(futures):
            base, v_idx = futures[future]
            try:
                partials[base][v_idx] = future.result()
            except Exception as exc:
                print(f"[tune] {tuning_variants[base][v_idx]} FAILED: {exc}", flush=True)
                continue
            if all(p is not None for p in partials[base]):
                tuning[base] = tune_base(base, tuning_variants[base], partials[base])

    # Phase 2: final runs on every variant with the chosen configuration (KDD runs on its sample below).
    results = []
    names = [name for b in bases if b in tuning and b != "KDD" for name in by_base[b]]
    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as pool:
        futures = {pool.submit(run_variant, name, tuning[name.split("_")[0]]["best_config"]): name for name in names}
        for future in as_completed(futures):
            name = futures[future]
            try:
                row = future.result()
            except Exception as exc:
                print(f"[run] {name} FAILED: {exc}", flush=True)
                continue
            results.append(row)
            upsert_rows(RESULTS_TABLE, [{k: row[k] for k in ("Datasets", "NRMS", "AE", "Key Parameters", "Runtime_s")}], ["Datasets"])
            print(f"[run] {len(results)}/{len(names)} {name} | NRMS {row['NRMS']} | AE {row['AE']} | {row['Runtime_s']:.1f}s", flush=True)

    if "KDD" in tuning:
        run_kdd_sample(workers=min(workers, 4))
    else:
        # Rebuild from all cached results so a single-dataset run keeps the other datasets in the summary.
        rebuild_summary()
    return tuning, results


def write_summary(tuning, results):
    #Write chosen parameters, candidate scores and a before/after comparison.
    before = pd.read_excel(BACKUP_PATH)[["Datasets", "NRMS", "AE"]].rename(
        columns={"NRMS": "Untuned_NRMS", "AE": "Untuned_AE"})
    variants = pd.DataFrame(results)
    if variants.empty:
        return
    variants = variants.rename(columns={"NRMS": "Tuned_NRMS", "AE": "Tuned_AE"})
    variants = before.merge(variants, on="Datasets", how="right")
    random_results = _random_search_results()
    if random_results:
        variants.insert(3, "Random_NRMS", variants["Datasets"].map(lambda n: random_results.get(n, {}).get("NRMS")))
        variants.insert(4, "Random_AE", variants["Datasets"].map(lambda n: random_results.get(n, {}).get("AE")))
    variants.insert(0, "Base", variants["Datasets"].str.split("_").str[0])
    variants = variants.sort_values("Datasets")

    chosen = pd.DataFrame([{
        "Dataset": base,
        "Key Parameters": describe_config(info["best_config"]),
        "Chosen_Candidate": info["best_index"],
        "Val_Score_Tuned": info["best_val_score"],
        "Val_Score_Untuned": info["untuned_val_score"],
        "Tuning_Variants": ", ".join(info["tuning_variants"]),
        "Tuning_Rows": info["tuning_rows"],
        "Tuning_Time_s": info["tuning_time_s"],
    } for base, info in sorted(tuning.items())])
    candidates = pd.DataFrame([row for info in tuning.values() for row in info["candidate_rows"]])

    if random_results:
        metric_cols = ["Untuned_NRMS", "Random_NRMS", "Tuned_NRMS", "Mean_NRMS", "Median_NRMS",
                       "Untuned_AE", "Random_AE", "Tuned_AE", "Mean_AE", "Median_AE", "Runtime_s"]
    else:
        metric_cols = ["Untuned_NRMS", "Tuned_NRMS", "Mean_NRMS", "Median_NRMS",
                       "Untuned_AE", "Tuned_AE", "Mean_AE", "Median_AE", "Runtime_s"]
    per_dataset = variants.groupby("Base")[metric_cols].mean().reset_index()
    overall = variants[metric_cols].mean().to_frame("Average over all variants").T.reset_index(names="Base")

    with pd.ExcelWriter(SUMMARY_PATH) as writer:
        pd.concat([per_dataset, overall]).to_excel(writer, sheet_name="Before vs After", index=False)
        chosen.to_excel(writer, sheet_name="Chosen Parameters", index=False)
        candidates.to_excel(writer, sheet_name="Candidate Scores", index=False)
        variants.to_excel(writer, sheet_name="Per Variant", index=False)
    print(f"Saved tuning summary to {SUMMARY_PATH}", flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Tune GAIN hyperparameters per dataset")
    parser.add_argument("--datasets", type=str, help="Comma-separated base dataset names (default: all)")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--kdd-sample", action="store_true", help="Run all KDD variants on a 5,000-row random sample")
    parser.add_argument("--summary", action="store_true", help="Only rebuild tuning_results.xlsx from cached results")
    args = parser.parse_args()
    selected = [d.strip() for d in args.datasets.split(",")] if args.datasets else None
    if args.kdd_sample:
        run_kdd_sample(workers=min(args.workers, 4))
    elif args.summary:
        rebuild_summary()
    else:
        run_tuning(datasets=selected, workers=args.workers)
