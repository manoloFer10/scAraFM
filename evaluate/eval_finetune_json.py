"""Helpers for loading finetune-experiment JSON results into a tidy DataFrame.

Only the subset of the upstream evaluation module used by the figure-generation
scripts under `figures/` is kept here:
    - constants: DEFAULT_LEAF_GROUPS, GROUP_ORDER, MODEL_FAMILY_DISPLAY,
      VARIANT_DISPLAY, METRIC_DISPLAY
    - functions: find_json_files, parse_model_info, load_and_process_json,
      load_all_results, get_grouped_datasets

Error bars: every ``<metric>_ci95`` is a 95% CI half-width from N_BOOTSTRAP bootstrap
resamples of the test cells (CI95_Z x the standard deviation of the resampled metric
values, see ``bootstrap_metrics``). A dataset evaluated leave-one-replicate-out has one
JSON per held-out replicate; ``load_all_results`` averages them (``average_folds``).
Two models scored on the same test cells are compared with ``paired_bootstrap_difference``
(same resamples for both) and ``paired_bootstrap_pvalue``.
"""

import glob
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import label_binarize


DEFAULT_LEAF_GROUPS = {
    "SRP398011": "Random Split",
    "SRP169576": "Random Split",
    "SRP148288": "Random Split",
    "SRP166333": "Random Split",
    "SRP285817": "Random Split",
    "ERP132245": "Random Split",
    "GSE226826": "Random Split",
    "GSE235495": "Replicate Split",
    "GSE273033": "Replicate Split",
    "GSE273033_to_ERP132245": "Cross Experiment Split",
    "SRP398011_to_GSE226826": "Cross Experiment Split",
}

GROUP_ORDER = ["Random Split", "Replicate Split", "Cross Experiment Split"]

MODEL_FAMILY_DISPLAY = {
    "logreg": "LR",
    "xgboost": "XGB",
    "mlp": "MLP",
    "scbert": "CNN",
}

VARIANT_DISPLAY = {
    "raw": "RAW",
    "CLS": "CLS",
    "WM": "WM",
    "ENS": "ENS",
    "PCA_1": "PCA (1D)",
    "PCA_2": "PCA (2D)",
    "PCA_3": "PCA (3D)",
    "finetuned": "CNN",
}

METRIC_DISPLAY = {
    "accuracy": "Accuracy",
    "f1_macro": "F1 Macro",
    "f1_weighted": "F1 Weighted",
    "aucroc": "AUROC",
}

N_BOOTSTRAP = 2000  
CI95_Z = 1.96     


def find_json_files(results_dir: str) -> list:
    """Recursively find all experiment_results*.json files."""
    pattern = os.path.join(results_dir, "**", "experiment_results*.json")
    return sorted(glob.glob(pattern, recursive=True))


def bootstrap_metrics(y_true: list, y_pred: list, n_bootstrap: int = N_BOOTSTRAP, random_state: int = 42) -> dict:
    """Metric values over ``n_bootstrap`` bootstrap resamples of the test cells.

    Each resample draws ``len(y_true)`` cells with replacement. Predictions are hard labels,
    so every metric is a function of the confusion matrix, and resampling the cells is the
    same as drawing the confusion-matrix counts from a multinomial. Metrics follow the
    conventions of the point estimates in :func:`compute_metrics`: classes absent from a
    resample are left out, and AUROC (one-vs-rest, macro) is NaN when a class has no true
    cells in the resample.

    Returns ``{metric: array of n_bootstrap values}``.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    classes, codes = np.unique(np.concatenate([y_true, y_pred]), return_inverse=True)
    k = len(classes)
    counts = np.bincount(codes[:n] * k + codes[n:], minlength=k * k)

    rng = np.random.RandomState(random_state)
    cm = rng.multinomial(n, counts / n, size=n_bootstrap).reshape(n_bootstrap, k, k).astype(float)
    return _metrics_from_confusion(cm, n)


def _metrics_from_confusion(cm: np.ndarray, n: int) -> dict:
    """Metrics of :func:`bootstrap_metrics` from a stack of confusion matrices (resample, true, predicted)."""
    tp = np.einsum("bii->bi", cm)
    support = cm.sum(axis=2)    # true cells per class
    predicted = cm.sum(axis=1)  # predicted cells per class
    present = (support + predicted) > 0

    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(present, 2 * tp / (support + predicted), 0.0)
        # AUROC of a hard prediction = (sensitivity + specificity) / 2, per class.
        auc = (tp / support + (n - support - predicted + tp) / (n - support)) / 2
        aucroc = np.where(present, auc, 0.0).sum(axis=1) / present.sum(axis=1)

    return {
        "accuracy": tp.sum(axis=1) / n,
        "f1_macro": f1.sum(axis=1) / present.sum(axis=1),
        "f1_weighted": (support * f1).sum(axis=1) / n,
        "aucroc": aucroc,
    }


def paired_bootstrap_difference(
    y_true: list,
    y_pred_a: list,
    y_pred_b: list,
    metric: str = "aucroc",
    n_bootstrap: int = N_BOOTSTRAP,
    random_state: int = 42,
) -> np.ndarray:
    """Metric of model A minus metric of model B over ``n_bootstrap`` paired resamples.

    Both models must be scored on the same test cells in the same order. Each resample draws
    ``len(y_true)`` cells with replacement and scores both models on those same cells; as in
    :func:`bootstrap_metrics`, this is drawn as multinomial counts of the
    (true, predicted A, predicted B) triples. Same metric conventions as :func:`bootstrap_metrics`.

    Returns an array of ``n_bootstrap`` differences (NaN where the metric is undefined).
    """
    y_true = np.asarray(y_true)
    y_pred_a = np.asarray(y_pred_a)
    y_pred_b = np.asarray(y_pred_b)
    n = len(y_true)
    if not (len(y_pred_a) == len(y_pred_b) == n):
        raise ValueError(f"Length mismatch: y_true={n}, A={len(y_pred_a)}, B={len(y_pred_b)}")
    classes, codes = np.unique(np.concatenate([y_true, y_pred_a, y_pred_b]), return_inverse=True)
    k = len(classes)
    t, a, b = codes[:n], codes[n:2 * n], codes[2 * n:]
    counts = np.bincount((t * k + a) * k + b, minlength=k ** 3)

    rng = np.random.RandomState(random_state)
    draws = rng.multinomial(n, counts / n, size=n_bootstrap).reshape(n_bootstrap, k, k, k).astype(float)
    metric_a = _metrics_from_confusion(draws.sum(axis=3), n)[metric]
    metric_b = _metrics_from_confusion(draws.sum(axis=2), n)[metric]
    return metric_a - metric_b


def paired_bootstrap_pvalue(differences: np.ndarray) -> float:
    """Two-sided percentile p-value of a bootstrap distribution of differences against 0.

    ``p = min(1, 2 * min((1 + #{d <= 0}) / (B + 1), (1 + #{d >= 0}) / (B + 1)))`` over the
    ``B`` finite differences.
    """
    d = np.asarray(differences, dtype=float)
    d = d[np.isfinite(d)]
    b = len(d)
    if b == 0:
        return np.nan
    low = (1 + np.sum(d <= 0)) / (b + 1)
    high = (1 + np.sum(d >= 0)) / (b + 1)
    return float(min(1.0, 2 * min(low, high)))


def _bootstrap_std(values: np.ndarray) -> float:
    """Standard deviation of a bag of bootstrap metric values (NaN resamples ignored)."""
    values = np.asarray(values, dtype=float)
    return float(np.nanstd(values, ddof=1)) if np.isfinite(values).sum() > 1 else np.nan


def compute_metrics(
    y_true: list,
    y_pred: list,
    n_bootstrap: int = N_BOOTSTRAP,
    random_state: int = 42,
    keep_bootstrap: bool = False,
) -> dict:
    """Compute classification metrics (accuracy, F1, AUROC) with bootstrap error estimates.

    For each metric, ``<metric>_std`` is the standard deviation over the bootstrap resamples
    of :func:`bootstrap_metrics` and ``<metric>_ci95`` the 95% CI half-width (CI95_Z x std).
    With ``keep_bootstrap`` the resampled values are returned too, as ``<metric>_boot``.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    if len(y_true) != len(y_pred):
        print(f"  Warning: Length mismatch - y_true={len(y_true)}, y_pred={len(y_pred)}. Skipping.")
        return None

    metrics = {
        "accuracy": float(np.mean(y_true == y_pred)),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }

    try:
        classes = np.unique(np.concatenate([y_true, y_pred]))
        if len(classes) == 2:
            metrics["aucroc"] = float(roc_auc_score(y_true, y_pred))
        elif len(classes) > 2:
            y_true_bin = label_binarize(y_true, classes=classes)
            y_pred_bin = label_binarize(y_pred, classes=classes)
            metrics["aucroc"] = float(
                roc_auc_score(y_true_bin, y_pred_bin, average="macro", multi_class="ovr")
            )
        else:
            metrics["aucroc"] = np.nan
    except Exception:
        metrics["aucroc"] = np.nan

    for name, values in bootstrap_metrics(y_true, y_pred, n_bootstrap, random_state).items():
        metrics[f"{name}_std"] = _bootstrap_std(values)
        metrics[f"{name}_ci95"] = CI95_Z * metrics[f"{name}_std"]
        if keep_bootstrap:
            metrics[f"{name}_boot"] = values

    return metrics


def extract_dataset_id_from_path(json_path: str) -> str:
    """Extract dataset id from a results JSON path."""
    path = Path(json_path)
    filename = path.stem
    if filename.startswith("experiment_results_"):
        return filename.replace("experiment_results_", "")
    return path.parent.name


def parse_model_info(battery_name: str, model_name: str) -> dict:
    """Parse battery/model names to (model_family, input_type, variant) tuple-like dict."""
    info = {
        "battery": battery_name,
        "model": model_name,
        "model_family": None,
        "input_type": None,
        "variant": None,
        "is_pca": False,
    }

    if battery_name == "scbert_classifier":
        info["model_family"] = "scbert"
        info["input_type"] = "raw"
        info["variant"] = "finetuned"
        return info

    if "logreg" in model_name.lower():
        info["model_family"] = "logreg"
    elif "xgboost" in model_name.lower():
        info["model_family"] = "xgboost"
    elif "mlp" in model_name.lower():
        info["model_family"] = "mlp"

    if battery_name == "battery_raw":
        info["input_type"] = "raw"
        info["variant"] = "raw"
    elif battery_name == "battery_embeddings_cls":
        info["input_type"] = "embeddings"
        info["variant"] = "CLS"
    elif battery_name == "battery_WM":
        info["input_type"] = "embeddings"
        info["variant"] = "WM"
    elif battery_name == "battery_embeddings_per_gene":
        info["input_type"] = "embeddings"
        if model_name.startswith("ensemble_"):
            info["variant"] = "ENS"
        elif model_name.startswith("PCA_"):
            parts = model_name.split("_")
            if len(parts) >= 2:
                info["variant"] = f"PCA_{parts[1]}"
                info["is_pca"] = True

    return info


def load_and_process_json(
    json_path: str,
    hide_pca: bool = False,
    n_bootstrap: int = N_BOOTSTRAP,
    keep_bootstrap: bool = False,
) -> pd.DataFrame:
    """Load a single experiment_results*.json and compute per-model metrics.

    ``n_bootstrap`` controls the number of bootstrap resamples behind the per-metric error
    columns (``*_std`` and ``*_ci95``, e.g. the ``±`` shown in the heatmap cells).
    ``keep_bootstrap`` also keeps the resampled values (``*_boot`` columns).
    """
    with open(json_path, "r") as f:
        data = json.load(f)

    dataset_id = extract_dataset_id_from_path(json_path)

    records = []
    for train_count_str, experiment in data.items():
        train_count = experiment.get(
            "train_count",
            int(train_count_str) if train_count_str.isdigit() else None,
        )
        ground_truth = experiment.get("ground_truth")
        batteries = experiment.get("batteries", {})

        global_y_true = ground_truth.get("labels") if ground_truth else None

        for battery_name, battery_data in batteries.items():
            predictions = battery_data.get("predictions", {})
            battery_test_labels = battery_data.get("test_labels")
            y_true = battery_test_labels if battery_test_labels is not None else global_y_true
            if y_true is None:
                continue

            for model_name, y_pred in predictions.items():
                if not y_pred:
                    continue

                model_info = parse_model_info(battery_name, model_name)
                if model_info["is_pca"] and hide_pca:
                    continue
                if model_info["model_family"] is None:
                    continue

                metrics = compute_metrics(y_true, y_pred, n_bootstrap=n_bootstrap, keep_bootstrap=keep_bootstrap)
                if metrics is None:
                    continue

                records.append({
                    "dataset_id": dataset_id,
                    "train_count": train_count,
                    "model_family": model_info["model_family"],
                    "input_type": model_info["input_type"],
                    "variant": model_info["variant"],
                    "full_method": f"{model_info['model_family']}_{model_info['variant']}",
                    "n_folds": 1,
                    **metrics,
                })

    return pd.DataFrame(records)


def average_folds(fold_dfs: list) -> pd.DataFrame:
    """Combine the per-fold tables of one dataset evaluated leave-one-replicate-out.

    ``fold_dfs`` holds one table per held-out replicate (:func:`load_and_process_json` with
    ``keep_bootstrap=True``). Folds are matched by train count. The largest train count of a
    fold is its ``ALL`` run, whose size depends on the held-out replicate: the ``ALL`` runs
    are matched with each other and reported at the mean of their sizes (a largest count that
    another fold also ran is an ordinary train count). For each model the metric is the mean
    of the fold values, and its error is taken over the full bag of bootstrap values of those
    folds (``<metric>_std`` = std of the bag, ``<metric>_ci95`` = CI95_Z x std). A train
    count that does not fit in every fold is reported from the folds that ran it; ``n_folds``
    gives the number of folds behind each row.
    """
    counts = [set(df["train_count"]) for df in fold_dfs]
    folds = []
    for fold, df in enumerate(fold_dfs):
        df = df.copy()
        df["_fold"] = fold
        largest = df["train_count"].max()
        shared = any(largest in other for i, other in enumerate(counts) if i != fold)
        df["_level"] = df["train_count"] if shared else df["train_count"].where(df["train_count"] != largest, -1)
        folds.append(df)
    folds = pd.concat(folds, ignore_index=True)

    boot_cols = [c for c in folds.columns if c.endswith("_boot")]
    rows = []
    for _, group in folds.groupby(["_level", "full_method"], sort=False):
        row = group.iloc[0].drop(["_fold", "_level"]).to_dict()
        row["train_count"] = int(round(group["train_count"].mean()))
        row["n_folds"] = int(group["_fold"].nunique())
        for boot_col in boot_cols:
            metric = boot_col[: -len("_boot")]
            bag = np.concatenate(list(group[boot_col]))
            row[metric] = float(np.mean(group[metric].to_numpy(dtype=float)))
            row[f"{metric}_std"] = _bootstrap_std(bag)
            row[f"{metric}_ci95"] = CI95_Z * row[f"{metric}_std"]
            row[boot_col] = bag
        rows.append(row)

    result = pd.DataFrame(rows)
    partial = result[result["n_folds"] < len(fold_dfs)]
    for train_count, n_folds in partial.groupby("train_count")["n_folds"].max().items():
        print(f"  train_count={train_count}: reported from {n_folds} of {len(fold_dfs)} folds")
    return result


def load_all_results(json_files: list, hide_pca: bool = False, n_bootstrap: int = N_BOOTSTRAP) -> pd.DataFrame:
    """Load and concatenate multiple experiment_results*.json files.

    ``n_bootstrap`` is forwarded to :func:`load_and_process_json` to control the bootstrap
    resampling used for the ``*_std`` / ``*_ci95`` columns. Several JSON files with the same
    dataset id are the folds of a leave-one-replicate-out evaluation (one file per held-out
    replicate) and are combined with :func:`average_folds`.
    """
    dfs_by_dataset = defaultdict(list)
    for json_file in json_files:
        print(f"Loading: {json_file}")
        df = load_and_process_json(json_file, hide_pca=hide_pca, n_bootstrap=n_bootstrap, keep_bootstrap=True)
        if not df.empty:
            dfs_by_dataset[df["dataset_id"].iloc[0]].append(df)
            print(f"  Found {len(df)} records across {df['train_count'].nunique()} train counts")

    if not dfs_by_dataset:
        return pd.DataFrame()

    all_dfs = []
    for dataset_id, dfs in dfs_by_dataset.items():
        if len(dfs) > 1:
            print(f"Averaging {len(dfs)} leave-one-replicate-out folds for {dataset_id}")
            all_dfs.append(average_folds(dfs))
        else:
            all_dfs.append(dfs[0])

    results = pd.concat(all_dfs, ignore_index=True)
    return results.drop(columns=[c for c in results.columns if c.endswith("_boot")])


def get_grouped_datasets(datasets: list, dataset_groups: dict, include_empty_groups: bool = True) -> list:
    """Return [(dataset_id, group_name), ...] ordered by GROUP_ORDER."""
    grouped = defaultdict(list)
    ungrouped = []

    for ds in datasets:
        group = dataset_groups.get(ds)
        if group:
            grouped[group].append(ds)
        else:
            ungrouped.append(ds)

    ordered = []
    for group in GROUP_ORDER:
        if group in grouped:
            for ds in sorted(grouped[group]):
                ordered.append((ds, group))
        elif include_empty_groups:
            ordered.append((f"__placeholder__{group}", group))

    for ds in sorted(ungrouped):
        ordered.append((ds, None))

    return ordered
