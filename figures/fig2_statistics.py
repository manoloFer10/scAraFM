"""Significance tests drawn on Figure 2 (``figures.create_3panel_figure_heatmap --significance``).

Panel a — per dataset block (its models at the largest train count), the best model against the
second best by the plotted metric: paired bootstrap of the difference over the test cells
(:func:`evaluate.eval_finetune_json.paired_bootstrap_difference`, both models scored on the same
resampled cells), two-sided percentile p-value (:func:`paired_bootstrap_pvalue`). A dataset with
several leave-one-replicate-out folds is ranked by the fold mean; each fold is resampled on its
own and the difference of a resample is the mean over folds of the within-fold differences. When
the best value is shared by several models (exact tie), all of them are marked and no test is run.

Panel b — per scenario, two-sided Mann-Whitney U test between the per-model scores of the two
representation groups (one value per model, the fold mean where there are several folds).
Exact null distribution; with tied values, an exact permutation distribution instead.

No multiple-testing correction. Stars: * p < 0.05, ** p < 0.01, *** p < 0.001.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from evaluate.eval_finetune_json import (
    N_BOOTSTRAP,
    compute_metrics,
    extract_dataset_id_from_path,
    paired_bootstrap_difference,
    paired_bootstrap_pvalue,
    parse_model_info,
)

SIGNIFICANCE_LEVELS = [(0.001, "***"), (0.01, "**"), (0.05, "*")]
TIE_ATOL = 1e-12


def significance_stars(p: float, ns_label: str = "") -> str:
    """Stars for a p-value (``SIGNIFICANCE_LEVELS``); ``ns_label`` when not significant."""
    if p is None or not np.isfinite(p):
        return ns_label
    for threshold, stars in SIGNIFICANCE_LEVELS:
        if p < threshold:
            return stars
    return ns_label


def mann_whitney_groups(x, y) -> dict:
    """Two-sided Mann-Whitney U test of ``x`` against ``y`` (exact, permutation if ties)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    pooled = np.concatenate([x, y])
    has_ties = len(np.unique(pooled)) < len(pooled)
    method = stats.PermutationMethod(n_resamples=np.inf) if has_ties else "exact"
    res = stats.mannwhitneyu(x, y, alternative="two-sided", method=method)
    return {
        "n_x": len(x),
        "n_y": len(y),
        "U": float(res.statistic),
        "p_value": float(res.pvalue),
        "test": "Mann-Whitney U, two-sided, " + ("exact permutation (ties)" if has_ties else "exact"),
    }


def load_max_count_predictions(json_path: str | Path) -> tuple[int, dict]:
    """Test labels and predictions of every model at the largest train count of one JSON.

    Returns ``(train_count, {full_method: (y_true, y_pred)})`` with ``full_method`` named as in
    :func:`evaluate.eval_finetune_json.load_and_process_json`.
    """
    with open(json_path) as f:
        data = json.load(f)

    def count_of(item):
        key, experiment = item
        tc = experiment.get("train_count")
        return tc if tc is not None else int(key)

    key, experiment = max(data.items(), key=count_of)
    global_y_true = (experiment.get("ground_truth") or {}).get("labels")
    out = {}
    for battery_name, battery in experiment.get("batteries", {}).items():
        y_true = battery.get("test_labels")
        y_true = y_true if y_true is not None else global_y_true
        if y_true is None:
            continue
        for model_name, y_pred in battery.get("predictions", {}).items():
            if not y_pred:
                continue
            info = parse_model_info(battery_name, model_name)
            if info["model_family"] is None:
                continue
            out[f"{info['model_family']}_{info['variant']}"] = (np.asarray(y_true), np.asarray(y_pred))
    return count_of((key, experiment)), out


def group_jsons_by_dataset(json_files: list) -> dict:
    """``{dataset_id: [json paths]}`` (several paths = leave-one-replicate-out folds)."""
    by_dataset = defaultdict(list)
    for path in json_files:
        by_dataset[extract_dataset_id_from_path(str(path))].append(str(path))
    return dict(by_dataset)


def top_two_tests(
    max_rows: pd.DataFrame,
    dataset_jsons: dict,
    metric: str,
    n_bootstrap: int = N_BOOTSTRAP,
    random_state: int = 42,
) -> pd.DataFrame:
    """Best vs second-best model of every dataset block (panel a), one row per dataset.

    ``max_rows``: the rows of panel a (one per dataset and model, largest train count), as
    plotted. ``dataset_jsons``: the JSON paths behind each dataset id (one per fold).
    """
    records = []
    for dataset_id, rows in max_rows.groupby("dataset_id", sort=False):
        rows = rows.sort_values(metric, ascending=False, kind="mergesort")
        values = rows[metric].to_numpy(dtype=float)
        methods = rows["full_method"].tolist()
        tied = [m for m, v in zip(methods, values) if abs(v - values[0]) <= TIE_ATOL]
        record = {
            "dataset_id": dataset_id,
            "train_count": int(rows["train_count"].iloc[0]),
            "n_folds": int(rows["n_folds"].max()) if "n_folds" in rows else 1,
            "n_models": len(rows),
            "metric": metric,
            "best_method": methods[0],
            "best_value": values[0],
            "second_method": methods[1],
            "second_value": values[1],
            "difference": values[0] - values[1],
            "tie": len(tied) > 1,
            "bold_methods": ";".join(tied),
        }
        if len(tied) > 1:
            record.update({"n_bootstrap": n_bootstrap, "n_bootstrap_valid": 0, "p_value": np.nan, "stars": ""})
            records.append(record)
            continue

        paths = dataset_jsons.get(dataset_id)
        if not paths:
            raise KeyError(f"No result JSON for dataset {dataset_id}")
        fold_deltas, fold_point_diffs = [], []
        for fold, path in enumerate(sorted(paths)):
            _, preds = load_max_count_predictions(path)
            (y_a, p_a), (y_b, p_b) = preds[methods[0]], preds[methods[1]]
            if not np.array_equal(y_a, y_b):
                raise ValueError(
                    f"{dataset_id} ({path}): {methods[0]} and {methods[1]} store their test cells in a "
                    "different order; the paired bootstrap needs the same cells in the same order"
                )
            fold_point_diffs.append(
                compute_metrics(y_a, p_a, n_bootstrap=2)[metric] - compute_metrics(y_b, p_b, n_bootstrap=2)[metric]
            )
            fold_deltas.append(
                paired_bootstrap_difference(y_a, p_a, p_b, metric, n_bootstrap, random_state + fold)
            )
        if not np.isclose(np.mean(fold_point_diffs), record["difference"], atol=1e-9):
            raise ValueError(f"{dataset_id}: difference from the predictions does not match the plotted values")
        deltas = np.mean(np.vstack(fold_deltas), axis=0)
        finite = deltas[np.isfinite(deltas)]
        p_value = paired_bootstrap_pvalue(deltas)
        record.update({
            "n_bootstrap": n_bootstrap,
            "n_bootstrap_valid": len(finite),
            "difference_boot_sd": float(np.std(finite, ddof=1)),
            "difference_ci95_low": float(np.percentile(finite, 2.5)),
            "difference_ci95_high": float(np.percentile(finite, 97.5)),
            "p_value": p_value,
            "stars": significance_stars(p_value),
        })
        records.append(record)
    return pd.DataFrame(records)


def draw_significance_bracket(ax, x0: float, x1: float, y: float, label: str, height: float = 0.012,
                              fontsize: float = 10) -> None:
    """Bracket from ``x0`` to ``x1`` at height ``y`` (data coordinates) with ``label`` above it."""
    ax.plot([x0, x0, x1, x1], [y, y + height, y + height, y], color="black", linewidth=1.0, zorder=5)
    ax.text((x0 + x1) / 2, y + height, label, ha="center", va="bottom", fontsize=fontsize, zorder=5)
