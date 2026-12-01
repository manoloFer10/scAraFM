#!/usr/bin/env python
"""
scAraFM vs released plant single-cell foundation models, all fine-tuned with the CNN + MLP
head (leaf).

Same format as :mod:`figures.create_random_init_figure`: rows = datasets grouped by split type
with side brackets, metric vs. train count, bootstrap 95% CI error bars, a single column with
one line per model:
    - "scAra + CNN + MLP"          (results of ``evaluate.finetune``)
    - "scPlantLLM + CNN + MLP"     (results of ``evaluate.finetune_cnn --embedding_model scPlantLLM``)
    - "scPlantFormer + CNN + MLP"  (drawn when its results directory is given)

Every result set is loaded like the subplot matrix does (``load_all_results``, so several JSONs
of one dataset are averaged as leave-one-replicate-out folds; the random split of GSE273033
comes from its own JSON), then only the CNN + MLP head is kept.

Besides the figure (PNG + SVG) a summary CSV with one row per (dataset, train count, model) is
written. Train counts that are not present for every model, or with a different number of
folds, are reported on stdout.

Run from the repo root:
    python -m figures.create_scfm_baselines_figure --help
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

# Ensure repository root is importable when running this file directly.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluate.eval_finetune_json import (  # noqa: E402
    DEFAULT_LEAF_GROUPS,
    METRIC_DISPLAY,
    N_BOOTSTRAP,
    get_grouped_datasets,
)
from figures.create_3panel_figure import format_dataset_label  # noqa: E402
from figures.create_random_init_figure import RANDOM_ALIAS, load_cnn_results  # noqa: E402
from figures.create_subplot_matrix_figure import draw_group_brackets  # noqa: E402


MODEL_ORDER = ["scAra", "scPlantLLM", "scPlantFormer"]

MODEL_DISPLAY = {model: f"{model} + CNN + MLP" for model in MODEL_ORDER}

# scAra keeps the CNN encoding of the subplot matrix (black, star). The lines also differ in
# marker and line style, so they do not rely on colour alone (colours: Okabe-Ito).
MODEL_STYLE = {
    "scAra": {"color": "#000000", "marker": "*", "linestyle": "-", "markersize": 8},
    "scPlantLLM": {"color": "#0072B2", "marker": "o", "linestyle": "--", "markersize": 6},
    "scPlantFormer": {"color": "#009E73", "marker": "s", "linestyle": "-.", "markersize": 5},
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Training-sweep figure: CNN + MLP head on scAraFM vs released plant foundation models"
    )
    p.add_argument("--scara-results-dir", type=str, default="results/final_leaf",
                   help="Directory with the experiment_results*.json files of scAraFM")
    p.add_argument("--scara-random-json-path", type=str,
                   default="results/GSE_RANDOM_SPLIT/GSE273033/experiment_results.json",
                   help="scAraFM, random split of GSE273033 (set empty to skip)")
    p.add_argument("--scplantllm-results-dir", type=str,
                   default="results/revision_R1/scfm_baselines/scPlantLLM_counts/final",
                   help="Directory with the experiment_results*.json files of scPlantLLM (set empty to skip the model)")
    p.add_argument("--scplantllm-random-json-path", type=str,
                   default="results/revision_R1/scfm_baselines/scPlantLLM_counts/final_random_GSE273033/experiment_results.json",
                   help="scPlantLLM, random split of GSE273033 (set empty to skip)")
    p.add_argument("--scplantformer-results-dir", type=str, default="",
                   help="Directory with the experiment_results*.json files of scPlantFormer (empty: model not drawn)")
    p.add_argument("--scplantformer-random-json-path", type=str, default="",
                   help="scPlantFormer, random split of GSE273033 (set empty to skip)")
    p.add_argument("--metric", type=str, default="aucroc",
                   choices=["accuracy", "f1_macro", "f1_weighted", "aucroc"], help="Metric to plot")
    p.add_argument("--n-bootstrap", type=int, default=N_BOOTSTRAP,
                   help="Number of bootstrap resamples per model (drives the <metric>_ci95 error bars)")
    p.add_argument("--outpath", type=str, default=None,
                   help="Output PNG path; the SVG is written next to it "
                        "(default: evaluation/figure_creation/scfm_baselines_cnn_<metric>.png)")
    p.add_argument("--summary-path", type=str, default=None,
                   help="Output CSV with the plotted values (default: <outpath stem>_summary.csv next to the figure)")
    p.add_argument("--dpi", type=int, default=300, help="Figure resolution")
    return p.parse_args()


def build_summary(results_by_model: dict, metric: str, dataset_groups: dict) -> pd.DataFrame:
    """One row per (dataset, train count, model), with a ``paired`` flag.

    A row is paired when every model has the same dataset and train count with the same
    number of folds.
    """
    models = [m for m in MODEL_ORDER if m in results_by_model]
    frames = []
    for model in models:
        df = results_by_model[model]
        frames.append(
            pd.DataFrame(
                {
                    "dataset_id": df["dataset_id"],
                    "split": df["dataset_id"].map(dataset_groups),
                    "train_count": df["train_count"],
                    "model_id": model,
                    "model": MODEL_DISPLAY[model],
                    metric: df[metric],
                    f"{metric}_ci95": df[f"{metric}_ci95"],
                    "n_folds": df["n_folds"],
                }
            )
        )
    summary = pd.concat(frames, ignore_index=True)

    keys = ["dataset_id", "train_count", "n_folds"]
    summary["paired"] = summary.groupby(keys)["model_id"].transform("nunique") == len(models)

    order = {ds: i for i, (ds, _) in enumerate(get_grouped_datasets(sorted(summary["dataset_id"].unique()), dataset_groups, include_empty_groups=False))}
    summary["_order"] = summary["dataset_id"].map(order)
    summary["_model"] = summary["model_id"].map(MODEL_ORDER.index)
    return summary.sort_values(["_order", "train_count", "_model"]).drop(columns=["_order", "_model"]).reset_index(drop=True)


def create_scfm_baselines_figure(
    summary: pd.DataFrame,
    metric: str,
    outpath: Path,
    dataset_groups: dict,
    figsize_per_subplot: tuple = (7, 2.6),
    dpi: int = 300,
) -> Path:
    """Rows = datasets (grouped by split type), one line per model."""
    grouped_datasets = get_grouped_datasets(
        sorted(summary["dataset_id"].unique()), dataset_groups, include_empty_groups=False
    )
    n_rows = len(grouped_datasets)
    models_in_plot = [m for m in MODEL_ORDER if m in summary["model_id"].unique()]

    fig, axes = plt.subplots(
        n_rows,
        1,
        figsize=(figsize_per_subplot[0], figsize_per_subplot[1] * n_rows),
        squeeze=False,
        sharex=True,
        sharey=True,
    )

    current_group = None
    group_start_rows: dict[str, int] = {}
    group_end_rows: dict[str, int] = {}

    for i, (dataset_id, group) in enumerate(grouped_datasets):
        if group:
            if group != current_group:
                group_start_rows[group] = i
                current_group = group
            group_end_rows[group] = i

        ax = axes[i, 0]
        subset = summary[summary["dataset_id"] == dataset_id].sort_values("train_count")

        for model in models_in_plot:
            model_data = subset[subset["model_id"] == model]
            if model_data.empty:
                continue
            ci = model_data[f"{metric}_ci95"]
            ax.errorbar(
                model_data["train_count"],
                model_data[metric],
                yerr=None if ci.isna().all() else ci,
                label=MODEL_DISPLAY[model],
                linewidth=1.5,
                capsize=3,
                capthick=1,
                elinewidth=1,
                alpha=0.9,
                **MODEL_STYLE[model],
            )

        ax.set_xscale("log")
        ax.set_xlim(left=500, right=45000)
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3, which="both", axis="both")
        ax.set_ylabel(f"{format_dataset_label(dataset_id)}\n{METRIC_DISPLAY[metric]}", fontsize=10)
        if i == n_rows - 1:
            ax.set_xlabel("Train count", fontsize=10)

    plt.tight_layout(rect=[0.08, 0.05, 1, 0.98])
    fig.canvas.draw()
    draw_group_brackets(fig, axes, group_start_rows, group_end_rows)

    legend_handles = [Line2D([0], [0], linewidth=1.5, **MODEL_STYLE[model]) for model in models_in_plot]
    fig.legend(
        legend_handles,
        [MODEL_DISPLAY[model] for model in models_in_plot],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        ncol=1,
        fontsize=9,
        framealpha=0.9,
    )

    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, dpi=dpi, bbox_inches="tight")
    fig.savefig(outpath.with_suffix(".svg"), format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {outpath}")
    return outpath


def main() -> None:
    args = parse_args()

    outpath = Path(args.outpath or f"evaluation/figure_creation/scfm_baselines_cnn_{args.metric}.png")
    summary_path = Path(args.summary_path) if args.summary_path else outpath.with_name(outpath.stem + "_summary.csv")

    sources = {
        "scAra": (args.scara_results_dir, args.scara_random_json_path),
        "scPlantLLM": (args.scplantllm_results_dir, args.scplantllm_random_json_path),
        "scPlantFormer": (args.scplantformer_results_dir, args.scplantformer_random_json_path),
    }
    results_by_model = {
        model: load_cnn_results(results_dir, random_json, args.n_bootstrap)
        for model, (results_dir, random_json) in sources.items()
        if results_dir
    }

    dataset_groups = dict(DEFAULT_LEAF_GROUPS)
    dataset_groups[RANDOM_ALIAS] = "Random Split"

    summary = build_summary(results_by_model, args.metric, dataset_groups)

    unpaired = summary[~summary["paired"]]
    if unpaired.empty:
        print(f"All {len(summary) // len(results_by_model)} (dataset, train count) points have every model ({', '.join(results_by_model)}).")
    else:
        print("WARNING: points without a counterpart (same dataset, train count and number of folds) in every model:")
        print(unpaired[["dataset_id", "train_count", "model_id", "n_folds"]].to_string(index=False))

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False)
    print(f"Saved: {summary_path}")

    create_scfm_baselines_figure(
        summary=summary,
        metric=args.metric,
        outpath=outpath,
        dataset_groups=dataset_groups,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()
