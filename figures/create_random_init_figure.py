#!/usr/bin/env python
"""
Pretrained vs randomly initialised scAraFM, both fine-tuned with the CNN + MLP head (leaf).

Same format as the training-sweep subplot matrix (:mod:`figures.create_subplot_matrix_figure`):
rows = datasets grouped by split type with side brackets, metric vs. train count, bootstrap
95% CI error bars. There is a single column, with one line per initialisation:
    - "Pretrained scAra + CNN + MLP"            (results of ``evaluate.finetune``)
    - "Randomly initialized scAra + CNN + MLP"  (results of ``evaluate.finetune_cnn`` on the
      untrained checkpoint saved by ``model.train --init_only``)

Both result sets are loaded like the subplot matrix does (``load_all_results``, so several
JSONs of one dataset are averaged as leave-one-replicate-out folds; the random split of
GSE273033 comes from its own JSON), then only the CNN + MLP head is kept.

Besides the figure (PNG + SVG) a summary CSV with one row per (dataset, train count,
initialisation) is written. Train counts present for only one initialisation, or with a
different number of folds, are reported on stdout.

Run from the repo root:
    python -m figures.create_random_init_figure --help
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
    find_json_files,
    get_grouped_datasets,
    load_all_results,
)
from figures.create_3panel_figure import (  # noqa: E402
    append_random_split_full_dataset,
    format_dataset_label,
)
from figures.create_subplot_matrix_figure import draw_group_brackets  # noqa: E402


RANDOM_ALIAS = "GSE273033_random"

INIT_ORDER = ["pretrained", "random_init"]

INIT_DISPLAY = {
    "pretrained": "Pretrained scAra + CNN + MLP",
    "random_init": "Randomly initialized scAra + CNN + MLP",
}

# Pretrained keeps the CNN encoding of the subplot matrix (black, star). The two lines also
# differ in marker and line style, so they do not rely on colour alone.
INIT_STYLE = {
    "pretrained": {"color": "#000000", "marker": "*", "linestyle": "-", "markersize": 8},
    "random_init": {"color": "#D55E00", "marker": "o", "linestyle": "--", "markersize": 6},
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Training-sweep figure: CNN + MLP head on the pretrained vs the randomly initialised scAraFM"
    )
    p.add_argument(
        "--pretrained-results-dir",
        type=str,
        default="results/final_leaf",
        help="Directory with the experiment_results*.json files of the pretrained model",
    )
    p.add_argument(
        "--pretrained-random-json-path",
        type=str,
        default="results/GSE_RANDOM_SPLIT/GSE273033/experiment_results.json",
        help="Pretrained model, random split of GSE273033 (set empty to skip)",
    )
    p.add_argument(
        "--random-init-results-dir",
        type=str,
        default="results/revision_R1/random_init/final",
        help="Directory with the experiment_results*.json files of the randomly initialised model",
    )
    p.add_argument(
        "--random-init-random-json-path",
        type=str,
        default="results/revision_R1/random_init/final_random_GSE273033/experiment_results.json",
        help="Randomly initialised model, random split of GSE273033 (set empty to skip)",
    )
    p.add_argument(
        "--metric",
        type=str,
        default="aucroc",
        choices=["accuracy", "f1_macro", "f1_weighted", "aucroc"],
        help="Metric to plot",
    )
    p.add_argument(
        "--n-bootstrap",
        type=int,
        default=N_BOOTSTRAP,
        help="Number of bootstrap resamples per model (drives the <metric>_ci95 error bars)",
    )
    p.add_argument(
        "--outpath",
        type=str,
        default=None,
        help="Output PNG path; the SVG is written next to it "
        "(default: evaluation/figure_creation/random_init_cnn_<metric>.png)",
    )
    p.add_argument(
        "--summary-path",
        type=str,
        default=None,
        help="Output CSV with the plotted values (default: <outpath stem>_summary.csv next to the figure)",
    )
    p.add_argument("--dpi", type=int, default=300, help="Figure resolution")
    return p.parse_args()


def load_cnn_results(results_dir: str, random_json_path: str, n_bootstrap: int) -> pd.DataFrame:
    """CNN + MLP rows of one result set, random-split GSE273033 appended under ``RANDOM_ALIAS``."""
    json_files = find_json_files(results_dir)
    if not json_files:
        raise FileNotFoundError(f"No experiment_results*.json files under {results_dir}")

    results_df = load_all_results(json_files, hide_pca=True, n_bootstrap=n_bootstrap)
    if random_json_path:
        results_df = append_random_split_full_dataset(
            results_df=results_df,
            random_json_path=Path(random_json_path),
            alias_dataset_id=RANDOM_ALIAS,
            n_bootstrap=n_bootstrap,
        )
    if results_df.empty:
        raise RuntimeError(f"No valid rows loaded from JSON files under {results_dir}")
    return results_df[results_df["model_family"] == "scbert"].copy()


def build_summary(results_by_init: dict, metric: str, dataset_groups: dict) -> pd.DataFrame:
    """One row per (dataset, train count, initialisation), with a ``paired`` flag.

    A row is paired when the other initialisation has the same dataset and train count with
    the same number of folds.
    """
    frames = []
    for init in INIT_ORDER:
        df = results_by_init[init]
        frames.append(
            pd.DataFrame(
                {
                    "dataset_id": df["dataset_id"],
                    "split": df["dataset_id"].map(dataset_groups),
                    "train_count": df["train_count"],
                    "init": init,
                    "model": INIT_DISPLAY[init],
                    metric: df[metric],
                    f"{metric}_ci95": df[f"{metric}_ci95"],
                    "n_folds": df["n_folds"],
                }
            )
        )
    summary = pd.concat(frames, ignore_index=True)

    keys = ["dataset_id", "train_count", "n_folds"]
    n_inits = summary.groupby(keys)["init"].transform("nunique")
    summary["paired"] = n_inits == len(INIT_ORDER)

    order = {ds: i for i, (ds, _) in enumerate(get_grouped_datasets(sorted(summary["dataset_id"].unique()), dataset_groups, include_empty_groups=False))}
    summary["_order"] = summary["dataset_id"].map(order)
    summary["_init"] = summary["init"].map(INIT_ORDER.index)
    return summary.sort_values(["_order", "train_count", "_init"]).drop(columns=["_order", "_init"]).reset_index(drop=True)


def create_random_init_figure(
    summary: pd.DataFrame,
    metric: str,
    outpath: Path,
    dataset_groups: dict,
    figsize_per_subplot: tuple = (7, 2.6),
    dpi: int = 300,
) -> Path:
    """Rows = datasets (grouped by split type), one line per initialisation."""
    grouped_datasets = get_grouped_datasets(
        sorted(summary["dataset_id"].unique()), dataset_groups, include_empty_groups=False
    )
    n_rows = len(grouped_datasets)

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

        for init in INIT_ORDER:
            init_data = subset[subset["init"] == init]
            if init_data.empty:
                continue
            ci = init_data[f"{metric}_ci95"]
            ax.errorbar(
                init_data["train_count"],
                init_data[metric],
                yerr=None if ci.isna().all() else ci,
                label=INIT_DISPLAY[init],
                linewidth=1.5,
                capsize=3,
                capthick=1,
                elinewidth=1,
                alpha=0.9,
                **INIT_STYLE[init],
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

    inits_in_plot = [init for init in INIT_ORDER if init in summary["init"].unique()]
    legend_handles = [Line2D([0], [0], linewidth=1.5, **INIT_STYLE[init]) for init in inits_in_plot]
    fig.legend(
        legend_handles,
        [INIT_DISPLAY[init] for init in inits_in_plot],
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

    outpath = Path(args.outpath or f"evaluation/figure_creation/random_init_cnn_{args.metric}.png")
    summary_path = Path(args.summary_path) if args.summary_path else outpath.with_name(outpath.stem + "_summary.csv")

    results_by_init = {
        "pretrained": load_cnn_results(args.pretrained_results_dir, args.pretrained_random_json_path, args.n_bootstrap),
        "random_init": load_cnn_results(args.random_init_results_dir, args.random_init_random_json_path, args.n_bootstrap),
    }

    dataset_groups = dict(DEFAULT_LEAF_GROUPS)
    dataset_groups[RANDOM_ALIAS] = "Random Split"

    summary = build_summary(results_by_init, args.metric, dataset_groups)

    unpaired = summary[~summary["paired"]]
    if unpaired.empty:
        print(f"All {len(summary) // len(INIT_ORDER)} (dataset, train count) points have both initialisations.")
    else:
        print("WARNING: points without a counterpart (same dataset, train count and number of folds) in the other initialisation:")
        print(unpaired[["dataset_id", "train_count", "init", "n_folds"]].to_string(index=False))

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False)
    print(f"Saved: {summary_path}")

    create_random_init_figure(
        summary=summary,
        metric=args.metric,
        outpath=outpath,
        dataset_groups=dataset_groups,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()
