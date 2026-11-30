#!/usr/bin/env python
"""
Create a 3-panel composite figure for LEAF AUROC results — *boxplot* panel-a variant.

This is identical to ``figures.create_3panel_figure`` except that **panel a** draws a
grouped *boxplot* per model instead of a barplot. Each box is a real distribution obtained
by bootstrapping the raw model predictions stored in the input JSONs (reusing
``bootstrap_metric_samples`` from ``create_composite_figure``). Panels b and c are
unchanged.

Run from the repo root so the `evaluate` and `figures` packages are importable:
    python -m figures.create_3panel_figure_boxplot --help
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

# Ensure repository root is importable when running this file directly.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluate.eval_finetune_json import (  # noqa: E402
    DEFAULT_LEAF_GROUPS,
    GROUP_ORDER,
    METRIC_DISPLAY,
    MODEL_FAMILY_DISPLAY,
    VARIANT_DISPLAY,
    find_json_files,
    get_grouped_datasets,
    load_all_results,
    parse_model_info,
)
from figures.create_composite_figure import (  # noqa: E402
    bootstrap_metric_samples,
    ensure_random_json,
    plot_panel_d,
)
from figures.create_3panel_figure import (  # noqa: E402
    BRACKET_GROUP,
    MODEL_FAMILY_ORDER,
    SCENARIO_TITLE_COLORS,
    VARIANT_COLORS,
    VARIANT_ORDER,
    append_random_split_full_dataset,
    apply_broken_y_axes_pair,
    format_dataset_label,
    plot_panel_c_mlp_subplots,
    _select_train_count_rows,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Create LEAF 3-panel composite figure (boxplot panel a)")
    p.add_argument(
        "--final-leaf-dir",
        type=str,
        default="results/final_leaf",
        help="Directory containing LEAF JSON result folders",
    )
    p.add_argument(
        "--random-results-dir",
        type=str,
        default="results/GSE_RANDOM_SPLIT/GSE273033",
        help="Raw random-split finetune result directory for GSE273033",
    )
    p.add_argument(
        "--random-json-path",
        type=str,
        default="results/GSE_RANDOM_SPLIT/GSE273033/experiment_results.json",
        help="Path for extracted random-split JSON",
    )
    p.add_argument(
        "--replicate-json-path",
        type=str,
        default="results/final_leaf(jsons)/results/final_leaf/GSE273033/experiment_results.json",
        help="Replicate-split JSON path for GSE273033",
    )
    p.add_argument(
        "--cross-json-path",
        type=str,
        default="results/final_leaf(jsons)/results/final_leaf/GSE273033_2_ERP132245/experiment_results_GSE273033_to_ERP132245.json",
        help="Cross-split JSON path for GSE273033 -> ERP132245",
    )
    p.add_argument(
        "--replicate-dataset-id",
        type=str,
        default="GSE273033",
        help="Replicate scenario dataset id in the combined results table",
    )
    p.add_argument(
        "--cross-dataset-id",
        type=str,
        default="GSE273033_to_ERP132245",
        help="Cross scenario dataset id in the combined results table",
    )
    p.add_argument(
        "--metric",
        type=str,
        default="aucroc",
        choices=["accuracy", "f1_macro", "f1_weighted", "aucroc"],
        help="Metric used in all panels",
    )
    p.add_argument(
        "--outpath",
        type=str,
        default="evaluation/figure_creation/composite_leaf_3panel_aucroc_boxplot.png",
        help="Output figure path",
    )
    p.add_argument(
        "--force-random-extract",
        action="store_true",
        help="Re-extract random split JSON even if file already exists",
    )
    p.add_argument(
        "--panel-b-bootstrap",
        type=int,
        default=10,
        help="Number of bootstrap resamples per model for panel b violins",
    )
    p.add_argument(
        "--panel-a-bootstrap",
        type=int,
        default=200,
        help="Number of bootstrap resamples per model for the panel-a boxplots",
    )
    p.add_argument("--dpi", type=int, default=300, help="Figure resolution")
    return p.parse_args()


def _max_train_count_experiment(data: dict) -> dict | None:
    """Return the experiment dict at the maximum train_count in a results JSON."""
    max_train_count = None
    max_experiment = None
    for train_count_str, experiment in data.items():
        train_count = experiment.get("train_count")
        if train_count is None and isinstance(train_count_str, str) and train_count_str.isdigit():
            train_count = int(train_count_str)
        if train_count is None:
            continue
        if max_train_count is None or train_count > max_train_count:
            max_train_count = train_count
            max_experiment = experiment
    return max_experiment


def build_bootstrap_samples(
    json_files: list[str],
    metric: str,
    n_bootstrap: int,
    dataset_id_override: str | None = None,
) -> dict[tuple[str, str], np.ndarray]:
    """Bootstrap each model's raw predictions at the max train count per dataset.

    Returns a dict keyed by ``(dataset_id, full_method)`` -> bootstrap metric samples,
    where ``full_method = f"{model_family}_{variant}"`` (the same key the bar panel uses).
    """
    samples: dict[tuple[str, str], np.ndarray] = {}
    model_counter = 0

    for json_file in json_files:
        with open(json_file, "r") as f:
            data = json.load(f)

        experiment = _max_train_count_experiment(data)
        if experiment is None:
            continue

        if dataset_id_override is not None:
            dataset_id = dataset_id_override
        else:
            from evaluate.eval_finetune_json import extract_dataset_id_from_path

            dataset_id = extract_dataset_id_from_path(json_file)

        ground_truth = experiment.get("ground_truth")
        global_y_true = ground_truth.get("labels") if ground_truth else None

        for battery_name, battery_data in experiment.get("batteries", {}).items():
            predictions = battery_data.get("predictions", {})
            battery_test_labels = battery_data.get("test_labels")
            y_true = battery_test_labels if battery_test_labels is not None else global_y_true
            if y_true is None:
                continue

            for model_name, y_pred in predictions.items():
                if not y_pred:
                    continue

                model_info = parse_model_info(battery_name, model_name)
                variant = model_info.get("variant")
                model_family = model_info.get("model_family")
                if model_family is None or variant is None:
                    continue

                boot = bootstrap_metric_samples(
                    y_true=y_true,
                    y_pred=y_pred,
                    metric=metric,
                    n_bootstrap=n_bootstrap,
                    random_state=42 + model_counter,
                )
                model_counter += 1
                if boot.size == 0:
                    continue

                samples[(dataset_id, f"{model_family}_{variant}")] = boot

    return samples


def plot_specific_train_count_boxplot_on_ax(
    ax: plt.Axes,
    results_df: pd.DataFrame,
    bootstrap_samples: dict[tuple[str, str], np.ndarray],
    metric: str,
    dataset_groups: dict[str, str] | None,
    train_count: int | str = "max",
    show_xlabel: bool = True,
    show_ylabel: bool = True,
    show_title: bool = True,
    show_legend: bool = True,
    show_group_labels: bool = True,
    show_family_brackets: bool = True,
) -> set[str]:
    """Boxplot analogue of ``plot_specific_train_count_barplot_on_ax``.

    Layout (dataset ordering, family brackets, group separators/labels, legend) matches the
    barplot exactly; only the per-model draw primitive becomes a boxplot built from
    ``bootstrap_samples``.
    """
    filtered_df = _select_train_count_rows(results_df, train_count=train_count)
    if filtered_df.empty:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return set()

    all_datasets = sorted(filtered_df["dataset_id"].unique())
    dataset_perf = filtered_df.groupby("dataset_id")[metric].mean().to_dict()

    if dataset_groups:
        grouped_datasets = get_grouped_datasets(all_datasets, dataset_groups, include_empty_groups=False)
        dataset_to_group = {ds: group for ds, group in grouped_datasets}

        ordered_datasets = []
        for group in GROUP_ORDER:
            group_ds = [
                ds
                for ds, g in grouped_datasets
                if g == group and not ds.startswith("__placeholder__")
            ]
            group_ds_sorted = sorted(
                group_ds,
                key=lambda ds: dataset_perf.get(ds, -np.inf),
                reverse=True,
            )
            ordered_datasets.extend(group_ds_sorted)

        ungrouped_ds = [
            ds for ds, g in grouped_datasets if g is None and not ds.startswith("__placeholder__")
        ]
        ordered_datasets.extend(
            sorted(ungrouped_ds, key=lambda ds: dataset_perf.get(ds, -np.inf), reverse=True)
        )
        datasets = ordered_datasets
    else:
        datasets = sorted(all_datasets, key=lambda ds: dataset_perf.get(ds, -np.inf), reverse=True)
        dataset_to_group = {}

    all_methods = []
    for mf in MODEL_FAMILY_ORDER:
        for var in VARIANT_ORDER:
            method = f"{mf}_{var}"
            if method in filtered_df["full_method"].unique():
                all_methods.append(method)

    n_datasets = len(datasets)
    n_methods = len(all_methods)
    if n_methods == 0 or n_datasets == 0:
        ax.text(0.5, 0.5, "No methods", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return set()

    bar_width = 0.8 / n_methods
    x = np.arange(n_datasets)
    n_bracket_groups = 3
    gap_size = 1

    family_positions = {
        ds: {mf: [np.inf, -np.inf] for mf in MODEL_FAMILY_ORDER} for ds in datasets
    }
    dataset_max_vals = {ds: 0.0 for ds in datasets}

    for idx, method in enumerate(all_methods):
        model_family, variant = method.split("_", 1)
        color = VARIANT_COLORS.get(variant, "#666666")
        family_idx = BRACKET_GROUP.get(model_family, n_bracket_groups - 1)

        family_shift = (family_idx - (n_bracket_groups - 1) / 2) * gap_size * bar_width
        positions = x + (idx - n_methods / 2 + 0.5) * bar_width + family_shift

        for ds_idx, dataset_id in enumerate(datasets):
            pos = positions[ds_idx]
            fam_min, fam_max = family_positions[dataset_id][model_family]
            family_positions[dataset_id][model_family][0] = min(fam_min, pos)
            family_positions[dataset_id][model_family][1] = max(fam_max, pos)

            samples = bootstrap_samples.get((dataset_id, method))
            if samples is None or len(samples) == 0:
                continue

            bp = ax.boxplot(
                [samples],
                positions=[pos],
                widths=bar_width * 0.9,
                patch_artist=True,
                showfliers=False,
                manage_ticks=False,
            )
            for box in bp["boxes"]:
                box.set_facecolor(color)
                box.set_edgecolor("black")
                box.set_linewidth(0.5)
                box.set_alpha(0.85)
            for whisker in bp["whiskers"]:
                whisker.set_color("black")
                whisker.set_linewidth(0.5)
            for cap in bp["caps"]:
                cap.set_color("black")
                cap.set_linewidth(0.5)
            for median in bp["medians"]:
                median.set_color("black")
                median.set_linewidth(0.8)

            dataset_max_vals[dataset_id] = max(dataset_max_vals[dataset_id], float(np.max(samples)))

    if dataset_groups and dataset_to_group:
        current_group = None
        group_starts = []
        group_ends = []
        group_names = []

        for i, ds in enumerate(datasets):
            group = dataset_to_group.get(ds)
            if group != current_group:
                if current_group is not None:
                    group_ends.append(i - 1)
                group_starts.append(i)
                group_names.append(group)
                current_group = group
        group_ends.append(len(datasets) - 1)

        for i in range(1, len(group_starts)):
            sep_x = (group_starts[i] + group_ends[i - 1]) / 2
            ax.axvline(x=sep_x, color="gray", linestyle="--", linewidth=1, alpha=0.5)

        if show_group_labels:
            for start, end, name in zip(group_starts, group_ends, group_names):
                if not name:
                    continue
                mid_x = (start + end) / 2
                ax.text(
                    mid_x,
                    0.94,
                    name,
                    ha="center",
                    va="bottom",
                    fontsize=10,
                    fontweight="bold",
                    color=SCENARIO_TITLE_COLORS.get(name, "#666666"),
                    transform=ax.get_xaxis_transform(),
                )

    for ds in datasets:
        mlp_pos = family_positions[ds]["mlp"]
        scbert_pos = family_positions[ds]["scbert"]
        if np.isfinite(scbert_pos[0]):
            mlp_pos[0] = min(mlp_pos[0], scbert_pos[0])
            mlp_pos[1] = max(mlp_pos[1], scbert_pos[1])

    if show_family_brackets:
        for dataset_id in datasets:
            base_y = dataset_max_vals.get(dataset_id, 0.0) + 0.02
            bracket_height = 0.02
            for model_family in ["logreg", "xgboost", "mlp"]:
                fam_min, fam_max = family_positions[dataset_id][model_family]
                if not np.isfinite(fam_min) or not np.isfinite(fam_max):
                    continue
                left = fam_min - bar_width * 0.2
                right = fam_max + bar_width * 0.2
                top = base_y + bracket_height

                ax.plot([left, left], [base_y, top], color="black", linewidth=1.0)
                ax.plot([left, right], [top, top], color="black", linewidth=1.0)
                ax.plot([right, right], [base_y, top], color="black", linewidth=1.0)

                ax.text(
                    (left + right) / 2,
                    top + 0.005,
                    MODEL_FAMILY_DISPLAY.get(model_family, model_family.upper()),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold",
                )

    ax.set_xticks(x)
    ax.set_xticklabels([format_dataset_label(ds) for ds in datasets], ha="center", fontsize=9)
    if show_ylabel:
        ax.set_ylabel(METRIC_DISPLAY.get(metric, metric), fontsize=11)
    else:
        ax.set_ylabel("")
    if show_xlabel:
        ax.set_xlabel("Dataset", fontsize=11)
    else:
        ax.set_xlabel("")
    ax.set_ylim(0, 1.07)
    ax.set_xlim(-0.5, n_datasets - 0.5)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.axhline(y=1.0, color="gray", linestyle=":", linewidth=1, alpha=0.5)

    variants_in_plot = [v for v in VARIANT_ORDER if v in filtered_df["variant"].unique()]
    legend_handles = [
        Patch(
            facecolor=VARIANT_COLORS.get(v, "#666666"),
            edgecolor="black",
            label=VARIANT_DISPLAY.get(v, v),
        )
        for v in variants_in_plot
    ]
    if show_legend:
        ax.legend(
            handles=legend_handles,
            title="Representation variants",
            fontsize=9,
            title_fontsize=10,
            loc="upper left",
            bbox_to_anchor=(0.865, 0.90),
            ncol=2,
            framealpha=0.9,
        )

    if show_title:
        ax.set_title(f"Leaf perturbation prediction tasks overview", fontsize=14)
    else:
        ax.set_title("")

    return set(variants_in_plot)


def main() -> None:
    args = parse_args()

    final_leaf_dir = Path(args.final_leaf_dir)
    random_results_dir = Path(args.random_results_dir)
    random_json_path = Path(args.random_json_path)
    replicate_json_path = Path(args.replicate_json_path)
    cross_json_path = Path(args.cross_json_path)
    outpath = Path(args.outpath)
    outpath.parent.mkdir(parents=True, exist_ok=True)

    random_json_path = ensure_random_json(
        random_results_dir,
        random_json_path,
        force=args.force_random_extract,
    )

    leaf_json_files = find_json_files(str(final_leaf_dir))
    if not leaf_json_files:
        raise FileNotFoundError(f"No experiment_results*.json files under {final_leaf_dir}")

    results_df = load_all_results(leaf_json_files, hide_pca=False)
    if results_df.empty:
        raise RuntimeError("No valid rows loaded from final_leaf JSON files")

    random_alias = "GSE273033_random"
    results_df = append_random_split_full_dataset(
        results_df=results_df,
        random_json_path=random_json_path,
        alias_dataset_id=random_alias,
    )

    dataset_groups = dict(DEFAULT_LEAF_GROUPS)
    dataset_groups[random_alias] = "Random Split"

    # Bootstrap raw predictions for the panel-a boxplots (final_leaf + random alias).
    bootstrap_samples = build_bootstrap_samples(
        leaf_json_files,
        metric=args.metric,
        n_bootstrap=args.panel_a_bootstrap,
    )
    if random_json_path.exists():
        bootstrap_samples.update(
            build_bootstrap_samples(
                [str(random_json_path)],
                metric=args.metric,
                n_bootstrap=args.panel_a_bootstrap,
                dataset_id_override=random_alias,
            )
        )

    fig = plt.figure(figsize=(18, 10), constrained_layout=False)
    grid = fig.add_gridspec(2, 3, height_ratios=[1.25, 1.0], hspace=0.28, wspace=0.2)

    panel_a_grid = grid[0, :].subgridspec(2, 1, height_ratios=[6, 1], hspace=0.04)
    ax_a_top = fig.add_subplot(panel_a_grid[0, 0])
    ax_a_bottom = fig.add_subplot(panel_a_grid[1, 0], sharex=ax_a_top)

    panel_b_grid = grid[1, 0].subgridspec(2, 1, height_ratios=[6, 1], hspace=0.04)
    ax_b_top = fig.add_subplot(panel_b_grid[0, 0])
    ax_b_bottom = fig.add_subplot(panel_b_grid[1, 0], sharex=ax_b_top)

    panel_c_grid = grid[1, 1:].subgridspec(1, 3, wspace=0.15)
    ax_c_top_list = []
    ax_c_bottom_list = []
    for i in range(3):
        c_pair_grid = panel_c_grid[0, i].subgridspec(2, 1, height_ratios=[6, 1], hspace=0.04)
        ax_c_top = fig.add_subplot(c_pair_grid[0, 0])
        ax_c_bottom = fig.add_subplot(c_pair_grid[1, 0], sharex=ax_c_top)
        ax_c_top_list.append(ax_c_top)
        ax_c_bottom_list.append(ax_c_bottom)

    plot_specific_train_count_boxplot_on_ax(
        ax=ax_a_top,
        results_df=results_df,
        bootstrap_samples=bootstrap_samples,
        metric=args.metric,
        dataset_groups=dataset_groups,
        train_count="max",
        show_xlabel=False,
        show_ylabel=True,
        show_title=True,
        show_legend=True,
        show_group_labels=True,
        show_family_brackets=True,
    )
    plot_specific_train_count_boxplot_on_ax(
        ax=ax_a_bottom,
        results_df=results_df,
        bootstrap_samples=bootstrap_samples,
        metric=args.metric,
        dataset_groups=dataset_groups,
        train_count="max",
        show_xlabel=True,
        show_ylabel=False,
        show_title=False,
        show_legend=False,
        show_group_labels=False,
        show_family_brackets=False,
    )

    stats_df = plot_panel_d(
        ax_b_top,
        random_json=random_json_path,
        replicate_json=replicate_json_path,
        cross_json=cross_json_path,
        metric=args.metric,
        n_bootstrap=args.panel_b_bootstrap,
    )
    _ = plot_panel_d(
        ax_b_bottom,
        random_json=random_json_path,
        replicate_json=replicate_json_path,
        cross_json=cross_json_path,
        metric=args.metric,
        n_bootstrap=args.panel_b_bootstrap,
    )
    panel_b_title = ax_b_top.get_title()
    ax_b_top.set_title("")
    ax_b_top.set_xlabel("")
    ax_b_bottom.set_title("")
    ax_b_bottom.set_ylabel("")
    b_bottom_legend = ax_b_bottom.get_legend()
    if b_bottom_legend is not None:
        b_bottom_legend.remove()

    plot_panel_c_mlp_subplots(
        axes=ax_c_top_list,
        results_df=results_df,
        metric=args.metric,
        scenario_dataset_ids=[
            random_alias,
            args.replicate_dataset_id,
            args.cross_dataset_id,
        ],
        scenario_labels=["Random Split", "Replicate Split", "Cross Experiment Split"],
        show_subplot_titles=True,
        show_xlabel=False,
        show_ylabel_first=True,
        show_legend=False,
    )
    _ = plot_panel_c_mlp_subplots(
        axes=ax_c_bottom_list,
        results_df=results_df,
        metric=args.metric,
        scenario_dataset_ids=[
            random_alias,
            args.replicate_dataset_id,
            args.cross_dataset_id,
        ],
        scenario_labels=["Random Split", "Replicate Split", "Cross Experiment Split"],
        show_subplot_titles=False,
        show_xlabel=True,
        show_ylabel_first=False,
        show_legend=True,
    )

    apply_broken_y_axes_pair(ax_a_top, ax_a_bottom, low_max=0.05, high_min=0.4, break_size=0.004)
    apply_broken_y_axes_pair(ax_b_top, ax_b_bottom, low_max=0.05, high_min=0.4)
    for ax_top, ax_bottom in zip(ax_c_top_list, ax_c_bottom_list):
        apply_broken_y_axes_pair(ax_top, ax_bottom, low_max=0.05, high_min=0.4)

    for ax in ax_c_top_list[1:]:
        ax.tick_params(axis="y", labelleft=False)
    for ax in ax_c_bottom_list[1:]:
        ax.tick_params(axis="y", labelleft=False)

    fig.subplots_adjust(left=0.06, right=0.9, bottom=0.08, top=0.95)

    a_bbox = ax_a_top.get_position()
    b_bbox = ax_b_top.get_position()
    c_bbox_left = ax_c_top_list[0].get_position()
    c_bbox_right = ax_c_top_list[2].get_position()
    b_title_x = (b_bbox.x0 + b_bbox.x1) / 2
    c_title_x = (c_bbox_left.x0 + c_bbox_right.x1) / 2

    lower_title_y = max(b_bbox.y1, c_bbox_left.y1, c_bbox_right.y1) + 0.008
    fig.text(
        b_title_x,
        lower_title_y,
        panel_b_title,
        ha="center",
        va="bottom",
        fontsize=14,
    )

    fig.text(
        c_title_x,
        lower_title_y,
        "Training sample performance across experimental scenarios for GSE273033",
        ha="center",
        va="bottom",
        fontsize=14,
    )

    tag_x_offset = 0.025
    tag_y_offset = 0.008
    panel_tag_specs = [
        ("a", a_bbox.x0 - tag_x_offset, a_bbox.y1 + tag_y_offset),
        ("b", b_bbox.x0 - tag_x_offset, b_bbox.y1 + tag_y_offset),
        ("c", c_bbox_left.x0 - tag_x_offset, c_bbox_left.y1 + tag_y_offset),
    ]
    for label, x_pos, y_pos in panel_tag_specs:
        fig.text(
            x_pos,
            y_pos,
            label,
            fontsize=18,
            fontweight="bold",
            va="bottom",
            ha="left",
        )

    fig.savefig(outpath, dpi=args.dpi, bbox_inches="tight")
    fig.savefig(outpath.with_suffix(".svg"), dpi=args.dpi, format="svg", bbox_inches="tight")
    plt.close(fig)

    stats_path = outpath.with_name(outpath.stem + "_panel_b_stats.csv")
    stats_df.>to_csv(stats_path, index=False)

    print(f"Saved composite figure: {outpath.resolve()}")
    print(f"Saved panel-b stats: {stats_path.resolve()}")


if __name__ == "__main__":
    main()
