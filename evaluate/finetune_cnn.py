"""CNN + MLP head only: the scBERT-style fine-tuning step of `evaluate.finetune`, without
the raw / CLS / per-gene / weighted-mean classifier batteries.

Mirrors `evaluate.finetune` so that, for the same dataset, seed and split arguments, the
train / validation / test cells are the ones of the full pipeline:
    - same seeding and same order of the calls that draw from the NumPy RNG before the split
      (checkpoint loading, then class balancing);
    - same split functions (imported from `evaluate.finetune`), same test-set capping;
    - same fine-tuning and evaluation calls, same output layout
      (`<results_dir>/<n>_samples/scbert_classifier/`), so `evaluate.extract_results` and the
      figure helpers read the results unchanged.
No embeddings are generated (the CNN + MLP head takes the binned expression directly), so
there is no `cache/` requirement.

Same arguments as `evaluate.finetune`, minus `--do_grid_search_cv`, plus:
    --reference_json  an `experiment_results*.json` of a full-pipeline run of the same dataset
                      and split. The run stops before training unless its train count exists
                      in that file and its test labels are identical, in order, to the ones
                      stored there.
    --dry_run         build the split, run the `--reference_json` check and exit (no training,
                      nothing written; needs no GPU).
    --embedding_model scAra (default) or scPlantLLM. With scPlantLLM, `--ckpt_path` is the
                      released scPlantLLM checkpoint (model/baselines/setup_scplantllm.sh) and the
                      dataset paths are its input matrices (data/scAra_Leaf/test/scplantllm). The
                      NumPy draws that precede the split are repeated, so the cells are those of
                      the scAra run with the same arguments; the split fingerprint printed by
                      every run (and by `--dry_run`) is the same for both models.

Usage (run from repo root):
    python -m evaluate.finetune_cnn --ckpt_path … --dataset_path … --dataset_id … \
        --split_strategy {random,replicate} --tissue {Root,Leaf} --train_count … --results_dir …
"""

import os
import argparse
import torch
import numpy as np
import pandas as pd
import time
import logging
import json
import hashlib

from sklearn.model_selection import train_test_split
from model.performer.performer import PerformerLM, filter_gene2vec_weight, read_gene_list
from evaluate.utils import train_scbert_classifier, evaluate_scbert
from evaluate.finetune import (
    get_balanced_indices, split_data, split_data_replicate,
    upload_to_mlflow, init_experiment_run,
)

import scanpy as sc


def load_data_dict(datapath, dataset_id, gene_list, mode='', expression_fn=None):
    """`expression_fn(adata)` builds the model input of a backbone from model/baselines (a cells x
    genes DataFrame); by default the expression is aligned to `gene_list`, as for scAraFM."""
    print(f"Loading data for {datapath}...")
    adata = sc.read_h5ad(datapath)

    if expression_fn is not None:
        raw_expression = expression_fn(adata)
    else:
        raw_expression = pd.DataFrame(adata.X.toarray(), index=adata.obs_names, columns=adata.var_names)
        # Align to gene_list to ensure consistency with the model vocabulary
        raw_expression = raw_expression.reindex(columns=gene_list, fill_value=0)
    metadata = adata.obs

    if 'Genotype' in adata.obs.columns:
        string_labels = adata.obs['Condition'].astype(str) + ' - ' + adata.obs['Genotype'].astype(str)
    else:
        string_labels = adata.obs['Condition'].astype(str)
    print(pd.Series(string_labels.unique(), name="Classes").to_frame())
    labels = pd.get_dummies(string_labels).astype(int).values.argmax(axis=1)

    data_dict = {
        f'{mode}_raw': raw_expression,
        f'{mode}_metadata': metadata,
        f'{mode}_labels': labels
    }

    print(f"Loaded data for dataset {dataset_id} with {len(data_dict[f'{mode}_raw'])} samples and {len(np.unique(data_dict[f'{mode}_labels']))} classes.")

    return data_dict


def check_reference_test_labels(reference_json, train_count, y_test):
    """Stop unless this run is matched to a full-pipeline run stored in ``reference_json``.

    The reference must contain the same train count, and ``y_test`` must equal, in order, test
    labels stored there. The test set of a dataset and split does not depend on the train
    count, so the labels of every train count in the file are accepted (older runs stored the
    labels of some train counts in shuffled order).
    """
    with open(reference_json, 'r') as f:
        reference = json.load(f)

    if str(train_count) not in reference:
        raise RuntimeError(
            f"train_count={train_count} is not in {reference_json} (has: {sorted(reference, key=int)}). "
            "The train split is not matched to the reference run."
        )

    stored = [
        battery['test_labels']
        for experiment in reference.values()
        for battery in experiment.get('batteries', {}).values()
        if battery.get('test_labels') is not None
    ]
    if not any(np.array_equal(labels, y_test) for labels in stored):
        raise RuntimeError(
            f"Test labels ({len(y_test)} cells) differ from every test-label set stored in {reference_json}. "
            "The test split is not matched to the reference run."
        )
    print(f"Matched to {reference_json}: train_count={train_count} present, test labels identical ({len(y_test)} cells).")


def split_fingerprint(train_cells, val_cells, test_cells):
    """Short hash of the cell names of each split, in order."""
    def digest(cells):
        return hashlib.sha256("\n".join(map(str, cells)).encode()).hexdigest()[:16]
    return f"train={digest(train_cells)} ({len(train_cells)}) val={digest(val_cells)} ({len(val_cells)}) test={digest(test_cells)} ({len(test_cells)})"


def run_pipeline(scbert_model, dataset_path, dataset_id, data_dict, results_dir, batch_size = 16, parent_run=None, device="cuda",
                 lr_frozen=1e-3, lr_finetune_head=1e-3, lr_finetune_all=1e-4, lr_full=1e-4, train_count=None, seed=42, is_all=False,
                 split_strategy='random', test_replicate=None, reference_json=None, dry_run=False):

    pipeline_start_time = time.time()

    has_separate_test_set = 'test_raw' in data_dict

    # Unpack training data from the data_dict
    X_raw_full_train = data_dict['train_raw']
    y_full_train = data_dict['train_labels']
    metadata_full_train = data_dict['train_metadata']

    # Balance training data to get indices for sampling
    try:
        balanced_indices = get_balanced_indices(y_full_train, seed=seed)
        print("Balanced training data.")
    except Exception as e:
        print(f"Couldn't balance classes due to: {e}. Proceeding without balancing.")
        balanced_indices = np.arange(len(y_full_train))

    y_balanced = y_full_train[balanced_indices]
    metadata_balanced = metadata_full_train.iloc[balanced_indices]
    indices_for_split = np.arange(len(y_balanced))

    if has_separate_test_set:
        print("Using provided test dataset for evaluation.")
        # Use the full balanced training data for train/val split
        X_pool, y_pool = indices_for_split[:, None], y_balanced

        # Sanity check for train/val split
        n_pool = len(X_pool)
        val_count = 0.1
        if is_all:
            train_count = 0.9
        else:
            need = train_count + val_count* n_pool
            if need > n_pool:
                raise ValueError(
                    f"Need {need} rows for train+val but only {n_pool} remain after test split."
                )

        train_idx_b, val_idx_b, y_train, y_val = train_test_split(
            X_pool, y_pool,
            train_size=train_count,
            test_size=val_count,
            stratify=y_pool,
            random_state=seed,
        )

        # Unpack the separate test data
        X_test_raw = data_dict['test_raw']
        y_test = data_dict['test_labels']
        test_metadata_raw = data_dict['test_metadata']

        # Cap test set size to the minimum condition count, stratified
        capped_indices = []
        original_indices = np.arange(len(y_test))

        # Determine the minimum count among all conditions
        condition_counts = test_metadata_raw['Condition'].value_counts()
        min_count = condition_counts.min()
        if min_count > 1000: min_count = 1000
        print(f"Capping all test conditions to {min_count}.")

        for condition in test_metadata_raw['Condition'].unique():
            condition_mask = (test_metadata_raw['Condition'] == condition).values
            condition_indices = original_indices[condition_mask]

            if len(condition_indices) > min_count:
                print(f"Condition '{condition}' has {len(condition_indices)} samples. Capping to {min_count}.")
                capped_cond_indices, _ = train_test_split(
                    condition_indices,
                    train_size=min_count,
                    stratify=y_test[condition_indices],
                    random_state=seed
                )
                capped_indices.extend(capped_cond_indices)
            else:
                print(f"Condition '{condition}' has {len(condition_indices)} samples. No capping needed.")
                capped_indices.extend(condition_indices)

        capped_indices = np.sort(np.array(capped_indices))

        # Apply capping
        X_test_raw = X_test_raw.iloc[capped_indices]
        y_test = y_test[capped_indices]
        test_metadata_raw = test_metadata_raw.iloc[capped_indices]

        print(f"Train/Val/Test sizes: {len(train_idx_b)}/{len(val_idx_b)}/{len(y_test)}")

        # Map train/val indices back to original training data indices
        original_train_locs = balanced_indices[train_idx_b.flatten()]
        original_val_locs = balanced_indices[val_idx_b.flatten()]

        # Create train/val data splits
        X_train_raw, X_val_raw = X_raw_full_train.iloc[original_train_locs], X_raw_full_train.iloc[original_val_locs]

    else:
        print(f"No separate test set provided. Splitting training data with strategy='{split_strategy}'.")
        if split_strategy == 'replicate':
            if 'Repeat' not in metadata_balanced.columns:
                raise ValueError("split_strategy='replicate' requires a 'Repeat' column in dataset metadata.")
            train_idx_b, val_idx_b, test_idx_b, y_train, y_val, y_test = split_data_replicate(
                X=indices_for_split[:, None], y=y_balanced, metadata=metadata_balanced,
                train_count=train_count, seed=seed, is_all=is_all, test_replicate=test_replicate,
            )
        else:
            train_idx_b, val_idx_b, test_idx_b, y_train, y_val, y_test = split_data(
                X=indices_for_split[:, None], y=y_balanced,
                train_count=train_count, seed=seed, is_all=is_all,
            )

        # Map back to original indices
        original_train_locs = balanced_indices[train_idx_b.flatten()]
        original_val_locs = balanced_indices[val_idx_b.flatten()]
        original_test_locs = balanced_indices[test_idx_b.flatten()]

        X_train_raw, X_val_raw, X_test_raw = X_raw_full_train.iloc[original_train_locs], X_raw_full_train.iloc[original_val_locs], X_raw_full_train.iloc[original_test_locs]
        test_metadata_raw = metadata_full_train.iloc[original_test_locs]

    # Setup logging and save dir
    if is_all:
        train_count = len(X_train_raw)

    print(f"Split fingerprint: {split_fingerprint(X_train_raw.index, X_val_raw.index, X_test_raw.index)}")
    if reference_json:
        check_reference_test_labels(reference_json, train_count, y_test)
    if dry_run:
        print(f"Dry run: split built for train_count={train_count}, stopping before training.")
        return

    save_dir = os.path.join(results_dir, f'{train_count}_samples')
    os.makedirs(save_dir, exist_ok=True)

    log_file = os.path.join(save_dir, f'timing_log_{dataset_id}_{train_count}.log')
    logger = logging.getLogger(f'PipelineLogger_{dataset_id}_{train_count}')
    logger.setLevel(logging.INFO)
    if not logger.handlers: # prevent duplicate logs if function is called multiple times
        fh = logging.FileHandler(log_file)
        fh.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
        logger.addHandler(fh)
        ch = logging.StreamHandler()
        ch.setFormatter(logging.Formatter('%(message)s'))
        logger.addHandler(ch)

    # scBERT finetuning
    start_time = time.time()
    logger.info("Starting scBERT finetuning...")

    scbert_classifier = train_scbert_classifier(
        scbert_model,
        X_train_raw, y_train,
        X_val_raw, y_val,
        ckpt_dir=os.path.join(save_dir, 'scbert_classifier'),
        device=device,
        lr=lr_finetune_head,
        batch_size=batch_size,
        random_state=seed
    )

    y_pred_scbert, y_proba_scbert, y_true_scbert = evaluate_scbert(
        scbert_classifier,
        X_test_raw, y_test,
        metadata=test_metadata_raw,
        device=device
    )

    params_scbert = {
        "strategy": 'scbert_finetune',
        "dataset_path": dataset_path,
        "train_count": train_count,
        "lr_frozen": lr_frozen,
        "lr_finetune_head": lr_finetune_head,
        "lr_finetune_all": lr_finetune_all,
        "lr_full": lr_full
    }

    #save scBERT predictions
    scbert_predictions_path = os.path.join(save_dir, "scbert_classifier", "scbert_predictions.json")
    os.makedirs(os.path.dirname(scbert_predictions_path), exist_ok=True)
    with open(scbert_predictions_path, 'w') as f:
        json.dump({
            "y_pred": y_pred_scbert.tolist(),
            "y_proba": y_proba_scbert.tolist(),
            "y_true": y_true_scbert.tolist()
        }, f)

    upload_to_mlflow(y_pred_scbert, y_proba_scbert, y_true_scbert, run_name=f"{dataset_id}_scbert_finetune", parent_run_id=parent_run, params=params_scbert)

    end_time = time.time()
    logger.info(f"scBERT finetuning took {end_time - start_time:.2f} seconds.")

    pipeline_end_time = time.time()
    logger.info(f"Total pipeline execution time: {pipeline_end_time - pipeline_start_time:.2f} seconds.")


### CLI
if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", required=True)
    parser.add_argument("--test_dataset_path", default=None)
    parser.add_argument("--dataset_id", required=True)
    parser.add_argument("--test_dataset_id", default=None)
    parser.add_argument("--results_dir", type=str, required=True, help="Directory to save trained models.")
    parser.add_argument("--ckpt_path", required=True, help="Path to the PerformerLM checkpoint (.pth) to finetune from (pretrained, or the untrained one saved by `model.train --init_only`).")
    parser.add_argument("--split_strategy", choices=["random", "replicate"], default="random",
                        help="How to build the train/val/test split when no separate test set is provided. "
                             "'replicate' requires a 'Repeat' column in the h5ad obs metadata.")
    parser.add_argument("--test_replicate", type=str, default=None,
                        help="With --split_strategy replicate: id (value of the 'Repeat' column) of the replicate held out "
                             "as test; the other replicates form the train/val pool. Defaults to the first replicate.")
    parser.add_argument("--model_style", required=True, help = "What base model is used for finetuning (just for exp name).")
    parser.add_argument("--n_genes", type = int, default = 4000)
    parser.add_argument("--lr_frozen", type=float, default=1e-3)
    parser.add_argument("--lr_finetune_head", type=float, default=1e-3)
    parser.add_argument("--lr_finetune_all", type=float, default=1e-4)
    parser.add_argument("--lr_full", type=float, default=1e-4)
    parser.add_argument("--train_count", type=str, default=None, help="Amount of samples to use for train (an integer, or ALL)")
    parser.add_argument("--gene_csv", type=str, required=True, help="Path to genes used by the model.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--tissue", choices=["Root", "Leaf"], default="Root", help="Tissue type (kept for parity with evaluate.finetune).")
    parser.add_argument("--reference_json", type=str, default=None,
                        help="experiment_results*.json of a full-pipeline (evaluate.finetune) run of the same dataset and split. "
                             "The run stops before training unless its train count and test labels match that file.")
    parser.add_argument("--dry_run", action='store_true', help="Build the split, run the --reference_json check and exit without training.")
    parser.add_argument("--embedding_model", choices=["scAra", "scPlantLLM"], default="scAra",
                        help="Backbone that is fine-tuned. scPlantLLM: --ckpt_path is the released scPlantLLM checkpoint and "
                             "the dataset paths are its input matrices (data/scAra_Leaf/test/scplantllm).")
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # --- Load Model ---
    print("Loading model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert os.path.exists(args.ckpt_path), f"--ckpt_path does not exist: {args.ckpt_path}"
    gene_list = list(pd.read_csv(args.gene_csv)['gene_name'])
    n_genes = len(gene_list)
    expression_fn = None
    if args.embedding_model == "scAra":
        # Also draws from the NumPy RNG (random vectors for genes without a gene2vec embedding), as in evaluate.finetune.
        model = PerformerLM.from_checkpoint(args.ckpt_path, n_genes, gene_csv=args.gene_csv, device=device)
    else:
        from model.baselines import scplantllm
        # The same NumPy draws as PerformerLM.from_checkpoint, so that class balancing picks the cells of the scAra runs.
        filter_gene2vec_weight('model/gene2vec/gene2vec_80.txt', read_gene_list(args.gene_csv), dim=200)
        # The split does not depend on the backbone: a dry run does not build it.
        model = None if args.dry_run else scplantllm.load_scplantllm_classifier(args.ckpt_path, gene_list, device=device)
        expression_fn = scplantllm.binned_frame  # bins per dataset, over all its cells, as upstream
    if model is not None:
        model.eval()
        print(f"Loaded model from {args.ckpt_path}")

    data = load_data_dict(args.dataset_path, args.dataset_id, gene_list, 'train', expression_fn=expression_fn)

    if args.test_dataset_path is not None:
        print(f"Loading test dataset from {args.test_dataset_path}")
        test_data = load_data_dict(args.test_dataset_path, args.test_dataset_id, gene_list, 'test', expression_fn=expression_fn)
        data.update(test_data)  # merge train and test data dicts

    exp_name = f"{args.model_style}"
    run_name = f"cross_{args.dataset_id}_supervised_finetuning_pipeline"

    if args.train_count == 'ALL':
        is_all = True
        train_count = 0.9  # will be interpreted as fraction inside the split function
    else:
        is_all = False
        train_count = int(args.train_count)

    def run(parent_id):
        try:
            run_pipeline(
                scbert_model=model,
                dataset_path=args.dataset_path,
                dataset_id=args.test_dataset_id or args.dataset_id,
                data_dict=data,
                parent_run=parent_id,
                device=device,
                lr_frozen=args.lr_frozen,
                lr_finetune_head=args.lr_finetune_head,
                lr_finetune_all=args.lr_finetune_all,
                lr_full=args.lr_full,
                train_count=train_count,
                seed=int(args.seed),
                is_all=is_all,
                results_dir=args.results_dir,
                split_strategy=args.split_strategy,
                test_replicate=args.test_replicate,
                reference_json=args.reference_json,
                dry_run=args.dry_run,
            )
        except ValueError as e:
            if "remain after test split" in str(e):
                print(f"Skipping finetuning job (train_count={args.train_count}): {e}")
            else:
                raise

    if args.dry_run:
        run(None)  # no MLflow run for a dry run
    else:
        with init_experiment_run(exp_name, run_name,
                                tags={"dataset": args.dataset_id}) as parent_id:
            run(parent_id)
