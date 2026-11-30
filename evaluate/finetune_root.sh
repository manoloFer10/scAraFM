#!/bin/bash
# Run from repo root: `bash evaluate/finetune_root.sh`
set -euo pipefail
cd "$(dirname "$0")/.."

GENE_NUM="4397"
GENE_CSV="data/scAraFM_Root/consensus_hvg.csv"
CKPT_PATH="model/weights/scAraFM_root/artifacts/checkpoints/best_model_32.pth"
DATA_DIR="data/scAraFM_Root/test/subset_h5ad"

export CUDA_VISIBLE_DEVICES=0

# ============ RANDOM SPLIT ============

TRAIN_IDS="GSE235495 SRP148288 SRP166333 SRP169576 SRP285817"
for TRAIN_DATASET_ID in $TRAIN_IDS
do
    TRAIN_DATASET_PATH="${DATA_DIR}/${TRAIN_DATASET_ID}_subset.h5ad"
    echo "Fine-tuning ROOT model on dataset $TRAIN_DATASET_ID (random split)"
    for COUNT in 1000 5000 10000 ALL  # counts that do not fit in a dataset are skipped by evaluate.finetune
    do
        echo "... with train_count=$COUNT"
        python -m evaluate.finetune \
            --dataset_path $TRAIN_DATASET_PATH \
            --dataset_id $TRAIN_DATASET_ID \
            --ckpt_path $CKPT_PATH \
            --split_strategy random \
            --lr_frozen 1e-3 \
            --lr_finetune_head 1e-4 \
            --lr_finetune_all 1e-5 \
            --lr_full 1e-4 \
            --model_style Root_$TRAIN_DATASET_ID \
            --train_count $COUNT \
            --n_genes $GENE_NUM \
            --gene_csv $GENE_CSV \
            --tissue Root \
            --seed 42 \
            --do_grid_search_cv \
            --results_dir "results/root/$TRAIN_DATASET_ID"
    done
done

# ============ REPLICATE SPLIT (leave-one-replicate-out) ============
# Datasets with a 'Repeat' column in obs; selected via --split_strategy replicate.
# One run per replicate id: that replicate is held out as test (--test_replicate) and
# the remaining replicates form the train/val pool.

TRAIN_IDS="GSE235495"
for TRAIN_DATASET_ID in $TRAIN_IDS
do
    TRAIN_DATASET_PATH="${DATA_DIR}/${TRAIN_DATASET_ID}_subset.h5ad"
    REPLICATES=$(python -c "import sys, anndata; print(' '.join(sorted(anndata.read_h5ad(sys.argv[1], backed='r').obs['Repeat'].astype(str).unique())))" "$TRAIN_DATASET_PATH")
    N_REPLICATES=$(echo $REPLICATES | wc -w)
    echo "Dataset $TRAIN_DATASET_ID has $N_REPLICATES replicates: $REPLICATES"
    for TEST_REPLICATE in $REPLICATES
    do
        echo "Fine-tuning ROOT model on dataset $TRAIN_DATASET_ID (replicate split, test replicate $TEST_REPLICATE)"
        for COUNT in 1000 5000 ALL  # 10000 does not fit in every fold
        do
            echo "... with train_count=$COUNT"
            python -m evaluate.finetune \
                --dataset_path $TRAIN_DATASET_PATH \
                --dataset_id $TRAIN_DATASET_ID \
                --ckpt_path $CKPT_PATH \
                --split_strategy replicate \
                --test_replicate $TEST_REPLICATE \
                --lr_frozen 1e-3 \
                --lr_finetune_head 1e-4 \
                --lr_finetune_all 1e-5 \
                --lr_full 1e-4 \
                --model_style Root_${TRAIN_DATASET_ID}_replicate \
                --train_count $COUNT \
                --n_genes $GENE_NUM \
                --gene_csv $GENE_CSV \
                --tissue Root \
                --seed 42 \
                --do_grid_search_cv \
                --results_dir "results/root_replicate/${TRAIN_DATASET_ID}_replicate/test_${TEST_REPLICATE}"
        done
    done
done

# ============ EXTRACT JSON RESULTS ============
# Consolidate into results/final_root/<dataset_id>/experiment_results.json, the layout
# read by the root figure scripts (create_root_heatmap / create_subplot_matrix_figure).
# DEFAULT_LEAF_GROUPS maps the 4 SRP datasets -> Random Split and GSE235495 -> Replicate
# Split, so GSE235495's Replicate run is the one carried into the figures (its random run
# under results/root/GSE235495 is not consumed).

mkdir -p results/final_root

# Random splits -> Random Split group
for TRAIN_DATASET_ID in SRP148288 SRP166333 SRP169576 SRP285817; do
    python -m evaluate.extract_results \
        --results_dir "results/root/$TRAIN_DATASET_ID" \
        --output_path "results/final_root/$TRAIN_DATASET_ID/experiment_results.json"
done

# Replicate split for GSE235495: one JSON per held-out replicate, all with dataset_id
# "GSE235495" (parsed from the filename) -> Replicate Split group. The figure scripts
# average the folds (evaluate.eval_finetune_json.load_all_results).
for FOLD_DIR in results/root_replicate/GSE235495_replicate/test_*; do
    python -m evaluate.extract_results \
        --results_dir "$FOLD_DIR" \
        --output_path "results/final_root/GSE235495/$(basename "$FOLD_DIR")/experiment_results_GSE235495.json"
done
