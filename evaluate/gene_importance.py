"""
Gene-level relevance of the PCA classifiers of a per-gene battery, and the most / least
relevant gene sets.

The PCA_k classifiers of `battery_embeddings_per_gene.joblib` (evaluate.utils.ModelBattery,
mode 'per_gene') are fit on a (cells, genes * k) matrix in which gene g occupies the k
consecutive columns g*k .. g*k + k-1 (evaluate.utils.train_model_with_dimensionality_reduction),
genes in the order of the gene CSV. Relevance of a feature:

    logistic regression   |coefficient| (mean over classes if there are more than two)
    XGBoost               total_gain (0 for a feature that no tree splits on)

Relevance of a gene = sum over its k features.

Usage (from the repo root):
    python -m evaluate.gene_importance \
        --battery_path <run>/<N>_samples/battery_embeddings_per_gene.joblib \
        --gene_csv data/scAra_Leaf/pretrain/subset/consensus_hvg.csv \
        --output_dir <out>

Writes to <out>:
    gene_relevance.csv      one row per gene, one column per model
    gene_sets.csv           model, gene_set (top / bottom), rank, gene_name, relevance
    gene_sets_summary.csv   per model and gene set: cutoff relevance and ties at the cutoff
"""

import argparse
import io
import os
import re
import sys
import types

import joblib
import numpy as np
import pandas as pd

MODEL_PATTERN = re.compile(r"^PCA_(\d+)_(logreg|xgboost)$")


def load_battery(battery_path):
    """
    joblib.load of a ModelBattery, on CPU.
    - Batteries pickled before the package was renamed reference `finetune.utils`, which is
      aliased to `evaluate.utils`.
    - The MLP classifiers of a battery were pickled on the GPU and would be restored there;
      their tensors are mapped to the CPU instead, so no GPU (memory) is needed.
    """
    import torch
    import evaluate.utils as utils

    if "finetune.utils" not in sys.modules:
        pkg = types.ModuleType("finetune")
        pkg.__path__ = []
        pkg.utils = utils
        sys.modules["finetune"] = pkg
        sys.modules["finetune.utils"] = utils

    def load_from_bytes_on_cpu(data):
        return torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)

    original = torch.storage._load_from_bytes
    torch.storage._load_from_bytes = load_from_bytes_on_cpu
    try:
        return joblib.load(battery_path)
    finally:
        torch.storage._load_from_bytes = original


def feature_relevance(classifier):
    """Relevance of each input feature of a fitted LogisticRegression or XGBClassifier."""
    if hasattr(classifier, "coef_"):
        return np.abs(np.asarray(classifier.coef_, dtype=np.float64)).mean(axis=0)
    if hasattr(classifier, "get_booster"):
        relevance = np.zeros(classifier.n_features_in_, dtype=np.float64)
        scores = classifier.get_booster().get_score(importance_type="total_gain")
        for feature, gain in scores.items():  # keys 'f<column index>'
            relevance[int(feature[1:])] = gain
        return relevance
    raise TypeError(f"No relevance defined for {type(classifier).__name__}")


def gene_relevance(classifier, n_genes):
    """Sum of the feature relevances of each gene (gene g = columns g*k .. g*k + k-1)."""
    relevance = feature_relevance(classifier)
    if relevance.size % n_genes != 0:
        raise ValueError(f"{relevance.size} features do not factor into {n_genes} genes")
    return relevance.reshape(n_genes, -1).sum(axis=1)


def battery_gene_relevance(battery, gene_list):
    """DataFrame (genes x models) for every PCA_k logreg / xgboost model of the battery."""
    columns = {}
    for name, model in battery.models.items():
        match = MODEL_PATTERN.match(name)
        if not match:
            continue
        classifier, pca = model
        k = int(match.group(1))
        if pca.n_components_ != k or classifier.n_features_in_ != len(gene_list) * k:
            raise ValueError(
                f"{name}: {classifier.n_features_in_} features, PCA with {pca.n_components_} components; "
                f"expected {len(gene_list)} genes x {k}"
            )
        columns[name] = gene_relevance(classifier, len(gene_list))
    if not columns:
        raise ValueError("The battery has no PCA_k logreg / xgboost model (mode 'per_gene' is required)")
    return pd.DataFrame(columns, index=pd.Index(gene_list, name="gene_name"))


def select_gene_sets(relevance, n_genes_set=100, seed=42):
    """
    Top and bottom `n_genes_set` genes of one model (pd.Series gene -> relevance).
    Genes with equal relevance are ordered at random (seeded), so that a tie at the cutoff
    is not resolved by the position of the gene in the vocabulary.
    Returns (gene_sets, summary) DataFrames.
    """
    if 2 * n_genes_set > len(relevance):
        raise ValueError(f"Two sets of {n_genes_set} genes do not fit in {len(relevance)} genes")
    shuffled = relevance.sample(frac=1.0, random_state=seed)
    ranked = shuffled.sort_values(ascending=False, kind="stable")

    sets, summary = [], []
    for gene_set, selected in (("top", ranked.iloc[:n_genes_set]), ("bottom", ranked.iloc[::-1].iloc[:n_genes_set])):
        cutoff = selected.iloc[-1]
        sets.append(pd.DataFrame({
            "gene_set": gene_set,
            "rank": np.arange(1, n_genes_set + 1),
            "gene_name": selected.index,
            "relevance": selected.values,
        }))
        summary.append({
            "gene_set": gene_set,
            "n_genes": n_genes_set,
            "cutoff_relevance": cutoff,
            # genes at the cutoff value: inside the set / in the whole vocabulary.
            # If the two differ, the set was completed by a random draw among the tied genes.
            "n_tied_at_cutoff_in_set": int((selected == cutoff).sum()),
            "n_tied_at_cutoff_total": int((relevance == cutoff).sum()),
            "n_zero_relevance_total": int((relevance == 0).sum()),
        })
    return pd.concat(sets, ignore_index=True), pd.DataFrame(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--battery_path", required=True, help="battery_embeddings_per_gene.joblib of one run.")
    parser.add_argument("--gene_csv", required=True, help="Gene vocabulary of the model (column 'gene_name').")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--n_genes_set", type=int, default=100, help="Size of the top and of the bottom gene set.")
    parser.add_argument("--seed", type=int, default=42, help="Seed of the random order among genes with equal relevance.")
    args = parser.parse_args()

    gene_list = list(pd.read_csv(args.gene_csv)["gene_name"])
    battery = load_battery(args.battery_path)
    relevance = battery_gene_relevance(battery, gene_list)

    os.makedirs(args.output_dir, exist_ok=True)
    relevance.to_csv(os.path.join(args.output_dir, "gene_relevance.csv"))

    sets, summaries = [], []
    for model in relevance.columns:
        model_sets, model_summary = select_gene_sets(relevance[model], args.n_genes_set, args.seed)
        sets.append(model_sets.assign(model=model))
        summaries.append(model_summary.assign(model=model))
    sets = pd.concat(sets, ignore_index=True)
    summaries = pd.concat(summaries, ignore_index=True)
    sets[["model", "gene_set", "rank", "gene_name", "relevance"]].to_csv(
        os.path.join(args.output_dir, "gene_sets.csv"), index=False)
    summaries[["model"] + [c for c in summaries.columns if c != "model"]].to_csv(
        os.path.join(args.output_dir, "gene_sets_summary.csv"), index=False)

    print(f"{args.battery_path}: {len(gene_list)} genes, models {', '.join(relevance.columns)}")
    print(summaries.to_string(index=False))


if __name__ == "__main__":
    main()
