"""
Gene Ontology over-representation of gene sets against a background gene list.

Annotations come from a GAF file (rows of database AGI_LocusCode, gene id = AGI locus) and
are propagated to every ancestor term through `is_a` and `part_of` (go-basic.obo). `NOT`
annotations and the evidence codes in --exclude_evidence are dropped. Each namespace (BP, MF,
CC) is tested on its own:

    background   genes of --background_csv with an annotation in the namespace
    study        genes of the set with an annotation in the namespace
    tested       terms with >= 1 study gene and >= --min_term_size background genes
    p_value      one-sided hypergeometric test, P(X >= study_count)
    p_adj        Benjamini-Hochberg over the tested terms of the gene set and namespace

Usage (from the repo root):
    python -m evaluate.go_enrichment \
        --gene_sets <out>/gene_sets.csv \
        --background_csv data/scAra_Leaf/pretrain/subset/consensus_hvg.csv \
        --gaf <ARATH-mod.gaf.gz> --obo <go-basic.obo> \
        --output_dir <out>

--gene_sets is the output of evaluate.gene_importance (columns model, gene_set, gene_name).
Writes to <out>, for each value of gene_set (e.g. top, with 100 genes per model):
    go_<gene_set><n genes>.csv   every tested term of every model, sorted by model and p-value
and go_summary.csv (per model, gene set and namespace: sizes, tested and significant terms).
"""

import argparse
import gzip
import os
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, hypergeom

NAMESPACES = {"biological_process": "BP", "molecular_function": "MF", "cellular_component": "CC"}
GENE_DATABASE = "AGI_LocusCode"


def parse_obo(obo_path):
    """go-basic.obo -> (terms, alt_ids). terms: id -> {'name', 'namespace', 'parents'} for
    non-obsolete terms, parents through is_a and part_of; alt_ids: alternative id -> id."""
    terms, alt_ids = {}, {}
    term = None

    def close(term):
        if term and "id" in term and not term["obsolete"]:
            terms[term["id"]] = {"name": term["name"], "namespace": NAMESPACES[term["namespace"]],
                                 "parents": term["parents"]}
            for alt in term["alt_ids"]:
                alt_ids[alt] = term["id"]

    with open(obo_path) as handle:
        for line in handle:
            line = line.strip()
            if line.startswith("["):
                close(term)
                term = {"parents": set(), "alt_ids": [], "obsolete": False} if line == "[Term]" else None
            elif term is not None and ": " in line:
                key, value = line.split(": ", 1)
                if key in ("id", "name", "namespace"):
                    term[key] = value
                elif key == "alt_id":
                    term["alt_ids"].append(value)
                elif key == "is_a":
                    term["parents"].add(value.split(" ! ")[0].strip())
                elif key == "relationship" and value.startswith("part_of "):
                    term["parents"].add(value.split()[1])
                elif key == "is_obsolete" and value == "true":
                    term["obsolete"] = True
    close(term)
    return terms, alt_ids


def ancestors(term_id, terms, cache):
    """The term and all its ancestors."""
    if term_id not in cache:
        result = {term_id}
        for parent in terms[term_id]["parents"]:
            if parent in terms:
                result |= ancestors(parent, terms, cache)
        cache[term_id] = result
    return cache[term_id]


def load_gene_annotations(gaf_path, terms, alt_ids, genes, exclude_evidence=("ND",)):
    """gene -> set of GO ids (direct annotations and their ancestors), for `genes` only."""
    genes = set(genes)
    cache, gene_terms = {}, defaultdict(set)
    opener = gzip.open if str(gaf_path).endswith(".gz") else open
    with opener(gaf_path, "rt") as handle:
        for line in handle:
            if line.startswith("!"):
                continue
            fields = line.rstrip("\n").split("\t")
            database, gene, qualifier, go_id, evidence = fields[0], fields[1], fields[3], fields[4], fields[6]
            if database != GENE_DATABASE or gene not in genes:
                continue
            if "NOT" in qualifier.split("|") or evidence in exclude_evidence:
                continue
            go_id = alt_ids.get(go_id, go_id)
            if go_id in terms:
                gene_terms[gene] |= ancestors(go_id, terms, cache)
    return dict(gene_terms)


def enrich(study_genes, background_genes, gene_terms, terms, min_term_size=5):
    """Over-representation of every GO term in `study_genes` against `background_genes`.
    Returns one row per tested term; columns as in the module docstring."""
    rows = []
    for namespace in NAMESPACES.values():
        term_genes = defaultdict(set)
        for gene in background_genes:
            for go_id in gene_terms.get(gene, ()):
                if terms[go_id]["namespace"] == namespace:
                    term_genes[go_id].add(gene)
        background = set().union(*term_genes.values()) if term_genes else set()
        study = set(study_genes) & background
        tested = []
        for go_id, annotated in term_genes.items():
            hits = annotated & study
            if hits and len(annotated) >= min_term_size:
                p_value = hypergeom.sf(len(hits) - 1, len(background), len(annotated), len(study))
                tested.append({
                    "namespace": namespace,
                    "go_id": go_id,
                    "go_name": terms[go_id]["name"],
                    "study_count": len(hits),
                    "study_n": len(study),
                    "background_count": len(annotated),
                    "background_n": len(background),
                    "fold_enrichment": (len(hits) / len(study)) / (len(annotated) / len(background)),
                    "p_value": p_value,
                    "genes": ";".join(sorted(hits)),
                })
        if tested:
            p_adj = false_discovery_control([row["p_value"] for row in tested], method="bh")
            for row, value in zip(tested, p_adj):
                row["p_adj"] = value
        rows.extend(tested)
    columns = ["namespace", "go_id", "go_name", "study_count", "study_n", "background_count", "background_n",
               "fold_enrichment", "p_value", "p_adj", "genes"]
    return pd.DataFrame(rows, columns=columns)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gene_sets", required=True, help="CSV with columns model, gene_set, gene_name.")
    parser.add_argument("--background_csv", required=True, help="Background genes (column 'gene_name').")
    parser.add_argument("--gaf", required=True, help="GO annotation file (.gaf or .gaf.gz).")
    parser.add_argument("--obo", required=True, help="go-basic.obo.")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--min_term_size", type=int, default=5,
                        help="Smallest number of background genes annotated to a term for it to be tested.")
    parser.add_argument("--exclude_evidence", nargs="*", default=["ND"],
                        help="Evidence codes to drop (default ND, 'no biological data available').")
    parser.add_argument("--alpha", type=float, default=0.05, help="p_adj threshold counted in go_summary.csv.")
    args = parser.parse_args()

    background_genes = list(pd.read_csv(args.background_csv)["gene_name"])
    gene_sets = pd.read_csv(args.gene_sets)
    terms, alt_ids = parse_obo(args.obo)
    gene_terms = load_gene_annotations(args.gaf, terms, alt_ids, background_genes, args.exclude_evidence)
    print(f"{len(gene_terms)} of {len(background_genes)} background genes have a GO annotation")

    os.makedirs(args.output_dir, exist_ok=True)
    # background genes with an annotation in each namespace
    namespace_genes = {
        namespace: {gene for gene, go_ids in gene_terms.items() if any(terms[i]["namespace"] == namespace for i in go_ids)}
        for namespace in NAMESPACES.values()
    }

    summary = []
    for gene_set, set_rows in gene_sets.groupby("gene_set", sort=False):
        tables = []
        set_sizes = set()
        for model, model_rows in set_rows.groupby("model", sort=False):
            study_genes = list(model_rows["gene_name"])
            set_sizes.add(len(study_genes))
            table = enrich(study_genes, background_genes, gene_terms, terms, args.min_term_size)
            table = table.sort_values(["p_value", "go_id"])
            table.insert(0, "gene_set", gene_set)
            table.insert(0, "model", model)
            tables.append(table)
            for namespace in NAMESPACES.values():
                sub = table[table["namespace"] == namespace]
                best = sub.iloc[0] if len(sub) else None
                annotated = namespace_genes[namespace]
                summary.append({
                    "model": model,
                    "gene_set": gene_set,
                    "namespace": namespace,
                    "study_n": len(annotated & set(study_genes)),
                    "background_n": len(annotated),
                    "n_terms_tested": len(sub),
                    "n_terms_significant": int((sub["p_adj"] < args.alpha).sum()),
                    "min_p_adj": sub["p_adj"].min() if len(sub) else np.nan,
                    "top_term": f"{best['go_id']} {best['go_name']}" if best is not None else "",
                })
        if len(set_sizes) != 1:
            raise ValueError(f"Gene set '{gene_set}' has a different number of genes per model: {sorted(set_sizes)}")
        out_path = os.path.join(args.output_dir, f"go_{gene_set}{set_sizes.pop()}.csv")
        pd.concat(tables, ignore_index=True).to_csv(out_path, index=False)
        print(f"Wrote {out_path}")

    summary = pd.DataFrame(summary)
    summary.to_csv(os.path.join(args.output_dir, "go_summary.csv"), index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
