"""Embeddings from released plant single-cell foundation models (currently scPlantLLM).

Counterpart of `evaluate.generate_embeddings` for the backbones in `model/baselines`. For
scPlantLLM the forward pass follows the upstream tutorial (`ZeroShot_Tutorial.ipynb`,
`utils.inference`): eval mode, mixed precision on GPU, cell embedding = encoder output at the
`<cls>` position, L2-normalised per cell. Unlike the tutorial loader, no cell is dropped
(upstream uses `drop_last=True`).

Outputs:
    cell embeddings      (cells, 512) float32
    per-gene embeddings  (cells, genes, 512) float16, optional: the encoder output of each
                         expressed gene, placed on a fixed gene axis (zeros where the gene is
                         not expressed or not in the input). Not L2-normalised.

Usage (run from repo root):
    python -m evaluate.generate_embeddings_baselines \
        --ckpt_path model/weights/scPlantLLM/scPlantLLM_model.pth \
        --dataset_path data/scAra_Leaf/test/scplantllm/ERP132245_scplantllm_subset_counts.h5ad \
        --output_dir embeddings/scPlantLLM [--per_gene --gene_csv data/scAra_Leaf/pretrain/subset/consensus_hvg.csv]
"""
import argparse
import os
import tempfile

import numpy as np
import pandas as pd
import scanpy as sc
import torch
from torch.utils.data import DataLoader, Subset

from model.baselines import scplantllm


def _embed_batch(model, tokens, n_genes, per_gene, use_amp):
    """One forward pass over a batch of `TokenDataset` items (already on the device of the model).

    Returns the L2-normalised cell embeddings (batch, 512) float32 and, with `per_gene`, the
    encoder output of each expressed gene on the gene axis (batch, genes, 512) float16.
    """
    with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp):
        output = scplantllm.encode_tokens(model, tokens).float()  # (batch, tokens, 512)
    cell = output[:, 0, :].cpu().numpy()
    cell = cell / np.linalg.norm(cell, axis=1, keepdims=True)
    if not per_gene:
        return cell, None
    positions = tokens[:, 2]
    on_axis = (positions >= 0) & (positions < n_genes)
    batch_index = torch.arange(len(tokens), device=tokens.device)[:, None].expand_as(positions)
    block = torch.zeros(len(tokens), n_genes, output.shape[-1], device=tokens.device)
    block[batch_index[on_axis], positions[on_axis]] = output[on_axis]
    return cell, block.cpu().numpy().astype(np.float16)


class LazyPerGeneEmbeddings:
    """Per-gene embeddings of a dataset, computed when cells are read instead of stored.

    Has the `shape`, `dtype` and row indexing (`self[rows]`, rows = index array or slice) of the
    per-gene array of `generate_both_embeddings_for_dataset`, with the same values. That array
    takes 4.2 MB per cell with the 4,054 leaf genes; a pipeline that copies the cells of its
    split out of it (`evaluate.finetune.create_indexed_memmap`) computes only those cells here.
    """

    def __init__(self, dataset, model, device, n_genes, use_amp, batch_size):
        self.dataset, self.model, self.device = dataset, model, device
        self.use_amp, self.batch_size = use_amp, batch_size
        self.shape = (len(dataset), n_genes, scplantllm.EMB_DIM)
        self.dtype = np.dtype(np.float16)

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, rows):
        rows = np.arange(self.shape[0])[rows]
        if rows.ndim != 1:
            raise IndexError("LazyPerGeneEmbeddings is indexed by an array or a slice of cells")
        loader = DataLoader(Subset(self.dataset, rows.tolist()), batch_size=self.batch_size, shuffle=False)
        blocks = [np.empty((0,) + self.shape[1:], dtype=self.dtype)]
        self.model.eval()
        with torch.no_grad():
            for tokens, _ in loader:
                blocks.append(_embed_batch(self.model, tokens.to(self.device), self.shape[1], True, self.use_amp)[1])
        return np.concatenate(blocks)


def generate_both_embeddings_for_dataset(adata, model, vocab, device, gene_list=None, per_gene=True,
                                         amp=True, batch_size=64, cache_dir='cache', lazy_per_gene=False):
    """Cell and per-gene scPlantLLM embeddings of every cell of `adata`, in order.

    Same contract as `evaluate.generate_embeddings.generate_both_embeddings_for_dataset`: returns
    (cell_mmap, per_gene_mmap), numpy memmaps backed by temp files in `cache_dir` that are unlinked
    after creation. `per_gene_mmap` is None with `per_gene=False`. `gene_list` is the gene axis
    of the per-gene array (default: the genes of `adata`). With `lazy_per_gene=True` the second
    value is a `LazyPerGeneEmbeddings` instead: nothing is stored, cells are computed when read.
    """
    gene_list = list(adata.var_names) if gene_list is None else list(gene_list)
    binned = scplantllm.binned_frame(adata)  # bins over all cells of the dataset, as upstream
    dataset = scplantllm.TokenDataset(binned, np.zeros(len(binned), dtype=np.int64), vocab, axis_genes=gene_list)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=2, shuffle=False)
    n_cells, n_genes, dim = len(dataset), len(gene_list), scplantllm.EMB_DIM

    os.makedirs(cache_dir, exist_ok=True)
    paths = []

    def new_memmap(shape, dtype):
        fd, path = tempfile.mkstemp(dir=cache_dir, suffix='.npy')
        os.close(fd)
        paths.append(path)
        return np.lib.format.open_memmap(path, mode='w+', dtype=dtype, shape=shape)

    try:
        use_amp = amp and torch.device(device).type == 'cuda'
        store_per_gene = per_gene and not lazy_per_gene
        cell_mmap = new_memmap((n_cells, dim), np.float32)
        gene_mmap = new_memmap((n_cells, n_genes, dim), np.float16) if store_per_gene else None
        model.eval()
        start = 0
        with torch.no_grad():
            for tokens, _ in loader:
                cell, block = _embed_batch(model, tokens.to(device), n_genes, store_per_gene, use_amp)
                stop = start + len(tokens)
                cell_mmap[start:stop] = cell
                if store_per_gene:
                    gene_mmap[start:stop] = block
                start = stop
        cell_mmap.flush()
        if store_per_gene:
            gene_mmap.flush()
    finally:
        for path in paths:  # the memmaps stay readable until they are closed
            if os.path.exists(path):
                os.unlink(path)
    if per_gene and lazy_per_gene:
        gene_mmap = LazyPerGeneEmbeddings(dataset, model, device, n_genes, use_amp, batch_size)
    return cell_mmap, gene_mmap


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate embeddings from a released baseline model.")
    parser.add_argument("--embedding_model", choices=["scPlantLLM"], default="scPlantLLM")
    parser.add_argument("--ckpt_path", default=scplantllm.DEFAULT_CKPT, help="Released checkpoint (model/baselines/setup_scplantllm.sh).")
    parser.add_argument("--dataset_path", required=True, help="Input matrix of the model (data/scAra_Leaf/test/scplantllm/*.h5ad).")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--per_gene", action="store_true", help="Also save per-gene embeddings (cells x genes x 512, float16).")
    parser.add_argument("--gene_csv", default=None, help="Gene axis of the per-gene embeddings (column gene_name); default: the genes of the dataset.")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--no_amp", action="store_true", help="Disable mixed precision (it is only used on GPU).")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab = scplantllm.load_scplantllm(args.ckpt_path, device=device)
    adata = sc.read_h5ad(args.dataset_path)
    gene_list = list(pd.read_csv(args.gene_csv)["gene_name"]) if args.gene_csv else list(adata.var_names)

    cell_emb, gene_emb = generate_both_embeddings_for_dataset(
        adata, model, vocab, device, gene_list=gene_list, per_gene=args.per_gene,
        amp=not args.no_amp, batch_size=args.batch_size)

    os.makedirs(args.output_dir, exist_ok=True)
    name = os.path.basename(args.dataset_path).replace(".h5ad", "")
    np.save(os.path.join(args.output_dir, f"{name}_cls.npy"), np.asarray(cell_emb))
    pd.Series(adata.obs_names).to_csv(os.path.join(args.output_dir, f"{name}_cells.txt"), index=False, header=False)
    if args.per_gene:
        np.save(os.path.join(args.output_dir, f"{name}_per_gene.npy"), gene_emb)
        pd.Series(gene_list).to_csv(os.path.join(args.output_dir, f"{name}_genes.txt"), index=False, header=False)
    print(f"Saved embeddings of {adata.n_obs} cells to {args.output_dir}")
