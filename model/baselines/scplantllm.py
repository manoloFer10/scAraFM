"""scPlantLLM with its released weights, as a backbone for the evaluation code.

Upstream: https://github.com/compbioNJU/scPlantLLM (commit 0bc369c). `setup_scplantllm.sh`
clones it and downloads the weights to `model/weights/scPlantLLM/`:

    model/weights/scPlantLLM/scPlantLLM_model.pth   released weights (sha256 checked on load)
    model/weights/scPlantLLM/repo/                  upstream clone (model code, gene_vocab.json)

The model is the upstream `TransformerModel`, built with the hyperparameters of the upstream
tutorials and loaded with every tensor of the checkpoint matched by name and shape. Three things
differ from running the upstream notebooks:

  * attention: upstream uses flash-attn (`FlashMHA`). The class below has the same parameters
    (`Wqkv`, `out_proj`) and computes the same scaled dot-product attention with
    `torch.nn.functional.scaled_dot_product_attention`, so it runs in fp32 and on CPU;
  * importing `scplantllm.model` upstream reseeds the NumPy / torch generators (seed 1234) and
    opens a log file; both are neutralised here, so the import leaves the generators untouched;
  * the checkpoint holds 8 tensors of a batch discriminator (`grad_reverse_discriminator.*`)
    that the released model class does not define; they are the only tensors left out.

Input, as in the upstream pipeline (`preprocess_data.py`, `utils.py`): per dataset, values are
cut into 100 equal-width bins between the smallest non-zero and the largest value; a cell is the
list of its non-zero genes (gene id, bin), preceded by the `<cls>` token and padded to 1,500
genes; cells with more than 1,500 non-zero genes keep a random sample of 1,125.
"""
import hashlib
import importlib
import json
import logging
import os
import random
import sys
import types
import zlib

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

UPSTREAM_REPO = "https://github.com/compbioNJU/scPlantLLM"
UPSTREAM_COMMIT = "0bc369cf519b37c5c116f425e4e2fa7f769c8528"
WEIGHTS_SHA256 = "baa24dc1e686b94aa08e7e7b08df17e1bb53e479416acf7f50cd032b0fabf416"
DEFAULT_CKPT = "model/weights/scPlantLLM/scPlantLLM_model.pth"

# Hyperparameters of the upstream tutorials (Tutorial.ipynb, ZeroShot_Tutorial.ipynb) and setting.json
MODEL_KWARGS = dict(
    ntoken=185622, d_model=512, nhead=8, d_hid=512, nlayers=6, nlayers_cls=3, n_cls=44,
    dropout=0.5, pad_value=-2, pad_token_id=0, use_batch_labels=False, num_batch_labels=238,
    input_emb_style="category", n_input_bins=103, cell_emb_style="cls",
    use_fast_transformer=True, pre_norm=True,
)
EMB_DIM = 512
N_BINS = 101          # setting.json; expression bins are 1..100
SEQ_LENGTH = 1500     # genes per cell, without <cls>
LONG_CELL_FRACTION = 0.75
PAD_TOKEN_ID = 0
PAD_BIN = N_BINS      # pad value -2 is mapped to bin 101 (`n_bins`) before the model, as upstream
CLS_TOKEN = "<cls>"
UNEXPECTED_PREFIX = "grad_reverse_discriminator."


class FlashMHA(nn.Module):
    """Drop-in for upstream `scplantllm.flash_attention.FlashMHA` without flash-attn.

    Same parameters and same result: softmax(QK^T / sqrt(d)) V over the non-padded keys, attention
    dropout in training, zeros at padded positions. `key_padding_mask` is True for real tokens.
    """

    def __init__(self, embed_dim, num_heads, bias=True, batch_first=True, attention_dropout=0.0,
                 causal=False, device=None, dtype=None):
        assert batch_first and not causal
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        assert embed_dim % num_heads == 0
        self.head_dim = embed_dim // num_heads
        self.dropout_p = attention_dropout
        factory_kwargs = {"device": device, "dtype": dtype}
        self.Wqkv = nn.Linear(embed_dim, 3 * embed_dim, bias=bias, **factory_kwargs)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias, **factory_kwargs)

    def forward(self, x, key_padding_mask=None, need_weights=False):
        assert not need_weights
        batch, seqlen, _ = x.shape
        qkv = self.Wqkv(x).view(batch, seqlen, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)  # each (batch, heads, seqlen, head_dim)
        attn_mask = None if key_padding_mask is None else key_padding_mask[:, None, None, :]
        context = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout_p if self.training else 0.0)
        context = context.transpose(1, 2).reshape(batch, seqlen, self.embed_dim)
        if key_padding_mask is not None:
            context = context.masked_fill(~key_padding_mask[:, :, None], 0.0)
        return self.out_proj(context), None


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _import_upstream_model(repo_dir):
    """Import upstream `scplantllm.model` without its import-time side effects."""
    if not os.path.exists(os.path.join(repo_dir, "scplantllm", "model.py")):
        raise FileNotFoundError(f"Upstream scPlantLLM code not found in {repo_dir}: run model/baselines/setup_scplantllm.sh")

    utils_stub = types.ModuleType("utils")           # upstream: `from utils import set_seed, setup_custom_logger`
    utils_stub.set_seed = lambda *args, **kwargs: None
    utils_stub.setup_custom_logger = lambda name, *args, **kwargs: logging.getLogger(name)
    flash_stub = types.ModuleType("flash_attn")       # upstream: `from flash_attn import flash_attn_varlen_qkvpacked_func`
    flash_stub.flash_attn_varlen_qkvpacked_func = None
    attention_stub = types.ModuleType("scplantllm.flash_attention")
    attention_stub.FlashMHA = FlashMHA
    stubs = {"utils": utils_stub, "flash_attn": flash_stub, "scplantllm.flash_attention": attention_stub}

    saved_modules = {name: sys.modules.get(name) for name in stubs}
    saved_path = list(sys.path)
    sys.modules.update(stubs)
    sys.path.insert(0, os.path.abspath(repo_dir))
    try:
        module = importlib.import_module("scplantllm.model")
    finally:
        sys.path[:] = saved_path
        for name, previous in saved_modules.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous
    return module


def load_scplantllm(ckpt_path=DEFAULT_CKPT, repo_dir=None, device="cpu", check_sha256=True):
    """Build the upstream model and load the released weights. Returns (model, gene vocabulary)."""
    repo_dir = repo_dir or os.path.join(os.path.dirname(ckpt_path), "repo")
    if check_sha256:
        found = _sha256(ckpt_path)
        if found != WEIGHTS_SHA256:
            raise RuntimeError(f"{ckpt_path}: sha256 {found} is not the released scPlantLLM checkpoint ({WEIGHTS_SHA256})")

    module = _import_upstream_model(repo_dir)
    model = module.TransformerModel(**MODEL_KWARGS)
    if not isinstance(model.transformer_encoder.layers[0].self_attn, FlashMHA):
        raise RuntimeError("The upstream model was not built with its pre-norm flash encoder layers")

    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    expected = model.state_dict()
    unexpected = sorted(k for k in state if k not in expected)
    missing = sorted(k for k in expected if k not in state)
    mismatched = sorted(k for k in expected if k in state and state[k].shape != expected[k].shape)
    if missing or mismatched or any(not k.startswith(UNEXPECTED_PREFIX) for k in unexpected):
        raise RuntimeError(f"Checkpoint does not match the model: missing {missing[:5]}, shape mismatch {mismatched[:5]}, "
                           f"unexpected {[k for k in unexpected if not k.startswith(UNEXPECTED_PREFIX)][:5]}")
    model.load_state_dict({k: state[k] for k in expected}, strict=True)
    print(f"scPlantLLM: loaded {len(expected)} tensors from {ckpt_path}; left out {len(unexpected)} ({UNEXPECTED_PREFIX}*)")

    with open(os.path.join(repo_dir, "gene_vocab.json")) as fh:
        vocab = json.load(fh)
    return model.to(device).eval(), vocab


# ---------------------------------------------------------------------------------------------
# Input: binning and tokens
# ---------------------------------------------------------------------------------------------

def bin_expression(values):
    """Upstream `binning_dataframe`: 100 equal-width bins between the smallest non-zero and the
    largest value of the matrix; zeros stay 0, non-zero values get bins 1..100.

    `values` is a cells x genes matrix (scipy sparse or array) of one dataset. Returns a CSR
    matrix of bins (int16) and the bin edges.
    """
    matrix = sp.csr_matrix(values).astype(np.float64)
    matrix.eliminate_zeros()
    positive = matrix.data[matrix.data > 0]
    edges = np.linspace(positive.min(), matrix.data.max(), N_BINS - 1)
    binned = matrix.copy()
    binned.data = np.digitize(matrix.data, edges)
    return binned.astype(np.int16), edges


def binned_frame(adata):
    """Binned expression of a dataset (all its cells) as a cells x genes DataFrame of bins."""
    binned, edges = bin_expression(adata.X)
    print(f"scPlantLLM bins: {len(edges)} edges from {edges[0]:.4f} to {edges[-1]:.4f} "
          f"over {adata.n_obs} cells x {adata.n_vars} genes")
    return pd.DataFrame(binned.toarray(), index=adata.obs_names, columns=adata.var_names)


class TokenDataset(Dataset):
    """Cells as scPlantLLM token sequences.

    Item: a (3, SEQ_LENGTH + 1) int64 tensor [gene ids, value bins, axis positions] and the label.
    Position 0 is `<cls>` (value 0). Axis positions place each token on a fixed gene axis
    (`axis_genes`, then `<cls>` last); -1 for padding and for genes that are not on the axis.
    """

    def __init__(self, binned_df, labels, vocab, axis_genes=None):
        self.bins = binned_df.to_numpy()
        self.cells = [str(c) for c in binned_df.index]
        self.gene_ids = np.array([vocab.get(str(g), PAD_TOKEN_ID) for g in binned_df.columns], dtype=np.int64)
        self.cls_id = vocab[CLS_TOKEN]
        if axis_genes is None:
            axis_genes = list(binned_df.columns)
        position = {str(g): i for i, g in enumerate(axis_genes)}
        self.n_axis = len(axis_genes)
        self.axis_pos = np.array([position.get(str(g), -1) for g in binned_df.columns], dtype=np.int64)
        label_array = labels.values if hasattr(labels, "values") else np.asarray(labels)
        self.labels = torch.tensor(label_array, dtype=torch.long)

    def __len__(self):
        return len(self.bins)

    def __getitem__(self, index):
        row = self.bins[index]
        nonzero = np.flatnonzero(row)
        if len(nonzero) > SEQ_LENGTH:
            # upstream: random.sample of 1,125 genes, once per cell; seeded by the cell name here
            rng = random.Random(zlib.crc32(self.cells[index].encode()))
            nonzero = np.array(rng.sample(nonzero.tolist(), int(SEQ_LENGTH * LONG_CELL_FRACTION)), dtype=np.int64)
        n = len(nonzero)
        tokens = np.empty((3, SEQ_LENGTH + 1), dtype=np.int64)
        tokens[0] = PAD_TOKEN_ID
        tokens[1] = PAD_BIN
        tokens[2] = -1
        tokens[0, 0], tokens[1, 0], tokens[2, 0] = self.cls_id, 0, self.n_axis
        tokens[0, 1:n + 1] = self.gene_ids[nonzero]
        tokens[1, 1:n + 1] = row[nonzero]
        tokens[2, 1:n + 1] = self.axis_pos[nonzero]
        tokens[2, tokens[0] == PAD_TOKEN_ID] = -1  # genes outside the vocabulary are masked like padding
        return torch.from_numpy(tokens), self.labels[index]


def encode_tokens(model, tokens):
    """Encoder output (batch, SEQ_LENGTH + 1, 512) for a batch of `TokenDataset` items."""
    gene_ids, values = tokens[:, 0], tokens[:, 1]
    return model._encode(gene_ids, values, src_key_padding_mask=gene_ids.eq(PAD_TOKEN_ID))


# ---------------------------------------------------------------------------------------------
# CNN + MLP fine-tuning (evaluate.finetune_cnn)
# ---------------------------------------------------------------------------------------------

class ScPlantLLMClassifier(nn.Module):
    """scPlantLLM backbone with the CNN + MLP head of `evaluate.utils.train_scbert_classifier`.

    The head convolves the 512-d output of each token into one scalar, places the scalars on the
    gene axis (`gene_list`, `<cls>` last; genes not expressed in the cell stay 0) and applies the
    same MLP as for scAraFM. The methods below are the hooks `train_scbert_classifier` and
    `evaluate_scbert` look for.
    """

    def __init__(self, backbone, vocab, gene_list):
        super().__init__()
        self.backbone = backbone
        self.vocab = vocab
        self.gene_list = list(gene_list)
        self.max_seq_len = len(self.gene_list) + 1
        self.to_out = None
        self.keep_only_best_ckpt = True  # a fine-tuning checkpoint holds the whole model (about 430 MB)

    def make_dataloader(self, X, y, batch_size, shuffle=True):
        dataset = TokenDataset(X, y, self.vocab, axis_genes=self.gene_list)
        return DataLoader(dataset, batch_size=batch_size, num_workers=2, shuffle=shuffle)

    def set_finetune_trainable(self):
        """Same rule as for scAraFM: only the second-to-last transformer layer is trained with the
        head (scPlantLLM has no final encoder norm)."""
        for param in self.parameters():
            param.requires_grad = False
        for param in self.backbone.transformer_encoder.layers[-2].parameters():
            param.requires_grad = True

    def attach_head(self, n_classes, dropout, h_dim):
        from evaluate.utils import Identity
        self.to_out = Identity(dropout=dropout, h_dim=h_dim, out_dim=n_classes, SEQ_LEN=self.max_seq_len, emb_dim=EMB_DIM)

    def forward(self, tokens):
        scores = self.to_out.token_scores(encode_tokens(self.backbone, tokens))  # (batch, tokens)
        positions = tokens[:, 2]
        spill = self.max_seq_len  # extra column for tokens without a position on the axis
        axis = scores.new_zeros(scores.shape[0], self.max_seq_len + 1)
        axis = axis.scatter(1, torch.where(positions >= 0, positions, torch.full_like(positions, spill)), scores)
        return self.to_out.classify(axis[:, :spill])


def load_scplantllm_classifier(ckpt_path, gene_list, device="cpu", repo_dir=None):
    backbone, vocab = load_scplantllm(ckpt_path, repo_dir=repo_dir, device=device)
    return ScPlantLLMClassifier(backbone, vocab, gene_list).to(device)
