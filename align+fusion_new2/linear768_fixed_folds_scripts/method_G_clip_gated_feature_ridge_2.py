#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Method G_Ridge: CLIP-style Alignment + Gated Fusion Features + RidgeCV

This standalone script runs this scheme on all 3 audio embedding models × 8 text embedding models.
Default inputs use already-extracted folders on Windows:
  D:/D_project/Data/embedding_true/fusion_raw_encoder_embeddings_20260519_211528/fusion_raw_encoder_embeddings_20260519_211528/text
  D:/D_project/Data/embedding_true/fusion_raw_encoder_embeddings_20260519_211528/fusion_raw_encoder_embeddings_20260519_211528/audio

Example:
  python method_G_clip_gated_feature_ridge.py --epochs 300 --device auto

Outputs in --out_dir:
  summary_metrics.csv
  fold_metrics.csv
  predictions.csv
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.cross_decomposition import CCA, PLSCanonical
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, train_test_split
from sklearn.preprocessing import StandardScaler

try:
    from scipy.stats import pearsonr, spearmanr
except Exception:  # pragma: no cover
    pearsonr = None
    spearmanr = None

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
except Exception:  # pragma: no cover
    torch = None
    nn = None
    F = None
    DataLoader = None
    TensorDataset = None

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


# -----------------------------
# Basic utilities
# -----------------------------


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(math.sqrt(mean_squared_error(y_true, y_pred)))


def safe_corr(y_true: np.ndarray, y_pred: np.ndarray, kind: str) -> float:
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    if np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        return float("nan")
    if kind == "pearson":
        if pearsonr is not None:
            return float(pearsonr(y_true, y_pred)[0])
        return float(np.corrcoef(y_true, y_pred)[0, 1])
    if kind == "spearman":
        if spearmanr is not None:
            return float(spearmanr(y_true, y_pred).correlation)
        # fallback: rank then Pearson
        ytr = pd.Series(y_true).rank().to_numpy()
        ypr = pd.Series(y_pred).rank().to_numpy()
        return float(np.corrcoef(ytr, ypr)[0, 1])
    raise ValueError(kind)


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "pearson": safe_corr(y_true, y_pred, "pearson"),
        "spearman": safe_corr(y_true, y_pred, "spearman"),
    }


def ensure_extract(zip_path: Path, extract_dir: Path, force: bool = False) -> None:
    if force and extract_dir.exists():
        shutil.rmtree(extract_dir)
    if extract_dir.exists() and any(extract_dir.iterdir()):
        return
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)


def discover_embedding_models(root: Path) -> Dict[str, Dict[str, Path]]:
    """Find embedding model folders under the given text/audio root.

    This version supports the new raw embedding package:
        model_name/raw_encoder_embeddings.npy
        model_name/raw_embedding_index.csv

    It also keeps compatibility with the older package:
        model_name/embeddings_768.npy
        model_name/embedding_index.csv

    If a model folder has exactly one .npy and one .csv, it can be read even when
    the file names are slightly different.
    """
    root = Path(root)
    models: Dict[str, Dict[str, Path]] = {}

    # Preferred exact file pairs, searched recursively for robustness.
    file_pairs = [
        ("raw_encoder_embeddings.npy", "raw_embedding_index.csv"),
        ("embeddings_768.npy", "embedding_index.csv"),
    ]

    seen_dirs = set()
    for emb_name, index_name in file_pairs:
        for emb_path in root.rglob(emb_name):
            model_dir = emb_path.parent
            if model_dir in seen_dirs:
                continue
            index_path = model_dir / index_name
            if not index_path.exists():
                continue
            seen_dirs.add(model_dir)
            name = model_dir.name
            if name in models:
                name = f"{model_dir.parent.name}__{model_dir.name}"
            models[name] = {"emb": emb_path, "index": index_path, "dir": model_dir}

    # Fallback: each model folder contains exactly one .npy and one .csv.
    for model_dir in root.rglob("*"):
        if not model_dir.is_dir() or model_dir in seen_dirs:
            continue
        npy_files = list(model_dir.glob("*.npy"))
        csv_files = list(model_dir.glob("*.csv"))
        if len(npy_files) == 1 and len(csv_files) == 1:
            seen_dirs.add(model_dir)
            name = model_dir.name
            if name in models:
                name = f"{model_dir.parent.name}__{model_dir.name}"
            models[name] = {"emb": npy_files[0], "index": csv_files[0], "dir": model_dir}

    return dict(sorted(models.items()))


def load_model_data(info: Dict[str, Path]) -> Tuple[np.ndarray, pd.DataFrame]:
    X = np.load(info["emb"])
    idx = pd.read_csv(info["index"])
    if len(idx) != len(X):
        raise ValueError(f"Index rows {len(idx)} != embedding rows {len(X)} for {info['emb']}")
    return X.astype(np.float32), idx


def check_and_prepare_index(text_idx: pd.DataFrame, audio_idx: pd.DataFrame) -> Tuple[np.ndarray, Optional[np.ndarray], pd.DataFrame]:
    """Return y, groups, base index after checking row-level alignment."""
    required = ["row_index", "score"]
    for col in required:
        if col not in text_idx.columns or col not in audio_idx.columns:
            raise ValueError(f"Missing required column {col} in raw_embedding_index.csv / embedding_index.csv")

    # The uploaded files are already in the same order. Here we check the most important keys.
    keys = [c for c in ["row_index", "person", "orig_id", "score"] if c in text_idx.columns and c in audio_idx.columns]
    mismatch = False
    for c in keys:
        if not np.array_equal(text_idx[c].to_numpy(), audio_idx[c].to_numpy()):
            mismatch = True
            break
    if mismatch:
        raise ValueError(
            "Text/audio embedding_index.csv are not aligned row-by-row. "
            "Please align by row_index/person/orig_id before running."
        )

    y = text_idx["score"].to_numpy(dtype=np.float32)
    groups = text_idx["person"].to_numpy() if "person" in text_idx.columns else None
    base_cols = [c for c in ["row_index", "person", "group", "orig_id", "score"] if c in text_idx.columns]
    base_index = text_idx[base_cols].copy()
    return y, groups, base_index


def get_outer_splits(y: np.ndarray, groups: Optional[np.ndarray], n_splits: int, seed: int, use_group: bool) -> List[Tuple[np.ndarray, np.ndarray]]:
    if use_group and groups is not None and len(np.unique(groups)) >= n_splits:
        splitter = GroupKFold(n_splits=n_splits)
        return list(splitter.split(np.zeros_like(y), y, groups=groups))
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros_like(y), y))



def load_fixed_fold_splits(split_file: Optional[Path], n_samples: int) -> Tuple[Optional[List[Tuple[np.ndarray, np.ndarray]]], Optional[pd.DataFrame]]:
    """Load the official 5-fold split file.

    Expected rule:
      fold == k  -> validation set of fold k
      fold != k  -> training set of fold k

    The row order is assumed to be identical to raw_encoder_embeddings.npy.
    """
    if split_file is None:
        return None, None
    split_file = Path(split_file)
    if not split_file.exists():
        raise FileNotFoundError(f"Fixed fold split file not found: {split_file}")
    split_df = pd.read_csv(split_file)
    if "fold" not in split_df.columns:
        raise ValueError(f"Missing column 'fold' in fixed split file: {split_file}")
    if len(split_df) != n_samples:
        raise ValueError(f"Fixed split rows {len(split_df)} != embedding rows {n_samples}")
    if "row_index" in split_df.columns:
        expected = np.arange(n_samples)
        if not np.array_equal(split_df["row_index"].to_numpy(), expected):
            raise ValueError("fold_split row_index is not 0..n-1 in embedding row order. Please reorder before running.")
    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    folds = sorted(pd.unique(split_df["fold"]))
    for f in folds:
        va = np.where(split_df["fold"].to_numpy() == f)[0]
        tr = np.where(split_df["fold"].to_numpy() != f)[0]
        if len(va) == 0 or len(tr) == 0:
            raise ValueError(f"Invalid fold {f}: train={len(tr)}, val={len(va)}")
        splits.append((tr, va))
    return splits, split_df


def get_inner_splits(indices: np.ndarray, groups: Optional[np.ndarray], n_splits: int, seed: int, use_group: bool) -> List[Tuple[np.ndarray, np.ndarray]]:
    y_dummy = np.zeros(len(indices))
    if use_group and groups is not None:
        g = groups[indices]
        if len(np.unique(g)) >= n_splits:
            splitter = GroupKFold(n_splits=n_splits)
            return [(indices[tr], indices[va]) for tr, va in splitter.split(y_dummy, groups=g)]
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(indices[tr], indices[va]) for tr, va in splitter.split(y_dummy)]


def fit_ridge(X_train: np.ndarray, y_train: np.ndarray) -> RidgeCV:
    alphas = np.logspace(-4, 4, 25)
    model = RidgeCV(alphas=alphas)
    model.fit(X_train, y_train)
    return model


@dataclass
class CVResult:
    method: str
    y_pred: np.ndarray
    fold_rows: List[Dict]
    extra: Dict


# -----------------------------
# C: direct concat
# -----------------------------


def run_direct_concat(
    Xt: np.ndarray,
    Xa: np.ndarray,
    y: np.ndarray,
    splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    method_name: str = "C_direct_concat_ridge",
) -> CVResult:
    preds = np.zeros(len(y), dtype=np.float32)
    fold_rows = []
    for fold, (tr, va) in enumerate(splits, start=1):
        st = StandardScaler().fit(Xt[tr])
        sa = StandardScaler().fit(Xa[tr])
        Xtr = np.concatenate([st.transform(Xt[tr]), sa.transform(Xa[tr])], axis=1)
        Xva = np.concatenate([st.transform(Xt[va]), sa.transform(Xa[va])], axis=1)
        model = fit_ridge(Xtr, y[tr])
        p = model.predict(Xva)
        preds[va] = p
        row = {"fold": fold, **calc_metrics(y[va], p), "alpha": float(model.alpha_)}
        fold_rows.append(row)
    return CVResult(method_name, preds, fold_rows, {})


# -----------------------------
# D: PCA + concat
# -----------------------------


def safe_n_components(requested: int, n_train: int, n_features: int, min_keep: int = 2) -> int:
    return int(max(min_keep, min(requested, n_train - 1, n_features)))


def run_pca_concat(
    Xt: np.ndarray,
    Xa: np.ndarray,
    y: np.ndarray,
    splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    pca_dim: int = 64,
    method_name: str = "D_pca_concat_ridge",
) -> CVResult:
    preds = np.zeros(len(y), dtype=np.float32)
    fold_rows = []
    for fold, (tr, va) in enumerate(splits, start=1):
        st = StandardScaler().fit(Xt[tr])
        sa = StandardScaler().fit(Xa[tr])
        Xt_tr_s, Xt_va_s = st.transform(Xt[tr]), st.transform(Xt[va])
        Xa_tr_s, Xa_va_s = sa.transform(Xa[tr]), sa.transform(Xa[va])

        nt = safe_n_components(pca_dim, len(tr), Xt.shape[1])
        na = safe_n_components(pca_dim, len(tr), Xa.shape[1])
        pt = PCA(n_components=nt, random_state=0).fit(Xt_tr_s)
        pa = PCA(n_components=na, random_state=0).fit(Xa_tr_s)
        Xtr = np.concatenate([pt.transform(Xt_tr_s), pa.transform(Xa_tr_s)], axis=1)
        Xva = np.concatenate([pt.transform(Xt_va_s), pa.transform(Xa_va_s)], axis=1)

        model = fit_ridge(Xtr, y[tr])
        p = model.predict(Xva)
        preds[va] = p
        row = {
            "fold": fold,
            **calc_metrics(y[va], p),
            "alpha": float(model.alpha_),
            "pca_dim_text": nt,
            "pca_dim_audio": na,
        }
        fold_rows.append(row)
    return CVResult(method_name, preds, fold_rows, {"pca_dim": pca_dim})


# -----------------------------
# E: CCA / PLS alignment + concat
# -----------------------------


def run_linear_alignment_concat(
    Xt: np.ndarray,
    Xa: np.ndarray,
    y: np.ndarray,
    splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    aligner_type: str = "cca",
    pre_pca_dim: int = 128,
    align_dim: int = 32,
) -> CVResult:
    aligner_type = aligner_type.lower()
    if aligner_type not in {"cca", "pls"}:
        raise ValueError("aligner_type must be 'cca' or 'pls'")
    method_name = f"E_{aligner_type.upper()}_align_concat_ridge"
    preds = np.zeros(len(y), dtype=np.float32)
    fold_rows = []

    for fold, (tr, va) in enumerate(splits, start=1):
        st = StandardScaler().fit(Xt[tr])
        sa = StandardScaler().fit(Xa[tr])
        Xt_tr_s, Xt_va_s = st.transform(Xt[tr]), st.transform(Xt[va])
        Xa_tr_s, Xa_va_s = sa.transform(Xa[tr]), sa.transform(Xa[va])

        # Pre-PCA makes CCA/PLS much more stable with n=330, d=768.
        nt = safe_n_components(pre_pca_dim, len(tr), Xt.shape[1])
        na = safe_n_components(pre_pca_dim, len(tr), Xa.shape[1])
        pt = PCA(n_components=nt, random_state=0).fit(Xt_tr_s)
        pa = PCA(n_components=na, random_state=0).fit(Xa_tr_s)
        Ttr, Tva = pt.transform(Xt_tr_s), pt.transform(Xt_va_s)
        Atr, Ava = pa.transform(Xa_tr_s), pa.transform(Xa_va_s)

        nc = safe_n_components(align_dim, len(tr), min(Ttr.shape[1], Atr.shape[1]))
        if aligner_type == "cca":
            aligner = CCA(n_components=nc, scale=False, max_iter=2000)
        else:
            aligner = PLSCanonical(n_components=nc, scale=False, max_iter=2000)

        Zt_tr, Za_tr = aligner.fit_transform(Ttr, Atr)
        Zt_va, Za_va = aligner.transform(Tva, Ava)
        Xtr = np.concatenate([Zt_tr, Za_tr], axis=1)
        Xva = np.concatenate([Zt_va, Za_va], axis=1)

        model = fit_ridge(Xtr, y[tr])
        p = model.predict(Xva)
        preds[va] = p
        row = {
            "fold": fold,
            **calc_metrics(y[va], p),
            "alpha": float(model.alpha_),
            "pre_pca_dim_text": nt,
            "pre_pca_dim_audio": na,
            "align_dim": nc,
        }
        fold_rows.append(row)
    return CVResult(method_name, preds, fold_rows, {"pre_pca_dim": pre_pca_dim, "align_dim": align_dim})


# -----------------------------
# F/G: neural gated fusion
# -----------------------------


class GatedFusionRegressor(nn.Module):
    def __init__(self, text_in_dim: int, audio_in_dim: int, proj_dim: int = 768, hidden_dim: int = 256, dropout: float = 0.20):
        super().__init__()
        self.text_proj = nn.Sequential(
            nn.Linear(text_in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, proj_dim),
        )
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, proj_dim),
        )
        self.gate = nn.Sequential(
            nn.Linear(proj_dim * 2, proj_dim),
            nn.Sigmoid(),
        )
        self.regressor = nn.Sequential(
            nn.Linear(proj_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, xt: torch.Tensor, xa: torch.Tensor):
        zt = self.text_proj(xt)
        za = self.audio_proj(xa)
        zt_n = F.normalize(zt, p=2, dim=1)
        za_n = F.normalize(za, p=2, dim=1)
        g = self.gate(torch.cat([zt_n, za_n], dim=1))
        zf = g * zt_n + (1.0 - g) * za_n
        pred = self.regressor(zf).squeeze(1)
        return pred, zt_n, za_n, g


def clip_loss(zt: torch.Tensor, za: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    logits = (zt @ za.T) / temperature
    labels = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def cosine_alignment_loss(zt: torch.Tensor, za: torch.Tensor) -> torch.Tensor:
    return (1.0 - torch.sum(zt * za, dim=1)).mean()


def make_inner_train_dev_indices(
    train_indices: np.ndarray,
    groups: Optional[np.ndarray],
    seed: int,
    use_group: bool,
    dev_size: float = 0.18,
) -> Tuple[np.ndarray, np.ndarray]:
    if use_group and groups is not None:
        g = groups[train_indices]
        if len(np.unique(g)) >= 3:
            splitter = GroupShuffleSplit(n_splits=1, test_size=dev_size, random_state=seed)
            inner_tr_rel, inner_dev_rel = next(splitter.split(np.zeros(len(train_indices)), groups=g))
            return train_indices[inner_tr_rel], train_indices[inner_dev_rel]
    inner_tr, inner_dev = train_test_split(train_indices, test_size=dev_size, random_state=seed, shuffle=True)
    return np.asarray(inner_tr), np.asarray(inner_dev)


def extract_gated_features(
    model: nn.Module,
    Xt_s: np.ndarray,
    Xa_s: np.ndarray,
    indices: np.ndarray,
    device: str,
    batch_size: int = 256,
) -> Tuple[np.ndarray, float]:
    """
    Extract z_fused from the trained gated-fusion network.

    Important:
    - The neural network is used only as a feature learner / alignment learner.
    - Final score prediction is done by RidgeCV on z_fused, not by the MLP regressor.
    """
    model.eval()
    indices = np.asarray(indices)
    feats = []
    gate_means = []

    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start:start + batch_size]
            b_xt = torch.from_numpy(Xt_s[batch_idx]).to(device)
            b_xa = torch.from_numpy(Xa_s[batch_idx]).to(device)

            # Existing model.forward returns:
            # pred_from_aux_mlp, normalized_text_feature, normalized_audio_feature, gate
            _, zt, za, gate = model(b_xt, b_xa)
            zf = gate * zt + (1.0 - gate) * za

            feats.append(zf.detach().cpu().numpy())
            gate_means.append(float(gate.detach().cpu().numpy().mean()))

    return np.concatenate(feats, axis=0), float(np.mean(gate_means))


def run_neural_gated_fusion(
    Xt: np.ndarray,
    Xa: np.ndarray,
    y: np.ndarray,
    splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    groups: Optional[np.ndarray],
    use_group: bool,
    alignment: str = "cosine",
    seed: int = 42,
    device: str = "auto",
    proj_dim: int = 128,
    hidden_dim: int = 128,
    dropout: float = 0.20,
    batch_size: int = 64,
    epochs: int = 300,
    patience: int = 35,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    lambda_align: float = 0.10,
    temperature: float = 0.07,
) -> CVResult:
    """
    F/G Ridge version.

    Difference from the original F/G:
    - Original version: neural gated fusion -> MLP regressor directly predicts score.
    - This version: neural gated fusion learns z_fused first, then RidgeCV predicts score from z_fused.

    Training still keeps the auxiliary MLP regression head to make the projector/gate supervised.
    But final validation prediction is NOT produced by the MLP head; it is produced by RidgeCV.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for F/G neural methods. Please install torch or skip methods F,G.")

    alignment = alignment.lower()
    assert alignment in {"cosine", "clip"}

    method_name = (
        "F_cosine_alignment_gated_feature_ridge"
        if alignment == "cosine"
        else "G_clip_alignment_gated_feature_ridge"
    )

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(seed)

    preds = np.zeros(len(y), dtype=np.float32)
    fold_rows = []

    for fold, (tr, va) in enumerate(splits, start=1):
        set_seed(seed + fold)
        inner_tr, inner_dev = make_inner_train_dev_indices(np.asarray(tr), groups, seed + fold, use_group)

        # Fit scalers only on the outer training fold to avoid leakage.
        st = StandardScaler().fit(Xt[tr])
        sa = StandardScaler().fit(Xa[tr])
        Xt_s = st.transform(Xt).astype(np.float32)
        Xa_s = sa.transform(Xa).astype(np.float32)

        # The auxiliary MLP head is trained on normalized y for stable optimization.
        y_mean = float(np.mean(y[tr]))
        y_std = float(np.std(y[tr]) + 1e-8)
        y_norm = ((y - y_mean) / y_std).astype(np.float32)

        model = GatedFusionRegressor(
            text_in_dim=Xt.shape[1],
            audio_in_dim=Xa.shape[1],
            proj_dim=proj_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

        train_ds = TensorDataset(
            torch.from_numpy(Xt_s[inner_tr]),
            torch.from_numpy(Xa_s[inner_tr]),
            torch.from_numpy(y_norm[inner_tr]),
        )
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

        dev_xt = torch.from_numpy(Xt_s[inner_dev]).to(device)
        dev_xa = torch.from_numpy(Xa_s[inner_dev]).to(device)
        dev_y = torch.from_numpy(y_norm[inner_dev]).to(device)

        best_state = None
        best_dev = float("inf")
        bad = 0
        best_epoch = 0

        for ep in range(1, epochs + 1):
            model.train()
            for b_xt, b_xa, b_y in train_loader:
                b_xt, b_xa, b_y = b_xt.to(device), b_xa.to(device), b_y.to(device)
                opt.zero_grad(set_to_none=True)

                aux_pred, zt, za, _ = model(b_xt, b_xa)

                # Auxiliary supervised loss. This is only for learning better z_fused.
                # Final prediction will be produced by RidgeCV below.
                reg = F.mse_loss(aux_pred, b_y)

                if alignment == "cosine":
                    align = cosine_alignment_loss(zt, za)
                else:
                    align = clip_loss(zt, za, temperature=temperature)

                loss = reg + lambda_align * align
                loss.backward()
                opt.step()

            # Early stopping still uses the auxiliary MLP dev loss because RidgeCV is fitted after feature learning.
            model.eval()
            with torch.no_grad():
                dev_pred, _, _, _ = model(dev_xt, dev_xa)
                dev_loss = float(F.mse_loss(dev_pred, dev_y).detach().cpu())

            if dev_loss < best_dev - 1e-6:
                best_dev = dev_loss
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
            if bad >= patience:
                break

        if best_state is not None:
            model.load_state_dict(best_state)

        # Extract gated fusion features.
        # RidgeCV is fitted only on the outer training fold and evaluated on the outer validation fold.
        Ztr, gate_mean_train = extract_gated_features(model, Xt_s, Xa_s, np.asarray(tr), device, batch_size=256)
        Zva, gate_mean_val = extract_gated_features(model, Xt_s, Xa_s, np.asarray(va), device, batch_size=256)

        ridge = fit_ridge(Ztr, y[tr])
        p = ridge.predict(Zva)

        preds[va] = p
        row = {
            "fold": fold,
            **calc_metrics(y[va], p),
            "best_epoch": best_epoch,
            "best_dev_mse_normalized_aux_mlp": best_dev,
            "ridge_alpha_on_gated_features": float(ridge.alpha_),
            "gate_mean_train": gate_mean_train,
            "gate_mean_val": gate_mean_val,
        }
        fold_rows.append(row)

    return CVResult(
        method_name,
        preds,
        fold_rows,
        {
            "alignment": alignment,
            "device": device,
            "final_predictor": "RidgeCV_on_gated_features",
            "auxiliary_training_head": "MLP_regressor_used_only_for_feature_learning",
        },
    )



# -----------------------------
# I: supervised Linear projection to fixed 768 + concat
# -----------------------------

class LinearProjectionFusionRegressor(nn.Module):
    """Fold-local trainable projection: text_dim->proj_dim and audio_dim->proj_dim.

    This model is trained inside each outer training fold only. The validation fold is
    never used to fit scaler, projection layers, early-stopping dev set, or regressor.
    """
    def __init__(self, text_in_dim: int, audio_in_dim: int, proj_dim: int = 768, hidden_dim: int = 256, dropout: float = 0.20):
        super().__init__()
        self.text_proj = nn.Linear(text_in_dim, proj_dim)
        self.audio_proj = nn.Linear(audio_in_dim, proj_dim)
        self.regressor = nn.Sequential(
            nn.LayerNorm(proj_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(proj_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, xt: torch.Tensor, xa: torch.Tensor):
        zt = self.text_proj(xt)
        za = self.audio_proj(xa)
        z = torch.cat([zt, za], dim=1)
        pred = self.regressor(z).squeeze(1)
        return pred, zt, za


def run_linear768_projection_concat(
    Xt: np.ndarray,
    Xa: np.ndarray,
    y: np.ndarray,
    splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    groups: Optional[np.ndarray],
    use_group: bool,
    seed: int = 42,
    device: str = "auto",
    linear_proj_dim: int = 768,
    hidden_dim: int = 256,
    dropout: float = 0.20,
    batch_size: int = 64,
    epochs: int = 300,
    patience: int = 35,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
) -> CVResult:
    if torch is None:
        raise RuntimeError("PyTorch is required for I_linear768_concat. Please install torch.")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(seed)

    method_name = f"I_linear{linear_proj_dim}_concat"
    preds = np.zeros(len(y), dtype=np.float32)
    fold_rows = []

    for fold, (tr, va) in enumerate(splits, start=1):
        set_seed(seed + fold)
        inner_tr, inner_dev = make_inner_train_dev_indices(np.asarray(tr), groups, seed + fold, use_group)

        # Fit scalers on this fold's outer training set only. No validation leakage.
        st = StandardScaler().fit(Xt[tr])
        sa = StandardScaler().fit(Xa[tr])
        Xt_s = st.transform(Xt).astype(np.float32)
        Xa_s = sa.transform(Xa).astype(np.float32)

        # Normalize y using this fold's outer training labels only.
        y_mean = float(np.mean(y[tr]))
        y_std = float(np.std(y[tr]) + 1e-8)
        y_norm = ((y - y_mean) / y_std).astype(np.float32)

        model = LinearProjectionFusionRegressor(
            text_in_dim=Xt.shape[1], audio_in_dim=Xa.shape[1],
            proj_dim=linear_proj_dim, hidden_dim=hidden_dim, dropout=dropout,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

        train_ds = TensorDataset(
            torch.from_numpy(Xt_s[inner_tr]),
            torch.from_numpy(Xa_s[inner_tr]),
            torch.from_numpy(y_norm[inner_tr]),
        )
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

        dev_xt = torch.from_numpy(Xt_s[inner_dev]).to(device)
        dev_xa = torch.from_numpy(Xa_s[inner_dev]).to(device)
        dev_y = torch.from_numpy(y_norm[inner_dev]).to(device)

        best_state = None
        best_dev = float("inf")
        bad = 0
        best_epoch = 0

        for ep in range(1, epochs + 1):
            model.train()
            for b_xt, b_xa, b_y in train_loader:
                b_xt, b_xa, b_y = b_xt.to(device), b_xa.to(device), b_y.to(device)
                opt.zero_grad(set_to_none=True)
                pred, _, _ = model(b_xt, b_xa)
                loss = F.mse_loss(pred, b_y)
                loss.backward()
                opt.step()

            model.eval()
            with torch.no_grad():
                dev_pred, _, _ = model(dev_xt, dev_xa)
                dev_loss = float(F.mse_loss(dev_pred, dev_y).detach().cpu())
            if dev_loss < best_dev - 1e-6:
                best_dev = dev_loss
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
            if bad >= patience:
                break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        va_xt = torch.from_numpy(Xt_s[va]).to(device)
        va_xa = torch.from_numpy(Xa_s[va]).to(device)
        with torch.no_grad():
            p_norm, zt_va, za_va = model(va_xt, va_xa)
            p = p_norm.detach().cpu().numpy() * y_std + y_mean
        preds[va] = p
        fold_rows.append({
            "fold": fold,
            **calc_metrics(y[va], p),
            "best_epoch": best_epoch,
            "best_dev_mse_normalized": best_dev,
            "linear_proj_dim_text": linear_proj_dim,
            "linear_proj_dim_audio": linear_proj_dim,
            "fused_dim": linear_proj_dim * 2,
        })

    return CVResult(method_name, preds, fold_rows, {
        "linear_proj_dim": linear_proj_dim,
        "fused_dim": linear_proj_dim * 2,
        "device": device,
    })

# -----------------------------
# H: late fusion
# -----------------------------


def fit_predict_single_ridge(
    X: np.ndarray,
    y: np.ndarray,
    tr: np.ndarray,
    va: np.ndarray,
) -> Tuple[np.ndarray, RidgeCV, StandardScaler]:
    sc = StandardScaler().fit(X[tr])
    Xtr = sc.transform(X[tr])
    Xva = sc.transform(X[va])
    model = fit_ridge(Xtr, y[tr])
    return model.predict(Xva), model, sc


def choose_late_fusion_alpha(
    Xt: np.ndarray,
    Xa: np.ndarray,
    y: np.ndarray,
    train_indices: np.ndarray,
    groups: Optional[np.ndarray],
    seed: int,
    use_group: bool,
    inner_splits: int = 5,
) -> float:
    oof_t = np.zeros(len(train_indices), dtype=np.float32)
    oof_a = np.zeros(len(train_indices), dtype=np.float32)
    pos = {idx: i for i, idx in enumerate(train_indices)}
    splits = get_inner_splits(train_indices, groups, inner_splits, seed, use_group)
    for itr, iva in splits:
        pt, _, _ = fit_predict_single_ridge(Xt, y, itr, iva)
        pa, _, _ = fit_predict_single_ridge(Xa, y, itr, iva)
        for raw_idx, val in zip(iva, pt):
            oof_t[pos[raw_idx]] = val
        for raw_idx, val in zip(iva, pa):
            oof_a[pos[raw_idx]] = val
    y_train = y[train_indices]
    best_alpha, best_score = 0.5, float("inf")
    for alpha in np.linspace(0.0, 1.0, 101):
        pred = alpha * oof_t + (1.0 - alpha) * oof_a
        score = rmse(y_train, pred)
        if score < best_score:
            best_score = score
            best_alpha = float(alpha)
    return best_alpha


def run_late_fusion(
    Xt: np.ndarray,
    Xa: np.ndarray,
    y: np.ndarray,
    splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    groups: Optional[np.ndarray],
    seed: int,
    use_group: bool,
    method_name: str = "H_late_fusion_ridge",
) -> CVResult:
    preds = np.zeros(len(y), dtype=np.float32)
    fold_rows = []
    alphas = []
    for fold, (tr, va) in enumerate(splits, start=1):
        alpha = choose_late_fusion_alpha(Xt, Xa, y, np.asarray(tr), groups, seed + fold, use_group)
        pt, mt, _ = fit_predict_single_ridge(Xt, y, tr, va)
        pa, ma, _ = fit_predict_single_ridge(Xa, y, tr, va)
        p = alpha * pt + (1.0 - alpha) * pa
        preds[va] = p
        alphas.append(alpha)
        row = {
            "fold": fold,
            **calc_metrics(y[va], p),
            "late_alpha_text": alpha,
            "late_alpha_audio": 1.0 - alpha,
            "text_alpha_ridge": float(mt.alpha_),
            "audio_alpha_ridge": float(ma.alpha_),
        }
        fold_rows.append(row)
    return CVResult(method_name, preds, fold_rows, {"mean_late_alpha_text": float(np.mean(alphas))})


# -----------------------------
# Main experiment loop
# -----------------------------


def run_one_method(
    method: str,
    Xt: np.ndarray,
    Xa: np.ndarray,
    y: np.ndarray,
    splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    groups: Optional[np.ndarray],
    args: argparse.Namespace,
) -> CVResult:
    method = method.upper()
    if method == "C":
        return run_direct_concat(Xt, Xa, y, splits)
    if method == "D":
        return run_pca_concat(Xt, Xa, y, splits, pca_dim=args.pca_dim)
    if method in {"E", "E_CCA"}:
        return run_linear_alignment_concat(
            Xt, Xa, y, splits, aligner_type="cca", pre_pca_dim=args.pre_pca_dim, align_dim=args.align_dim
        )
    if method == "E_PLS":
        return run_linear_alignment_concat(
            Xt, Xa, y, splits, aligner_type="pls", pre_pca_dim=args.pre_pca_dim, align_dim=args.align_dim
        )
    if method == "F":
        return run_neural_gated_fusion(
            Xt, Xa, y, splits, groups=groups, use_group=args.use_group,
            alignment="cosine", seed=args.seed, device=args.device,
            proj_dim=args.proj_dim, hidden_dim=args.hidden_dim, dropout=args.dropout,
            batch_size=args.batch_size, epochs=args.epochs, patience=args.patience,
            lr=args.lr, weight_decay=args.weight_decay, lambda_align=args.lambda_align,
            temperature=args.temperature,
        )
    if method == "G":
        return run_neural_gated_fusion(
            Xt, Xa, y, splits, groups=groups, use_group=args.use_group,
            alignment="clip", seed=args.seed, device=args.device,
            proj_dim=args.proj_dim, hidden_dim=args.hidden_dim, dropout=args.dropout,
            batch_size=args.batch_size, epochs=args.epochs, patience=args.patience,
            lr=args.lr, weight_decay=args.weight_decay, lambda_align=args.lambda_align,
            temperature=args.temperature,
        )
    if method == "I":
        return run_linear768_projection_concat(
            Xt, Xa, y, splits, groups=groups, use_group=args.use_group,
            seed=args.seed, device=args.device, linear_proj_dim=args.linear_proj_dim,
            hidden_dim=args.hidden_dim, dropout=args.dropout, batch_size=args.batch_size,
            epochs=args.epochs, patience=args.patience, lr=args.lr, weight_decay=args.weight_decay,
        )
    if method == "H":
        return run_late_fusion(Xt, Xa, y, splits, groups=groups, seed=args.seed, use_group=args.use_group)
    raise ValueError(f"Unknown method: {method}")


def parse_methods(methods_str: str) -> List[str]:
    if methods_str.strip().lower() == "all":
        return ["C", "D", "E_CCA", "E_PLS", "F", "G", "H", "I"]
    return [m.strip() for m in methods_str.split(",") if m.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()

    # New extracted data package path. This folder should directly contain text/ and audio/.
    package_root = Path(r"D:\D_project\Data\embedding_true\fusion_raw_encoder_embeddings_20260519_211528\fusion_raw_encoder_embeddings_20260519_211528")
    result_root = Path(r"D:\D_project\Data\embedding_true\fusion_results")
    parser.add_argument("--text_root", type=Path, default=package_root / "text")
    parser.add_argument("--audio_root", type=Path, default=package_root / "audio")
    parser.add_argument("--out_dir", type=Path, default=result_root / "G_clip_gated_ridge")
    parser.add_argument("--methods", type=str, default="G")
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_group", action="store_true", help="Disable GroupKFold by person.")
    parser.add_argument("--fold_split", type=Path, default=package_root / "fold_split_5fold_seed42.csv",
                        help="Official fixed split CSV. fold==k is validation; fold!=k is training. Use 'none' to fall back to KFold/GroupKFold.")
    parser.add_argument("--common_index", type=Path, default=package_root / "common_raw_embedding_index.csv",
                        help="Common row index CSV used for output/checking. Must match embedding row order.")

    # Classical method hyperparameters
    parser.add_argument("--pca_dim", type=int, default=64)
    parser.add_argument("--pre_pca_dim", type=int, default=128)
    parser.add_argument("--align_dim", type=int, default=32)

    # Neural method hyperparameters
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--proj_dim", type=int, default=768)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=35)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--lambda_align", type=float, default=0.10)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--linear_proj_dim", type=int, default=768, help="Projection dimension for Method I: text/audio Linear -> this dim before concat.")

    args = parser.parse_args()
    if isinstance(args.fold_split, str) and args.fold_split.lower() in {"none", "null", ""}:
        args.fold_split = None
    if isinstance(args.common_index, str) and args.common_index.lower() in {"none", "null", ""}:
        args.common_index = None
    args.use_group = not args.no_group
    set_seed(args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Directly read already-extracted embedding folders.
    # Expected structure: each model subfolder contains raw_encoder_embeddings.npy and raw_embedding_index.csv.
    text_root = args.text_root
    audio_root = args.audio_root

    if not text_root.exists():
        raise FileNotFoundError(f"Text embedding folder not found: {text_root}")
    if not audio_root.exists():
        raise FileNotFoundError(f"Audio embedding folder not found: {audio_root}")

    text_models = discover_embedding_models(text_root)
    audio_models = discover_embedding_models(audio_root)
    if not text_models:
        raise RuntimeError(f"No text embedding models found under {text_root}")
    if not audio_models:
        raise RuntimeError(f"No audio embedding models found under {audio_root}")

    print(f"Found {len(text_models)} text models:", ", ".join(text_models.keys()))
    print(f"Found {len(audio_models)} audio models:", ", ".join(audio_models.keys()))

    # Load all arrays once.
    loaded_text = {name: load_model_data(info) for name, info in text_models.items()}
    loaded_audio = {name: load_model_data(info) for name, info in audio_models.items()}

    # Use the first text/audio index to define y/groups. Alignment is checked per pair below too.
    _, first_text_idx = next(iter(loaded_text.values()))
    _, first_audio_idx = next(iter(loaded_audio.values()))
    y, groups, base_index = check_and_prepare_index(first_text_idx, first_audio_idx)

    # Prefer the official fixed 5-fold split. This is important because the embeddings
    # are raw encoder outputs and their row order is already aligned with fold_split_5fold_seed42.csv.
    if args.common_index is not None:
        common_index_path = Path(args.common_index)
        if common_index_path.exists():
            common_index = pd.read_csv(common_index_path)
            if len(common_index) != len(y):
                raise ValueError(f"Common index rows {len(common_index)} != embedding rows {len(y)}")
            check_cols = [c for c in ["row_index", "person", "group", "orig_id", "score"] if c in common_index.columns and c in base_index.columns]
            for c in check_cols:
                if not np.array_equal(common_index[c].to_numpy(), base_index[c].to_numpy()):
                    raise ValueError(f"Common index column '{c}' does not match model index row-by-row.")
            base_cols = [c for c in ["row_index", "person", "group", "orig_id", "score"] if c in common_index.columns]
            base_index = common_index[base_cols].copy()
        else:
            raise FileNotFoundError(f"Common index file not found: {common_index_path}")

    methods = parse_methods(args.methods)
    splits_fixed, split_df = load_fixed_fold_splits(args.fold_split, len(y))
    if splits_fixed is not None:
        splits = splits_fixed
        if "fold" in split_df.columns:
            base_index["official_fold"] = split_df["fold"].to_numpy()
        print(f"Using official fixed fold split: {args.fold_split} | folds={sorted(pd.unique(split_df['fold']))}")
    else:
        splits = get_outer_splits(y, groups, args.n_splits, args.seed, args.use_group)
        print("Using generated KFold/GroupKFold splits because --fold_split is none.")

    summary_rows: List[Dict] = []
    fold_rows_all: List[Dict] = []
    pred_rows_all: List[pd.DataFrame] = []

    config = vars(args).copy()
    config["text_root"] = str(text_root)
    config["audio_root"] = str(audio_root)
    config["fold_split"] = str(args.fold_split) if args.fold_split is not None else None
    config["common_index"] = str(args.common_index) if args.common_index is not None else None
    config["text_models"] = list(text_models.keys())
    config["audio_models"] = list(audio_models.keys())
    config["methods"] = methods
    with open(args.out_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2, default=str)

    total = len(text_models) * len(audio_models) * len(methods)
    done = 0
    t0 = time.time()

    for text_name, (Xt, text_idx) in loaded_text.items():
        for audio_name, (Xa, audio_idx) in loaded_audio.items():
            # pair-level safety check
            y_pair, groups_pair, _ = check_and_prepare_index(text_idx, audio_idx)
            if not np.allclose(y, y_pair):
                raise ValueError(f"Score mismatch for pair {text_name} × {audio_name}")
            if Xt.shape[0] != Xa.shape[0] or Xt.shape[0] != len(y):
                raise ValueError(f"Shape mismatch for pair {text_name} × {audio_name}: {Xt.shape}, {Xa.shape}, y={len(y)}")

            for method in methods:
                done += 1
                print(f"[{done}/{total}] {method} | text={text_name} | audio={audio_name}", flush=True)
                try:
                    result = run_one_method(method, Xt, Xa, y, splits, groups_pair, args)
                    metrics = calc_metrics(y, result.y_pred)
                    row = {
                        "method": result.method,
                        "method_code": method,
                        "text_model": text_name,
                        "audio_model": audio_name,
                        **metrics,
                        **result.extra,
                    }
                    summary_rows.append(row)

                    for fr in result.fold_rows:
                        fold_rows_all.append({
                            "method": result.method,
                            "method_code": method,
                            "text_model": text_name,
                            "audio_model": audio_name,
                            **fr,
                        })

                    pred_df = base_index.copy()
                    pred_df.insert(0, "method", result.method)
                    pred_df.insert(1, "method_code", method)
                    pred_df.insert(2, "text_model", text_name)
                    pred_df.insert(3, "audio_model", audio_name)
                    pred_df["y_true"] = y
                    pred_df["y_pred"] = result.y_pred
                    pred_rows_all.append(pred_df)

                except Exception as e:
                    print(f"ERROR: {method} | {text_name} | {audio_name}: {repr(e)}", flush=True)
                    summary_rows.append({
                        "method": method,
                        "method_code": method,
                        "text_model": text_name,
                        "audio_model": audio_name,
                        "error": repr(e),
                    })

                # save incrementally, so long neural runs are not lost.
                pd.DataFrame(summary_rows).to_csv(args.out_dir / "summary_metrics.csv", index=False, encoding="utf-8-sig")
                pd.DataFrame(fold_rows_all).to_csv(args.out_dir / "fold_metrics.csv", index=False, encoding="utf-8-sig")
                if pred_rows_all:
                    pd.concat(pred_rows_all, ignore_index=True).to_csv(
                        args.out_dir / "predictions.csv", index=False, encoding="utf-8-sig"
                    )

    elapsed = time.time() - t0
    print(f"Done. Elapsed: {elapsed/60:.1f} min")
    print(f"Results saved to: {args.out_dir}")

    # Show top results in console.
    summary = pd.DataFrame(summary_rows)
    if "rmse" in summary.columns:
        cols = [c for c in ["method", "text_model", "audio_model", "rmse", "mae", "pearson", "spearman", "r2"] if c in summary.columns]
        print("\nTop 20 by RMSE:")
        print(summary.dropna(subset=["rmse"]).sort_values("rmse")[cols].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
