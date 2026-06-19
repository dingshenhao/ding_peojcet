#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run 44 fusion experiments from fusion55 raw embedding package, excluding SigLIP2.

Package root example on Windows:
  D:\\D_project\\Data\\fusion55_raw_embeddings_only_20260601_143014

Expected package structure:
  data_root/
    fusion55_task_embeddings.zip
    fold_split_5fold_seed42_complete_tasks_232.csv
    task_availability_complete_tasks_232.csv
    README.md
    handoff_metadata.json

Inside fusion55_task_embeddings.zip:
  schemes/<method>__<combo>/scheme_data.npz

This script runs:
  11 task combinations × 4 methods = 44 experiments

Methods used:
  C        : direct concat + StandardScaler + RidgeCV
  E_PLS    : StandardScaler + PCA + PLSCanonical alignment + concat + RidgeCV
  F        : cosine alignment + gated fusion + MLP regressor directly predicts score
  G_Ridge  : CLIP alignment + gated fusion feature + RidgeCV predicts score

Skipped:
  L_siglip2_soft_token_t4_a4

Strict no-leakage rule:
  For each fold k:
    train = fold != k
    val   = fold == k
  Every scaler / PCA / PLS / neural model / RidgeCV is fitted only on train rows.
  Validation rows are only transformed and predicted.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
import time
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from sklearn.cross_decomposition import PLSCanonical
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

try:
    from scipy.stats import pearsonr, spearmanr
except Exception:
    pearsonr = None
    spearmanr = None

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fnn
    from torch.utils.data import DataLoader, TensorDataset
except Exception:
    torch = None
    nn = None
    Fnn = None
    DataLoader = None
    TensorDataset = None

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


TASK_COMBOS_DEFAULT = [
    "AB", "AC", "AD", "BC", "BD", "CD",
    "ABC", "ABD", "ACD", "BCD", "ABCD",
]

METHODS_DEFAULT = ["F", "E_PLS", "C", "G_Ridge"]

SKIPPED_METHODS = {"L_siglip2_soft_token_t4_a4"}


# -----------------------------
# Metrics and utilities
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


def fit_ridge(X_train: np.ndarray, y_train: np.ndarray) -> RidgeCV:
    # RidgeCV chooses alpha using training fold data only.
    alphas = np.logspace(-4, 4, 25)
    model = RidgeCV(alphas=alphas)
    model.fit(X_train, y_train)
    return model


def safe_n_components(requested: int, n_train: int, n_features: int, min_keep: int = 2) -> int:
    return int(max(min_keep, min(requested, n_train - 1, n_features)))


def load_fixed_fold_splits_from_fold_array(fold: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
    fold = np.asarray(fold)
    splits = []
    for f in sorted(pd.unique(fold)):
        va = np.where(fold == f)[0]
        tr = np.where(fold != f)[0]
        if len(va) == 0 or len(tr) == 0:
            raise ValueError(f"Invalid fold={f}: train={len(tr)}, val={len(va)}")
        splits.append((tr, va))
    return splits


def make_inner_train_dev_indices(train_indices: np.ndarray, seed: int, dev_size: float) -> Tuple[np.ndarray, np.ndarray]:
    inner_tr, inner_dev = train_test_split(
        train_indices,
        test_size=dev_size,
        random_state=seed,
        shuffle=True,
    )
    return np.asarray(inner_tr), np.asarray(inner_dev)


@dataclass
class CVResult:
    method: str
    y_pred: np.ndarray
    fold_rows: List[Dict]
    extra: Dict


@dataclass
class SchemeData:
    Xt: np.ndarray
    Xa: np.ndarray
    y: np.ndarray
    fold: np.ndarray
    rows: Optional[pd.DataFrame]
    metadata: Dict


# -----------------------------
# Load data
# -----------------------------

def find_task_zip(data_root: Path) -> Path:
    data_root = Path(data_root)

    candidates = [
        data_root / "fusion55_task_embeddings.zip",
    ]

    for c in candidates:
        if c.exists():
            return c

    matches = list(data_root.rglob("fusion55_task_embeddings.zip"))
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise RuntimeError(
            "Found multiple fusion55_task_embeddings.zip files. "
            "Please set --data_root to the folder that directly contains the right one."
        )
    raise FileNotFoundError(f"Cannot find fusion55_task_embeddings.zip under: {data_root}")


def load_scheme(inner_zip: zipfile.ZipFile, method: str, combo: str) -> SchemeData:
    scheme_dir = f"schemes/{method}__{combo}"
    npz_name = f"{scheme_dir}/scheme_data.npz"
    rows_name = f"{scheme_dir}/rows.csv"
    meta_name = f"{scheme_dir}/metadata.json"

    if npz_name not in inner_zip.namelist():
        raise FileNotFoundError(f"Cannot find {npz_name} in fusion55_task_embeddings.zip")

    with np.load(io.BytesIO(inner_zip.read(npz_name)), allow_pickle=False) as data:
        # These keys are defined by your package handoff.
        Xt = data["text_raw_encoder_embeddings"].astype(np.float32)
        Xa = data["audio_task_combo_raw_encoder_embeddings"].astype(np.float32)
        y = data["score"].astype(np.float32)
        fold = data["fold"].astype(int)

    rows = None
    if rows_name in inner_zip.namelist():
        rows = pd.read_csv(io.BytesIO(inner_zip.read(rows_name)))

    metadata = {}
    if meta_name in inner_zip.namelist():
        metadata = json.loads(inner_zip.read(meta_name).decode("utf-8"))

    n = len(y)
    if len(Xt) != n or len(Xa) != n or len(fold) != n:
        raise ValueError(
            f"Length mismatch in {npz_name}: Xt={Xt.shape}, Xa={Xa.shape}, "
            f"y={y.shape}, fold={fold.shape}"
        )

    return SchemeData(Xt=Xt, Xa=Xa, y=y, fold=fold, rows=rows, metadata=metadata)


def validate_scheme_alignment(first: Optional[SchemeData], current: SchemeData, method: str, combo: str) -> None:
    if first is None:
        return
    if len(first.y) != len(current.y):
        raise ValueError(f"Sample count mismatch at {method}__{combo}")
    if not np.allclose(first.y, current.y):
        raise ValueError(f"Score mismatch at {method}__{combo}; package schemes are not row-aligned.")
    if not np.array_equal(first.fold, current.fold):
        raise ValueError(f"Fold mismatch at {method}__{combo}; all schemes must use the same fixed fold.")


# -----------------------------
# Method C
# -----------------------------

def run_c_direct_concat_ridge(Xt: np.ndarray, Xa: np.ndarray, y: np.ndarray, fold: np.ndarray) -> CVResult:
    splits = load_fixed_fold_splits_from_fold_array(fold)
    preds = np.zeros(len(y), dtype=np.float32)
    fold_rows = []

    for fold_id, (tr, va) in enumerate(splits, start=1):
        st = StandardScaler().fit(Xt[tr])
        sa = StandardScaler().fit(Xa[tr])

        Xtr = np.concatenate([st.transform(Xt[tr]), sa.transform(Xa[tr])], axis=1)
        Xva = np.concatenate([st.transform(Xt[va]), sa.transform(Xa[va])], axis=1)

        model = fit_ridge(Xtr, y[tr])
        p = model.predict(Xva)
        preds[va] = p

        fold_rows.append({
            "fold": fold_id,
            **calc_metrics(y[va], p),
            "ridge_alpha": float(model.alpha_),
        })

    return CVResult("C_direct_concat_ridge", preds, fold_rows, {"final_predictor": "RidgeCV"})


# -----------------------------
# Method E_PLS
# -----------------------------

def run_e_pls_align_concat_ridge(
    Xt: np.ndarray,
    Xa: np.ndarray,
    y: np.ndarray,
    fold: np.ndarray,
    pre_pca_dim: int,
    align_dim: int,
) -> CVResult:
    splits = load_fixed_fold_splits_from_fold_array(fold)
    preds = np.zeros(len(y), dtype=np.float32)
    fold_rows = []

    for fold_id, (tr, va) in enumerate(splits, start=1):
        st = StandardScaler().fit(Xt[tr])
        sa = StandardScaler().fit(Xa[tr])

        Xt_tr_s, Xt_va_s = st.transform(Xt[tr]), st.transform(Xt[va])
        Xa_tr_s, Xa_va_s = sa.transform(Xa[tr]), sa.transform(Xa[va])

        nt = safe_n_components(pre_pca_dim, len(tr), Xt.shape[1])
        na = safe_n_components(pre_pca_dim, len(tr), Xa.shape[1])

        pt = PCA(n_components=nt, random_state=0).fit(Xt_tr_s)
        pa = PCA(n_components=na, random_state=0).fit(Xa_tr_s)

        Ttr, Tva = pt.transform(Xt_tr_s), pt.transform(Xt_va_s)
        Atr, Ava = pa.transform(Xa_tr_s), pa.transform(Xa_va_s)

        nc = safe_n_components(align_dim, len(tr), min(Ttr.shape[1], Atr.shape[1]))
        pls = PLSCanonical(n_components=nc, scale=False, max_iter=2000)

        Zt_tr, Za_tr = pls.fit_transform(Ttr, Atr)
        Zt_va, Za_va = pls.transform(Tva, Ava)

        Xtr = np.concatenate([Zt_tr, Za_tr], axis=1)
        Xva = np.concatenate([Zt_va, Za_va], axis=1)

        model = fit_ridge(Xtr, y[tr])
        p = model.predict(Xva)
        preds[va] = p

        fold_rows.append({
            "fold": fold_id,
            **calc_metrics(y[va], p),
            "ridge_alpha": float(model.alpha_),
            "pre_pca_dim_text": nt,
            "pre_pca_dim_audio": na,
            "align_dim": nc,
        })

    return CVResult(
        "E_PLS_align_concat_ridge",
        preds,
        fold_rows,
        {"pre_pca_dim": pre_pca_dim, "align_dim": align_dim, "final_predictor": "RidgeCV"},
    )


# -----------------------------
# Method F and G_Ridge
# -----------------------------

class GatedFusionRegressor(nn.Module):
    def __init__(self, text_in_dim: int, audio_in_dim: int, proj_dim: int, hidden_dim: int, dropout: float):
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

        zt_n = Fnn.normalize(zt, p=2, dim=1)
        za_n = Fnn.normalize(za, p=2, dim=1)

        gate = self.gate(torch.cat([zt_n, za_n], dim=1))
        zf = gate * zt_n + (1.0 - gate) * za_n
        pred = self.regressor(zf).squeeze(1)
        return pred, zt_n, za_n, gate


def cosine_alignment_loss(zt: torch.Tensor, za: torch.Tensor) -> torch.Tensor:
    return (1.0 - torch.sum(zt * za, dim=1)).mean()


def clip_loss(zt: torch.Tensor, za: torch.Tensor, temperature: float) -> torch.Tensor:
    logits = (zt @ za.T) / temperature
    labels = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (Fnn.cross_entropy(logits, labels) + Fnn.cross_entropy(logits.T, labels))


def extract_gated_features(
    model: nn.Module,
    Xt_s: np.ndarray,
    Xa_s: np.ndarray,
    indices: np.ndarray,
    device: str,
    batch_size: int,
) -> Tuple[np.ndarray, float]:
    model.eval()
    feats = []
    gate_means = []

    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            idx = indices[start:start + batch_size]
            b_xt = torch.from_numpy(Xt_s[idx]).to(device)
            b_xa = torch.from_numpy(Xa_s[idx]).to(device)
            _, zt, za, gate = model(b_xt, b_xa)
            zf = gate * zt + (1.0 - gate) * za
            feats.append(zf.detach().cpu().numpy())
            gate_means.append(float(gate.detach().cpu().numpy().mean()))

    return np.concatenate(feats, axis=0), float(np.mean(gate_means))


def run_neural_gated_fusion(
    Xt: np.ndarray,
    Xa: np.ndarray,
    y: np.ndarray,
    fold: np.ndarray,
    alignment: str,
    final_predictor: str,
    seed: int,
    device: str,
    proj_dim: int,
    hidden_dim: int,
    dropout: float,
    batch_size: int,
    eval_batch_size: int,
    epochs: int,
    patience: int,
    lr: float,
    weight_decay: float,
    lambda_align: float,
    temperature: float,
    inner_dev_size: float,
) -> CVResult:
    if torch is None:
        raise RuntimeError("PyTorch is required for F and G_Ridge. Please install torch.")

    alignment = alignment.lower()
    if alignment not in {"cosine", "clip"}:
        raise ValueError("alignment must be cosine or clip")
    if final_predictor not in {"mlp", "ridge"}:
        raise ValueError("final_predictor must be mlp or ridge")

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    splits = load_fixed_fold_splits_from_fold_array(fold)
    preds = np.zeros(len(y), dtype=np.float32)
    fold_rows = []

    for fold_id, (tr, va) in enumerate(splits, start=1):
        set_seed(seed + fold_id)

        inner_tr, inner_dev = make_inner_train_dev_indices(
            np.asarray(tr),
            seed=seed + fold_id,
            dev_size=inner_dev_size,
        )

        # Fit scalers only on outer train fold.
        st = StandardScaler().fit(Xt[tr])
        sa = StandardScaler().fit(Xa[tr])
        Xt_s = st.transform(Xt).astype(np.float32)
        Xa_s = sa.transform(Xa).astype(np.float32)

        # Normalize y only using outer training labels.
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
        best_epoch = 0
        bad = 0

        for ep in range(1, epochs + 1):
            model.train()
            for b_xt, b_xa, b_y in train_loader:
                b_xt = b_xt.to(device)
                b_xa = b_xa.to(device)
                b_y = b_y.to(device)

                opt.zero_grad(set_to_none=True)

                aux_pred, zt, za, _ = model(b_xt, b_xa)
                reg_loss = Fnn.mse_loss(aux_pred, b_y)

                if alignment == "cosine":
                    align_loss = cosine_alignment_loss(zt, za)
                else:
                    align_loss = clip_loss(zt, za, temperature=temperature)

                loss = reg_loss + lambda_align * align_loss
                loss.backward()
                opt.step()

            model.eval()
            with torch.no_grad():
                dev_pred, _, _, _ = model(dev_xt, dev_xa)
                dev_loss = float(Fnn.mse_loss(dev_pred, dev_y).detach().cpu())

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

        if final_predictor == "mlp":
            fold_preds = []
            gate_means = []
            with torch.no_grad():
                for start in range(0, len(va), eval_batch_size):
                    idx = va[start:start + eval_batch_size]
                    b_xt = torch.from_numpy(Xt_s[idx]).to(device)
                    b_xa = torch.from_numpy(Xa_s[idx]).to(device)
                    p_norm, _, _, gate = model(b_xt, b_xa)
                    fold_preds.append(p_norm.detach().cpu().numpy() * y_std + y_mean)
                    gate_means.append(float(gate.detach().cpu().numpy().mean()))
            p = np.concatenate(fold_preds)
            gate_mean_val = float(np.mean(gate_means))
            ridge_alpha = float("nan")
            gate_mean_train = float("nan")

        else:
            # RidgeCV is fitted only on outer training fold gated features.
            Ztr, gate_mean_train = extract_gated_features(model, Xt_s, Xa_s, np.asarray(tr), device, eval_batch_size)
            Zva, gate_mean_val = extract_gated_features(model, Xt_s, Xa_s, np.asarray(va), device, eval_batch_size)
            ridge = fit_ridge(Ztr, y[tr])
            p = ridge.predict(Zva)
            ridge_alpha = float(ridge.alpha_)

        preds[va] = p
        fold_rows.append({
            "fold": fold_id,
            **calc_metrics(y[va], p),
            "best_epoch": best_epoch,
            "best_dev_mse_normalized_aux_mlp": best_dev,
            "gate_mean_train": gate_mean_train,
            "gate_mean_val": gate_mean_val,
            "ridge_alpha_on_gated_features": ridge_alpha,
        })

        del model
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    method_name = (
        "F_cosine_alignment_gated_fusion_mlp"
        if final_predictor == "mlp"
        else "G_clip_alignment_gated_feature_ridge"
    )
    return CVResult(
        method_name,
        preds,
        fold_rows,
        {
            "alignment": alignment,
            "final_predictor": final_predictor,
            "device": device,
            "proj_dim": proj_dim,
            "hidden_dim": hidden_dim,
            "dropout": dropout,
        },
    )


# -----------------------------
# Dispatcher
# -----------------------------

def run_method(method_code: str, scheme: SchemeData, args: argparse.Namespace) -> CVResult:
    Xt, Xa, y, fold = scheme.Xt, scheme.Xa, scheme.y, scheme.fold

    if method_code == "C":
        return run_c_direct_concat_ridge(Xt, Xa, y, fold)

    if method_code == "E_PLS":
        return run_e_pls_align_concat_ridge(
            Xt, Xa, y, fold,
            pre_pca_dim=args.pre_pca_dim,
            align_dim=args.align_dim,
        )

    if method_code == "F":
        return run_neural_gated_fusion(
            Xt, Xa, y, fold,
            alignment="cosine",
            final_predictor="mlp",
            seed=args.seed,
            device=args.device,
            proj_dim=args.proj_dim,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            epochs=args.epochs,
            patience=args.patience,
            lr=args.lr,
            weight_decay=args.weight_decay,
            lambda_align=args.lambda_align,
            temperature=args.temperature,
            inner_dev_size=args.inner_dev_size,
        )

    if method_code == "G_Ridge":
        return run_neural_gated_fusion(
            Xt, Xa, y, fold,
            alignment="clip",
            final_predictor="ridge",
            seed=args.seed,
            device=args.device,
            proj_dim=args.proj_dim,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            epochs=args.epochs,
            patience=args.patience,
            lr=args.lr,
            weight_decay=args.weight_decay,
            lambda_align=args.lambda_align,
            temperature=args.temperature,
            inner_dev_size=args.inner_dev_size,
        )

    raise ValueError(f"Unsupported method_code: {method_code}")


def build_prediction_df(
    scheme: SchemeData,
    method_code: str,
    task_combo: str,
    result: CVResult,
) -> pd.DataFrame:
    n = len(scheme.y)

    if scheme.rows is not None and len(scheme.rows) == n:
        df = scheme.rows.copy()
    else:
        df = pd.DataFrame({"sample_index": np.arange(n)})

    df.insert(0, "method_code", method_code)
    df.insert(1, "method", result.method)
    df.insert(2, "task_combo", task_combo)
    df.insert(3, "text_model", scheme.metadata.get("text_model", ""))
    df.insert(4, "audio_model", scheme.metadata.get("audio_model", ""))
    df["fold"] = scheme.fold
    df["y_true"] = scheme.y
    df["y_pred"] = result.y_pred
    return df


# -----------------------------
# Main
# -----------------------------

def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data_root",
        type=Path,
        default=Path(r"D:\D_project\Data\fusion55_raw_embeddings_only_20260601_143014"),
        help="Folder containing fusion55_task_embeddings.zip",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path(r"D:\D_project\Data\embedding_true\fusion_results\fusion44_no_siglip"),
    )

    parser.add_argument("--methods", type=str, default=",".join(METHODS_DEFAULT))
    parser.add_argument("--task_combos", type=str, default=",".join(TASK_COMBOS_DEFAULT))

    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=42)

    # E_PLS params
    parser.add_argument("--pre_pca_dim", type=int, default=128)
    parser.add_argument("--align_dim", type=int, default=32)

    # F / G_Ridge params
    parser.add_argument("--proj_dim", type=int, default=128)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--eval_batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=35)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--lambda_align", type=float, default=0.10)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--inner_dev_size", type=float, default=0.18)

    parser.add_argument("--skip_existing", action="store_true", help="Skip a scheme if it already exists in summary_metrics.csv")
    parser.add_argument("--max_runs", type=int, default=0, help="0 means no limit")

    args = parser.parse_args()

    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    task_combos = [c.strip() for c in args.task_combos.split(",") if c.strip()]

    for m in methods:
        if m in SKIPPED_METHODS:
            raise ValueError(f"This script is for 44 runs and skips SigLIP2. Remove method: {m}")
        if m not in METHODS_DEFAULT:
            raise ValueError(f"Unsupported method {m}. Supported: {METHODS_DEFAULT}")

    for c in task_combos:
        if c not in TASK_COMBOS_DEFAULT:
            raise ValueError(f"Unsupported task combo {c}. Supported: {TASK_COMBOS_DEFAULT}")

    task_zip = find_task_zip(args.data_root)
    print(f"Using data_root: {args.data_root}", flush=True)
    print(f"Using task zip : {task_zip}", flush=True)
    print(f"Methods        : {methods}", flush=True)
    print(f"Task combos    : {task_combos}", flush=True)

    config = vars(args).copy()
    config["data_root"] = str(args.data_root)
    config["task_zip"] = str(task_zip)
    config["methods"] = methods
    config["task_combos"] = task_combos
    with open(args.out_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2, default=str)

    summary_path = args.out_dir / "summary_metrics.csv"
    existing_keys = set()
    summary_rows: List[Dict] = []
    fold_rows_all: List[Dict] = []
    pred_rows_all: List[pd.DataFrame] = []

    if args.skip_existing and summary_path.exists():
        old = pd.read_csv(summary_path)
        if {"method_code", "task_combo"}.issubset(old.columns):
            existing_keys = set(zip(old["method_code"].astype(str), old["task_combo"].astype(str)))
            summary_rows.extend(old.to_dict("records"))
            print(f"Loaded {len(existing_keys)} existing summary keys; will skip them.", flush=True)

    total = len(methods) * len(task_combos)
    done = 0
    attempted = 0
    first_scheme: Optional[SchemeData] = None
    t0 = time.time()

    with zipfile.ZipFile(task_zip, "r") as z:
        for method_code in methods:
            for combo in task_combos:
                key = (method_code, combo)
                if args.skip_existing and key in existing_keys:
                    print(f"SKIP existing: {method_code}__{combo}", flush=True)
                    continue
                if args.max_runs > 0 and attempted >= args.max_runs:
                    break

                attempted += 1
                done += 1
                print("\n" + "=" * 90, flush=True)
                print(f"[{done}/{total}] method={method_code} | combo={combo}", flush=True)
                print("=" * 90, flush=True)

                try:
                    scheme = load_scheme(z, method_code, combo)
                    validate_scheme_alignment(first_scheme, scheme, method_code, combo)
                    if first_scheme is None:
                        first_scheme = scheme

                    meta = scheme.metadata
                    print(
                        f"n={len(scheme.y)} | text_model={meta.get('text_model', '')} | "
                        f"audio_model={meta.get('audio_model', '')} | "
                        f"text_dim={scheme.Xt.shape[1]} | audio_dim={scheme.Xa.shape[1]} | "
                        f"folds={sorted(pd.unique(scheme.fold))}",
                        flush=True,
                    )

                    run_t0 = time.time()
                    result = run_method(method_code, scheme, args)
                    elapsed = time.time() - run_t0

                    metrics = calc_metrics(scheme.y, result.y_pred)
                    row = {
                        "method_code": method_code,
                        "method": result.method,
                        "task_combo": combo,
                        "text_model": meta.get("text_model", ""),
                        "audio_model": meta.get("audio_model", ""),
                        "n_samples": len(scheme.y),
                        "text_dim": scheme.Xt.shape[1],
                        "audio_dim": scheme.Xa.shape[1],
                        **metrics,
                        "elapsed_sec": elapsed,
                    }
                    row.update({f"extra_{k}": v for k, v in result.extra.items()})
                    summary_rows.append(row)

                    print(
                        f"OOF | RMSE={metrics['rmse']:.4f} | MAE={metrics['mae']:.4f} | "
                        f"Pearson={metrics['pearson']:.4f} | Spearman={metrics['spearman']:.4f} | "
                        f"R2={metrics['r2']:.4f} | time={elapsed/60:.1f} min",
                        flush=True,
                    )

                    for fr in result.fold_rows:
                        fold_rows_all.append({
                            "method_code": method_code,
                            "method": result.method,
                            "task_combo": combo,
                            "text_model": meta.get("text_model", ""),
                            "audio_model": meta.get("audio_model", ""),
                            **fr,
                        })

                    pred_rows_all.append(build_prediction_df(scheme, method_code, combo, result))

                except Exception as e:
                    print(f"ERROR: {method_code}__{combo}: {repr(e)}", flush=True)
                    summary_rows.append({
                        "method_code": method_code,
                        "task_combo": combo,
                        "error": repr(e),
                    })

                # Incremental saves.
                pd.DataFrame(summary_rows).to_csv(summary_path, index=False, encoding="utf-8-sig")
                pd.DataFrame(fold_rows_all).to_csv(args.out_dir / "fold_metrics.csv", index=False, encoding="utf-8-sig")
                if pred_rows_all:
                    pd.concat(pred_rows_all, ignore_index=True).to_csv(
                        args.out_dir / "predictions.csv",
                        index=False,
                        encoding="utf-8-sig",
                    )

            if args.max_runs > 0 and attempted >= args.max_runs:
                break

    elapsed_total = time.time() - t0
    print("\nDone.", flush=True)
    print(f"Elapsed total: {elapsed_total/60:.1f} min", flush=True)
    print(f"Results saved to: {args.out_dir}", flush=True)

    summary = pd.DataFrame(summary_rows)
    if "rmse" in summary.columns:
        cols = [
            "method_code", "method", "task_combo", "text_model", "audio_model",
            "rmse", "mae", "pearson", "spearman", "r2",
        ]
        cols = [c for c in cols if c in summary.columns]
        good = summary.dropna(subset=["rmse"]).sort_values("rmse")
        print("\nTop by RMSE:", flush=True)
        print(good[cols].head(30).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
