#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Audio task-missing experiment runner: F, E_PLS, G_Ridge over A/B/C/D task combinations.

Use case
--------
Audio task package has 232 samples and four task-level raw encoder embeddings:
  A = Countdown
  B = Sentence Repetition
  C = Picture Description
  D = Semantic Fluency

This script evaluates 15 task-combination settings:
  A, B, C, D, AB, AC, AD, BC, BD, CD, ABC, ABD, ACD, BCD, ABCD

Default selected method/model pairs:
  1) F       + kalm_embedding_v2_5 + wavlm_large
  2) E_PLS   + kalm_embedding_v2_5 + xeus
  3) G_Ridge + kalm_embedding_v2_5 + wavlm_large

Strict leakage control
----------------------
For each outer fold k:
  - fold == k is validation, fold != k is training, from fold_split_used.csv.
  - StandardScaler / PCA / PLS / neural adapters / Ridge are fit only on training fold.
  - validation fold is only transformed / predicted.
  - neural early stopping uses an inner split from the outer training fold only.

Outputs
-------
  summary_metrics.csv      OOF metrics per method/text/audio/task_combo
  fold_metrics.csv         metrics per outer fold
  predictions.csv          row-level OOF predictions
  run_config.json

Example
-------
python method_task_missing_F_EPLS_GRidge.py \
  --text_root "/media/gablab/home/dsh/data/fusion_raw_encoder_embeddings_20260519_211528/fusion_raw_encoder_embeddings_20260519_211528/text" \
  --audio_task_root "/media/gablab/home/dsh/data/audio_task_combinations_all_20260531_003118" \
  --out_dir "/media/gablab/home/dsh/fusion_results/task_missing_F_EPLS_GRidge"
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from sklearn.cross_decomposition import PLSCanonical
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler

try:
    from scipy.stats import pearsonr, spearmanr
except Exception:
    pearsonr = None
    spearmanr = None

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
except Exception:
    torch = None
    nn = None
    F = None
    DataLoader = None
    TensorDataset = None


TASK_DIRS = {
    "A": "A_countdown",
    "B": "B_sentence_repetition",
    "C": "C_picture_description",
    "D": "D_semantic_fluency",
}

TASK_COMBOS = [
    "A", "B", "C", "D",
    "AB", "AC", "AD", "BC", "BD", "CD",
    "ABC", "ABD", "ACD", "BCD",
    "ABCD",
]

DEFAULT_PAIRS = [
    ("F", "kalm_embedding_v2_5", "wavlm_large"),
    ("E_PLS", "kalm_embedding_v2_5", "xeus"),
    ("G_Ridge", "kalm_embedding_v2_5", "wavlm_large"),
]


@dataclass
class CVResult:
    method: str
    y_pred: np.ndarray
    fold_rows: List[Dict]
    extra: Dict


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
        return float(pearsonr(y_true, y_pred)[0]) if pearsonr is not None else float(np.corrcoef(y_true, y_pred)[0, 1])
    if kind == "spearman":
        if spearmanr is not None:
            return float(spearmanr(y_true, y_pred).correlation)
        ytr = pd.Series(y_true).rank().to_numpy()
        ypr = pd.Series(y_pred).rank().to_numpy()
        return float(np.corrcoef(ytr, ypr)[0, 1])
    raise ValueError(kind)


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "pearson": safe_corr(y_true, y_pred, "pearson"),
        "spearman": safe_corr(y_true, y_pred, "spearman"),
    }


def fit_ridge(X_train: np.ndarray, y_train: np.ndarray) -> RidgeCV:
    alphas = np.logspace(-4, 4, 25)
    model = RidgeCV(alphas=alphas)
    model.fit(X_train, y_train)
    return model


def safe_n_components(requested: int, n_train: int, n_features: int, min_keep: int = 2) -> int:
    return int(max(min_keep, min(requested, n_train - 1, n_features)))


def load_fixed_fold_splits(split_file: Path, n_samples: int) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], pd.DataFrame]:
    split_df = pd.read_csv(split_file)
    if "fold" not in split_df.columns:
        raise ValueError(f"Missing column 'fold' in {split_file}")
    if len(split_df) != n_samples:
        raise ValueError(f"fold_split rows {len(split_df)} != embeddings rows {n_samples}")
    if "row_index" in split_df.columns and not np.array_equal(split_df["row_index"].to_numpy(), np.arange(n_samples)):
        raise ValueError("fold_split row_index is not 0..n-1 in embedding row order.")
    splits = []
    for f in sorted(pd.unique(split_df["fold"])):
        va = np.where(split_df["fold"].to_numpy() == f)[0]
        tr = np.where(split_df["fold"].to_numpy() != f)[0]
        splits.append((tr, va))
    return splits, split_df


def discover_text_models(text_root: Path) -> Dict[str, Dict[str, Path]]:
    text_root = Path(text_root)
    models: Dict[str, Dict[str, Path]] = {}
    for emb_name, index_name in [("raw_encoder_embeddings.npy", "raw_embedding_index.csv"), ("embeddings_768.npy", "embedding_index.csv")]:
        for emb_path in text_root.rglob(emb_name):
            idx_path = emb_path.parent / index_name
            if not idx_path.exists():
                continue
            name = emb_path.parent.name
            if name in models:
                name = f"{emb_path.parent.parent.name}__{emb_path.parent.name}"
            models[name] = {"emb": emb_path, "index": idx_path, "dir": emb_path.parent}
    if not models:
        raise RuntimeError(f"No text embedding models found under {text_root}")
    return dict(sorted(models.items()))


def find_audio_model_dir(audio_task_root: Path, audio_model: str) -> Path:
    audio_task_root = Path(audio_task_root)
    candidates = []
    for p in audio_task_root.rglob(audio_model):
        if not p.is_dir():
            continue
        ok = True
        for task_dir in TASK_DIRS.values():
            if not (p / "tasks" / task_dir / "raw_encoder_embeddings.npy").exists():
                ok = False
                break
        if ok:
            candidates.append(p)
    if len(candidates) == 0:
        raise FileNotFoundError(
            f"Cannot find audio model '{audio_model}' under {audio_task_root}. "
            f"Expected .../models/{audio_model}/tasks/A_countdown/raw_encoder_embeddings.npy"
        )
    if len(candidates) > 1:
        print(f"WARNING: multiple candidates for {audio_model}; using {candidates[0]}")
    return candidates[0]


def package_root_from_model_dir(model_dir: Path) -> Path:
    # model_dir = <package_root>/models/<model_key>
    if model_dir.parent.name != "models":
        raise ValueError(f"Unexpected audio model directory: {model_dir}")
    return model_dir.parent.parent


def load_task_index(task_dir: Path) -> pd.DataFrame:
    idx_path = task_dir / "raw_embedding_index.csv"
    if idx_path.exists():
        return pd.read_csv(idx_path)
    # fallback to package-level used entries if task index absent
    pkg = task_dir.parents[2]
    return pd.read_csv(pkg / "task_availability_used_entries.csv")


def load_audio_task_combo(audio_task_root: Path, audio_model: str, combo: str) -> Tuple[np.ndarray, pd.DataFrame, pd.DataFrame, Path]:
    model_dir = find_audio_model_dir(audio_task_root, audio_model)
    pkg_root = package_root_from_model_dir(model_dir)

    used_entries_path = pkg_root / "task_availability_used_entries.csv"
    fold_path = pkg_root / "fold_split_used.csv"
    if not used_entries_path.exists():
        raise FileNotFoundError(f"Missing {used_entries_path}")
    if not fold_path.exists():
        raise FileNotFoundError(f"Missing {fold_path}")

    used_entries = pd.read_csv(used_entries_path)
    fold_df = pd.read_csv(fold_path)
    if len(used_entries) != len(fold_df):
        raise ValueError(f"used_entries rows {len(used_entries)} != fold rows {len(fold_df)}")

    arrays = []
    first_idx = None
    for t in combo:
        if t not in TASK_DIRS:
            raise ValueError(f"Invalid task token {t} in combo {combo}")
        task_path = model_dir / "tasks" / TASK_DIRS[t]
        emb_path = task_path / "raw_encoder_embeddings.npy"
        if not emb_path.exists():
            raise FileNotFoundError(f"Missing {emb_path}")
        X = np.load(emb_path).astype(np.float32)
        if X.shape[0] != len(used_entries):
            raise ValueError(f"{emb_path} rows {X.shape[0]} != used entries rows {len(used_entries)}")
        idx = load_task_index(task_path)
        if len(idx) != X.shape[0]:
            raise ValueError(f"Index rows {len(idx)} != embedding rows {X.shape[0]} for {emb_path}")
        if first_idx is None:
            first_idx = idx
        else:
            for c in ["person", "orig_id", "score"]:
                if c in first_idx.columns and c in idx.columns:
                    if not np.array_equal(first_idx[c].to_numpy(), idx[c].to_numpy()):
                        raise ValueError(f"Task index mismatch for audio_model={audio_model}, combo={combo}, column={c}")
        arrays.append(X)

    X_audio = np.concatenate(arrays, axis=1)

    # use task_availability_used_entries as base index because it explicitly represents 232 all-task-complete samples
    base = used_entries.copy()
    for c in ["person", "orig_id", "score"]:
        if c in fold_df.columns and c in base.columns:
            if not np.array_equal(fold_df[c].to_numpy(), base[c].to_numpy()):
                raise ValueError(f"fold_split_used.csv and used_entries mismatch at column {c}")
    return X_audio, base, fold_df, pkg_root


def load_text_model_aligned(text_root: Path, text_model: str, used_entries: pd.DataFrame) -> Tuple[np.ndarray, pd.DataFrame]:
    models = discover_text_models(text_root)
    if text_model not in models:
        raise KeyError(f"Text model '{text_model}' not found. Available: {list(models.keys())}")
    info = models[text_model]
    X_full = np.load(info["emb"]).astype(np.float32)
    idx = pd.read_csv(info["index"])
    if len(idx) != len(X_full):
        raise ValueError(f"Text index rows {len(idx)} != embeddings rows {len(X_full)}")

    used = used_entries.reset_index().rename(columns={"index": "audio_pos"})
    txt = idx.reset_index().rename(columns={"index": "text_pos"})

    key_sets = [
        ["person", "orig_id"],
        ["orig_id"],
        ["person"],
    ]
    key = None
    for ks in key_sets:
        if all(k in used.columns and k in txt.columns for k in ks):
            # ensure not obviously duplicate on text side
            if not txt.duplicated(ks).any() and not used.duplicated(ks).any():
                key = ks
                break
    if key is None:
        if len(X_full) == len(used):
            print("WARNING: no person/orig_id keys found; assuming text embedding row order already matches used_entries")
            X_text = X_full.astype(np.float32)
            return X_text, used_entries.copy()
        raise ValueError("Cannot align text embeddings to 232 used entries: no usable key among person/orig_id.")

    cols_from_txt = ["text_pos"] + key
    if "score" in txt.columns:
        cols_from_txt.append("score")
    merged = used.merge(txt[cols_from_txt], on=key, how="left", suffixes=("", "_text"))
    if merged["text_pos"].isna().any():
        missing = merged[merged["text_pos"].isna()][key].head(10)
        raise ValueError(f"Some used entries were not found in text index by key={key}:\n{missing}")
    merged = merged.sort_values("audio_pos")
    text_pos = merged["text_pos"].to_numpy(dtype=int)
    X_text = X_full[text_pos].astype(np.float32)

    if "score" in used.columns and "score_text" in merged.columns:
        if not np.allclose(used["score"].to_numpy(dtype=float), merged["score_text"].to_numpy(dtype=float)):
            print("WARNING: score mismatch between used entries and text index after alignment. Using used_entries score as y.")

    return X_text, idx.iloc[text_pos].reset_index(drop=True)


def make_inner_train_dev_indices(train_indices: np.ndarray, groups: Optional[np.ndarray], seed: int, dev_size: float = 0.18) -> Tuple[np.ndarray, np.ndarray]:
    if groups is not None:
        g = groups[train_indices]
        if len(np.unique(g)) >= 3:
            splitter = GroupShuffleSplit(n_splits=1, test_size=dev_size, random_state=seed)
            tr_rel, dev_rel = next(splitter.split(np.zeros(len(train_indices)), groups=g))
            return train_indices[tr_rel], train_indices[dev_rel]
    tr, dev = train_test_split(train_indices, test_size=dev_size, random_state=seed, shuffle=True)
    return np.asarray(tr), np.asarray(dev)


class GatedFusionRegressor(nn.Module):
    def __init__(self, text_in_dim: int, audio_in_dim: int, proj_dim: int = 768, hidden_dim: int = 256, dropout: float = 0.20):
        super().__init__()
        self.text_proj = nn.Sequential(nn.Linear(text_in_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, proj_dim))
        self.audio_proj = nn.Sequential(nn.Linear(audio_in_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, proj_dim))
        self.gate = nn.Sequential(nn.Linear(proj_dim * 2, proj_dim), nn.Sigmoid())
        self.regressor = nn.Sequential(nn.Linear(proj_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1))

    def forward(self, xt: torch.Tensor, xa: torch.Tensor):
        zt = self.text_proj(xt)
        za = self.audio_proj(xa)
        zt_n = F.normalize(zt, p=2, dim=1)
        za_n = F.normalize(za, p=2, dim=1)
        g = self.gate(torch.cat([zt_n, za_n], dim=1))
        zf = g * zt_n + (1.0 - g) * za_n
        pred = self.regressor(zf).squeeze(1)
        return pred, zt_n, za_n, g


def cosine_alignment_loss(zt: torch.Tensor, za: torch.Tensor) -> torch.Tensor:
    return (1.0 - torch.sum(zt * za, dim=1)).mean()


def clip_loss(zt: torch.Tensor, za: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    logits = (zt @ za.T) / temperature
    labels = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def extract_gated_features(model: nn.Module, Xt_s: np.ndarray, Xa_s: np.ndarray, indices: np.ndarray, device: str, batch_size: int = 256) -> Tuple[np.ndarray, float]:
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


def train_gated_model(
    Xt: np.ndarray,
    Xa: np.ndarray,
    y: np.ndarray,
    tr: np.ndarray,
    groups: Optional[np.ndarray],
    alignment: str,
    args: argparse.Namespace,
    fold_seed: int,
) -> Tuple[nn.Module, np.ndarray, np.ndarray, StandardScaler, StandardScaler, float, float, int, float]:
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    inner_tr, inner_dev = make_inner_train_dev_indices(np.asarray(tr), groups, fold_seed, args.inner_dev_size)

    st = StandardScaler().fit(Xt[tr])
    sa = StandardScaler().fit(Xa[tr])
    Xt_s = st.transform(Xt).astype(np.float32)
    Xa_s = sa.transform(Xa).astype(np.float32)

    y_mean = float(np.mean(y[tr]))
    y_std = float(np.std(y[tr]) + 1e-8)
    y_norm = ((y - y_mean) / y_std).astype(np.float32)

    model = GatedFusionRegressor(Xt.shape[1], Xa.shape[1], proj_dim=args.proj_dim, hidden_dim=args.hidden_dim, dropout=args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    train_ds = TensorDataset(torch.from_numpy(Xt_s[inner_tr]), torch.from_numpy(Xa_s[inner_tr]), torch.from_numpy(y_norm[inner_tr]))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    dev_xt = torch.from_numpy(Xt_s[inner_dev]).to(device)
    dev_xa = torch.from_numpy(Xa_s[inner_dev]).to(device)
    dev_y = torch.from_numpy(y_norm[inner_dev]).to(device)

    best_state = None
    best_dev = float("inf")
    best_epoch = 0
    bad = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        for b_xt, b_xa, b_y in train_loader:
            b_xt = b_xt.to(device)
            b_xa = b_xa.to(device)
            b_y = b_y.to(device)
            opt.zero_grad(set_to_none=True)
            pred, zt, za, _ = model(b_xt, b_xa)
            reg = F.mse_loss(pred, b_y)
            if alignment == "cosine":
                align = cosine_alignment_loss(zt, za)
            elif alignment == "clip":
                align = clip_loss(zt, za, temperature=args.temperature)
            else:
                align = torch.tensor(0.0, device=device)
            loss = reg + args.lambda_align * align
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            dev_pred, _, _, _ = model(dev_xt, dev_xa)
            dev_loss = float(F.mse_loss(dev_pred, dev_y).detach().cpu())
        if dev_loss < best_dev - args.min_delta:
            best_dev = dev_loss
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if bad >= args.patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, Xt_s, Xa_s, st, sa, y_mean, y_std, best_epoch, best_dev


def run_F_direct(
    Xt: np.ndarray,
    Xa: np.ndarray,
    y: np.ndarray,
    splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    groups: Optional[np.ndarray],
    args: argparse.Namespace,
) -> CVResult:
    if torch is None:
        raise RuntimeError("PyTorch is required for method F")
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    args.device = device
    preds = np.zeros(len(y), dtype=np.float32)
    fold_rows = []
    for fold, (tr, va) in enumerate(splits, start=1):
        set_seed(args.seed + fold)
        model, Xt_s, Xa_s, _, _, y_mean, y_std, best_epoch, best_dev = train_gated_model(
            Xt, Xa, y, np.asarray(tr), groups, "cosine", args, args.seed + fold
        )
        model.eval()
        fold_preds = []
        with torch.no_grad():
            for start in range(0, len(va), args.eval_batch_size):
                idx = va[start:start + args.eval_batch_size]
                p_norm, _, _, _ = model(torch.from_numpy(Xt_s[idx]).to(device), torch.from_numpy(Xa_s[idx]).to(device))
                fold_preds.append(p_norm.detach().cpu().numpy() * y_std + y_mean)
        p = np.concatenate(fold_preds)
        preds[va] = p
        fold_rows.append({"fold": fold, **calc_metrics(y[va], p), "best_epoch": best_epoch, "best_dev_mse_normalized": best_dev})
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return CVResult("F_cosine_alignment_gated_fusion", preds, fold_rows, {"alignment": "cosine", "final_predictor": "MLP_regressor"})


def run_G_ridge(
    Xt: np.ndarray,
    Xa: np.ndarray,
    y: np.ndarray,
    splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    groups: Optional[np.ndarray],
    args: argparse.Namespace,
) -> CVResult:
    if torch is None:
        raise RuntimeError("PyTorch is required for method G_Ridge")
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    args.device = device
    preds = np.zeros(len(y), dtype=np.float32)
    fold_rows = []
    for fold, (tr, va) in enumerate(splits, start=1):
        set_seed(args.seed + fold)
        model, Xt_s, Xa_s, _, _, _, _, best_epoch, best_dev = train_gated_model(
            Xt, Xa, y, np.asarray(tr), groups, "clip", args, args.seed + fold
        )
        Ztr, gate_train = extract_gated_features(model, Xt_s, Xa_s, np.asarray(tr), device, batch_size=args.eval_batch_size)
        Zva, gate_val = extract_gated_features(model, Xt_s, Xa_s, np.asarray(va), device, batch_size=args.eval_batch_size)
        ridge = fit_ridge(Ztr, y[tr])
        p = ridge.predict(Zva)
        preds[va] = p
        fold_rows.append({
            "fold": fold, **calc_metrics(y[va], p), "best_epoch": best_epoch,
            "best_dev_mse_normalized_aux_mlp": best_dev,
            "ridge_alpha_on_gated_features": float(ridge.alpha_),
            "gate_mean_train": gate_train, "gate_mean_val": gate_val,
        })
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return CVResult("G_clip_alignment_gated_feature_ridge", preds, fold_rows, {"alignment": "clip", "final_predictor": "RidgeCV_on_gated_features"})


def run_E_PLS(
    Xt: np.ndarray,
    Xa: np.ndarray,
    y: np.ndarray,
    splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    args: argparse.Namespace,
) -> CVResult:
    preds = np.zeros(len(y), dtype=np.float32)
    fold_rows = []
    for fold, (tr, va) in enumerate(splits, start=1):
        st = StandardScaler().fit(Xt[tr])
        sa = StandardScaler().fit(Xa[tr])
        Xt_tr_s = st.transform(Xt[tr])
        Xt_va_s = st.transform(Xt[va])
        Xa_tr_s = sa.transform(Xa[tr])
        Xa_va_s = sa.transform(Xa[va])

        nt = safe_n_components(args.pre_pca_dim, len(tr), Xt.shape[1])
        na = safe_n_components(args.pre_pca_dim, len(tr), Xa.shape[1])
        pt = PCA(n_components=nt, random_state=args.seed).fit(Xt_tr_s)
        pa = PCA(n_components=na, random_state=args.seed).fit(Xa_tr_s)
        Ttr, Tva = pt.transform(Xt_tr_s), pt.transform(Xt_va_s)
        Atr, Ava = pa.transform(Xa_tr_s), pa.transform(Xa_va_s)

        nc = safe_n_components(args.align_dim, len(tr), min(Ttr.shape[1], Atr.shape[1]))
        aligner = PLSCanonical(n_components=nc, scale=False, max_iter=2000)
        Zt_tr, Za_tr = aligner.fit_transform(Ttr, Atr)
        Zt_va, Za_va = aligner.transform(Tva, Ava)
        Xtr = np.concatenate([Zt_tr, Za_tr], axis=1)
        Xva = np.concatenate([Zt_va, Za_va], axis=1)

        ridge = fit_ridge(Xtr, y[tr])
        p = ridge.predict(Xva)
        preds[va] = p
        fold_rows.append({
            "fold": fold, **calc_metrics(y[va], p), "alpha": float(ridge.alpha_),
            "pre_pca_dim_text": nt, "pre_pca_dim_audio": na, "align_dim": nc,
        })
    return CVResult("E_PLS_align_concat_ridge", preds, fold_rows, {"pre_pca_dim": args.pre_pca_dim, "align_dim": args.align_dim})


def parse_pairs(pair_strings: Optional[List[str]]) -> List[Tuple[str, str, str]]:
    if not pair_strings:
        return DEFAULT_PAIRS
    pairs = []
    for s in pair_strings:
        parts = [p.strip() for p in s.split(":")]
        if len(parts) != 3:
            raise ValueError(f"Invalid --pair {s!r}; expected METHOD:TEXT_MODEL:AUDIO_MODEL")
        pairs.append((parts[0], parts[1], parts[2]))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--text_root", type=Path, default=Path("/media/gablab/home/dsh/data/fusion_raw_encoder_embeddings_20260519_211528/fusion_raw_encoder_embeddings_20260519_211528/text"))
    parser.add_argument("--audio_task_root", type=Path, required=True, help="Root of extracted audio_task_combinations_all_... folder or a folder containing models/<audio_model>/tasks.")
    parser.add_argument("--out_dir", type=Path, default=Path("/media/gablab/home/dsh/fusion_results/task_missing_F_EPLS_GRidge"))
    parser.add_argument("--pair", action="append", help="METHOD:TEXT_MODEL:AUDIO_MODEL. Repeatable. Defaults to F/E_PLS/G_Ridge selected pairs.")
    parser.add_argument("--task_combos", type=str, default=",".join(TASK_COMBOS), help="Comma-separated task combinations, e.g. A,B,AB,ABC,ABCD")

    parser.add_argument("--pre_pca_dim", type=int, default=128)
    parser.add_argument("--align_dim", type=int, default=32)

    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--proj_dim", type=int, default=768)
    parser.add_argument("--hidden_dim", type=int, default=256)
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
    parser.add_argument("--min_delta", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pairs = parse_pairs(args.pair)
    task_combos = [c.strip().upper() for c in args.task_combos.split(",") if c.strip()]
    for c in task_combos:
        if c not in TASK_COMBOS:
            raise ValueError(f"Unsupported task combo {c}; allowed: {TASK_COMBOS}")

    summary_rows: List[Dict] = []
    fold_rows_all: List[Dict] = []
    pred_rows_all: List[pd.DataFrame] = []

    config = vars(args).copy()
    config["pairs"] = pairs
    config["task_combos"] = task_combos
    with open(args.out_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2, default=str)

    total = len(pairs) * len(task_combos)
    done = 0
    t0 = time.time()

    # Cache text arrays aligned to a package's used entries by (text_model, package_root)
    text_cache: Dict[Tuple[str, str], np.ndarray] = {}

    for method_code, text_model, audio_model in pairs:
        method_upper = method_code.upper()
        if method_upper not in {"F", "E_PLS", "G_RIDGE"}:
            raise ValueError(f"This runner only supports F, E_PLS, G_Ridge. Got {method_code}")

        for combo in task_combos:
            done += 1
            print(f"\n[{done}/{total}] method={method_code} | text={text_model} | audio={audio_model} | task_combo={combo}", flush=True)
            try:
                Xa, used_entries, fold_df, pkg_root = load_audio_task_combo(args.audio_task_root, audio_model, combo)
                splits, split_df = load_fixed_fold_splits(pkg_root / "fold_split_used.csv", Xa.shape[0])
                y = used_entries["score"].to_numpy(dtype=np.float32)
                groups = used_entries["person"].to_numpy() if "person" in used_entries.columns else None

                cache_key = (text_model, str(pkg_root))
                if cache_key not in text_cache:
                    Xt, _ = load_text_model_aligned(args.text_root, text_model, used_entries)
                    text_cache[cache_key] = Xt
                else:
                    Xt = text_cache[cache_key]

                if Xt.shape[0] != Xa.shape[0]:
                    raise ValueError(f"Text/audio rows mismatch after alignment: Xt={Xt.shape}, Xa={Xa.shape}")

                if method_upper == "F":
                    result = run_F_direct(Xt, Xa, y, splits, groups, args)
                elif method_upper == "E_PLS":
                    result = run_E_PLS(Xt, Xa, y, splits, args)
                else:  # G_RIDGE
                    result = run_G_ridge(Xt, Xa, y, splits, groups, args)

                metrics = calc_metrics(y, result.y_pred)
                row = {
                    "method_code": method_code,
                    "method": result.method,
                    "text_model": text_model,
                    "audio_model": audio_model,
                    "task_combo": combo,
                    "task_names": "+".join(TASK_DIRS[t] for t in combo),
                    "n_tasks": len(combo),
                    "n_samples": len(y),
                    "text_dim": Xt.shape[1],
                    "audio_dim": Xa.shape[1],
                    **metrics,
                    **result.extra,
                }
                summary_rows.append(row)

                for fr in result.fold_rows:
                    fold_rows_all.append({
                        "method_code": method_code,
                        "method": result.method,
                        "text_model": text_model,
                        "audio_model": audio_model,
                        "task_combo": combo,
                        **fr,
                    })

                pred_df = used_entries[[c for c in ["row_index", "person", "group", "orig_id", "score"] if c in used_entries.columns]].copy()
                pred_df.insert(0, "method_code", method_code)
                pred_df.insert(1, "method", result.method)
                pred_df.insert(2, "text_model", text_model)
                pred_df.insert(3, "audio_model", audio_model)
                pred_df.insert(4, "task_combo", combo)
                pred_df["official_fold"] = split_df["fold"].to_numpy()
                pred_df["y_true"] = y
                pred_df["y_pred"] = result.y_pred
                pred_rows_all.append(pred_df)

                print(
                    f"OOF | RMSE={metrics['rmse']:.4f} | MAE={metrics['mae']:.4f} | "
                    f"Pearson={metrics['pearson']:.4f} | Spearman={metrics['spearman']:.4f} | R2={metrics['r2']:.4f}",
                    flush=True,
                )

            except Exception as e:
                print(f"ERROR: {method_code} | {text_model} | {audio_model} | {combo}: {repr(e)}", flush=True)
                summary_rows.append({
                    "method_code": method_code,
                    "method": method_code,
                    "text_model": text_model,
                    "audio_model": audio_model,
                    "task_combo": combo,
                    "error": repr(e),
                })

            pd.DataFrame(summary_rows).to_csv(args.out_dir / "summary_metrics.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame(fold_rows_all).to_csv(args.out_dir / "fold_metrics.csv", index=False, encoding="utf-8-sig")
            if pred_rows_all:
                pd.concat(pred_rows_all, ignore_index=True).to_csv(args.out_dir / "predictions.csv", index=False, encoding="utf-8-sig")

    elapsed = time.time() - t0
    print(f"\nDone. Elapsed: {elapsed / 60:.1f} min")
    print(f"Results saved to: {args.out_dir}")

    summary = pd.DataFrame(summary_rows)
    if "rmse" in summary.columns:
        cols = [c for c in ["method_code", "method", "text_model", "audio_model", "task_combo", "rmse", "mae", "pearson", "spearman", "r2"] if c in summary.columns]
        print("\nTop by RMSE:")
        print(summary.dropna(subset=["rmse"]).sort_values("rmse")[cols].head(30).to_string(index=False))


if __name__ == "__main__":
    main()
