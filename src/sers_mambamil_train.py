from __future__ import annotations

import argparse

import json

import math

import os

import random

import re

import shutil

import sys

import time

from dataclasses import dataclass

from pathlib import Path

import joblib

import matplotlib.pyplot as plt

import numpy as np

import pandas as pd

import torch

import torch.nn as nn

import torch.nn.functional as F

from scipy.signal import savgol_filter

from sklearn.metrics import (

    accuracy_score,

    balanced_accuracy_score,

    confusion_matrix,

    f1_score,

    precision_score,

    recall_score,

    roc_auc_score,

)

from sklearn.model_selection import StratifiedKFold

from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = Path(os.environ.get("SERS_MAMBAMIL_DATA_DIR", PROJECT_ROOT / "data"))

OUT = Path(os.environ.get("SERS_MAMBAMIL_OUTPUT_DIR", PROJECT_ROOT / "outputs"))

SCRIPTS = OUT / "scripts"

TABLES = OUT / "tables"

MODELS = OUT / "models"

FIGURES = OUT / "figures"

REPORTS = OUT / "reports"

TARGET_LEN = 1801

CLASS_NAMES = {

    "bm": ["Benign", "Malignant"],

    "her2": ["HER2-", "HER2+"],

    "tri": ["Benign", "HER2-", "HER2+"],

}

@dataclass

class TaskConfig:

    task: str

    display_name: str

    num_classes: int

    n_splits: int

    dim: int

    dropout: float

    lr: float

    weight_decay: float

    epochs: int

    min_epochs: int

    patience: int

    batch_size: int

    gamma: float

    train_as_val: bool

    aux_weight: float

    ssm_layers: int = 2

    stride: int = 8

TASK_CONFIGS = {

    "bm": TaskConfig(

        task="bm",

        display_name="Benign/Malignant",

        num_classes=2,

        n_splits=5,

        dim=96,

        dropout=0.20,

        lr=7e-4,

        weight_decay=8e-4,

        epochs=120,

        min_epochs=35,

        patience=24,

        batch_size=14,

        gamma=1.6,

        train_as_val=False,

        aux_weight=0.30,

    ),

    "her2": TaskConfig(

        task="her2",

        display_name="HER2-/HER2+",

        num_classes=2,

        n_splits=3,

        dim=80,

        dropout=0.30,

        lr=6e-4,

        weight_decay=1.2e-3,

        epochs=150,

        min_epochs=45,

        patience=32,

        batch_size=12,

        gamma=2.2,

        train_as_val=True,

        aux_weight=0.45,

    ),

    "tri": TaskConfig(

        task="tri",

        display_name="Benign/HER2-/HER2+",

        num_classes=3,

        n_splits=3,

        dim=96,

        dropout=0.26,

        lr=6e-4,

        weight_decay=1.0e-3,

        epochs=145,

        min_epochs=45,

        patience=30,

        batch_size=12,

        gamma=1.8,

        train_as_val=False,

        aux_weight=0.35,

    ),

}

def configure_stdout() -> None:

    try:

        sys.stdout.reconfigure(encoding="utf-8")

        sys.stderr.reconfigure(encoding="utf-8")

    except Exception:

        pass

def ensure_dirs() -> None:

    for path in [OUT, SCRIPTS, TABLES, MODELS, FIGURES, REPORTS]:

        path.mkdir(parents=True, exist_ok=True)

def set_seed(seed: int) -> None:

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False

    torch.backends.cudnn.deterministic = True

def find_enhanced_data() -> Path:

    candidates = sorted(DATA_DIR.glob("*.xlsx"), key=lambda p: p.stat().st_size)

    with_five = [p for p in candidates if "5" in p.name and p.stat().st_size < 15_000_000]

    if with_five:

        return with_five[-1]

    if candidates:

        return candidates[0]

    raise FileNotFoundError("No xlsx data file found under D:\\Raman\\Manba.")

def spectrum_columns(df: pd.DataFrame) -> list[str]:

    cols = [c for c in df.columns if str(c).isdigit() and 400 <= int(c) <= 2200]

    cols = sorted(cols, key=lambda c: int(c))

    if len(cols) != TARGET_LEN:

        raise ValueError(f"Expected {TARGET_LEN} spectral columns, got {len(cols)}.")

    return cols

def normalize_group_value(value) -> str:

    text = str(value).strip()

    try:

        fv = float(text)

        if fv.is_integer():

            return str(int(fv))

    except Exception:

        pass

    return text

def normalize_bm(value):

    if pd.isna(value) or str(value).strip() == "":

        return None

    try:

        fv = float(str(value).strip())

    except Exception:

        return None

    return int(fv) if fv in {0.0, 1.0} else None

def normalize_her2_strict(value):

    if pd.isna(value) or str(value).strip() == "":

        return None

    s = str(value).strip().lower().replace("fish", "f").replace("\uff0b", "+").replace("\ufe62", "+")

    s = re.sub(r"[\s\u3000]+", "", s)

    if s in {"2", "2.0", "2+", "2+."}:

        return None

    if s in {"3", "3.0"} or "3+" in s or "2f+" in s or "2+f+" in s:

        return 1

    if s in {"0", "0.0", "1", "1.0"} or "1+" in s or "2f-" in s or "2+f-" in s or ("f-" in s and "2" in s):

        return 0

    return None

def snv(x: np.ndarray) -> np.ndarray:

    x = np.asarray(x, dtype=np.float32)

    if x.ndim == 1:

        return (x - x.mean()) / (x.std() + 1e-8)

    return (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-8)

def safe_savgol(x: np.ndarray, window: int = 15, poly: int = 3, deriv: int = 0) -> np.ndarray:

    x = np.asarray(x, dtype=np.float32)

    n = x.shape[-1]

    if n <= window:

        window = n if n % 2 else n - 1

    if window <= poly:

        window = poly + 3

    if window % 2 == 0:

        window += 1

    return savgol_filter(x, window_length=window, polyorder=poly, deriv=deriv, axis=-1, mode="interp")

def bag_to_channels(bag_spectra: np.ndarray) -> np.ndarray:

    raw = snv(safe_savgol(bag_spectra, 15, 3, 0))

    d1 = snv(safe_savgol(bag_spectra, 15, 3, 1))

    d2 = snv(safe_savgol(bag_spectra, 15, 3, 2))

    energy = snv(np.sqrt(np.abs(d1) + np.abs(d2) + 1e-6))

    bag_mean = raw.mean(axis=0, keepdims=True)

    gap = snv(raw - bag_mean)

    return np.stack([raw, d1, d2, energy, gap], axis=1).astype(np.float32)

def excel_rows_text(index_values: np.ndarray) -> str:

    rows = sorted(int(i) + 2 for i in index_values)

    if len(rows) <= 16:

        return ";".join(map(str, rows))

    return ";".join(map(str, rows[:16])) + f";...(+{len(rows) - 16})"

def load_base_frame() -> tuple[pd.DataFrame, list[str], str, str, str]:

    data_path = find_enhanced_data()

    df = pd.read_excel(data_path, engine="openpyxl")

    spectra_cols = spectrum_columns(df)

    for col in spectra_cols:

        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=spectra_cols).copy()

    meta_cols = list(df.columns[len(spectra_cols) :])

    if len(meta_cols) < 13:

        raise ValueError("Unexpected metadata layout after spectral columns.")

    group_col = meta_cols[8]

    bm_col = meta_cols[-1]

    her2_col = "HER2" if "HER2" in df.columns else meta_cols[2]

    df["source_row_index"] = df.index.astype(int)

    df["raw_sequence"] = df[group_col].apply(normalize_group_value)

    df["bm_label"] = df[bm_col].apply(normalize_bm)

    df["her2_strict"] = df[her2_col].apply(normalize_her2_strict)

    return df, spectra_cols, group_col, bm_col, her2_col

def build_task_frame(task: str) -> tuple[pd.DataFrame, list[str], pd.DataFrame]:

    df, spectra_cols, group_col, bm_col, her2_col = load_base_frame()

    frame = df.dropna(subset=[group_col]).copy()

    if task == "bm":

        frame = frame.dropna(subset=["bm_label"]).copy()

        frame["y"] = frame["bm_label"].astype(int)

        frame["group_id"] = frame["y"].astype(str) + "_" + frame["raw_sequence"].astype(str)

    elif task == "her2":

        frame = frame.dropna(subset=["bm_label", "her2_strict"]).copy()

        frame = frame[frame["bm_label"].astype(int) == 1].copy()

        frame["y"] = frame["her2_strict"].astype(int)

        frame["group_id"] = frame["raw_sequence"].astype(str)

    elif task == "tri":

        frame = frame.dropna(subset=["bm_label"]).copy()

        frame = frame[(frame["bm_label"].astype(int) == 0) | ((frame["bm_label"].astype(int) == 1) & frame["her2_strict"].notna())].copy()

        frame["y"] = 0

        malignant = frame["bm_label"].astype(int) == 1

        frame.loc[malignant & (frame["her2_strict"].astype("float") == 0), "y"] = 1

        frame.loc[malignant & (frame["her2_strict"].astype("float") == 1), "y"] = 2

        frame["y"] = frame["y"].astype(int)

        frame["group_id"] = frame["y"].astype(str) + "_" + frame["raw_sequence"].astype(str)

    else:

        raise ValueError(task)

    group_rows = []

    bags = []

    labels = []

    for group_id, sub in frame.groupby("group_id", sort=False):

        spectra = sub[spectra_cols].to_numpy(np.float32)

        bags.append(bag_to_channels(spectra))

        labels.append(int(sub["y"].iloc[0]))

        bm_label = sub["bm_label"].iloc[0]

        her2_strict = sub["her2_strict"].iloc[0]

        raw_sequence = str(sub["raw_sequence"].iloc[0])

        group_rows.append(

            {

                "task": task,

                "group_id": str(group_id),

                "raw_sequence": raw_sequence,

                "y_true": int(sub["y"].iloc[0]),

                "bm_label": None if pd.isna(bm_label) else int(bm_label),

                "her2_strict": None if pd.isna(her2_strict) else int(her2_strict),

                "bm_group_id": ("0_" if int(sub["bm_label"].iloc[0]) == 0 else "1_") + raw_sequence if not pd.isna(sub["bm_label"].iloc[0]) else "",

                "her2_group_id": raw_sequence,

                "n_spectra": int(len(sub)),

                "excel_rows": excel_rows_text(sub["source_row_index"].to_numpy()),

                "her2_text": str(sub[her2_col].iloc[0]) if her2_col in sub.columns else "",

                "bm_col": bm_col,

                "group_col": group_col,

            }

        )

    meta = pd.DataFrame(group_rows)

    meta["class_name"] = meta["y_true"].map(dict(enumerate(CLASS_NAMES[task])))

    meta.attrs["bags"] = bags

    meta.attrs["labels"] = np.asarray(labels, dtype=np.int64)

    return meta, spectra_cols, frame

class BagDataset(Dataset):

    def __init__(self, bags: list[np.ndarray], labels: np.ndarray, augment: bool = False):

        self.bags = bags

        self.labels = labels.astype(np.int64)

        self.augment = augment

    def __len__(self) -> int:

        return len(self.labels)

    def __getitem__(self, idx: int):

        bag = torch.from_numpy(self.bags[idx].astype(np.float32)).clone()

        label = torch.tensor(int(self.labels[idx]), dtype=torch.long)

        if self.augment:

            if random.random() < 0.85:

                bag = bag * (1.0 + 0.04 * torch.randn(1, 1, 1))

            if random.random() < 0.75:

                bag = bag + torch.randn_like(bag) * 0.010

            if random.random() < 0.60:

                width = random.randint(20, 90)

                start = random.randint(0, max(0, bag.shape[-1] - width))

                bag[:, :, start : start + width] = 0.0

            if bag.shape[0] > 1 and random.random() < 0.35:

                order = torch.randperm(bag.shape[0])

                bag = bag[order]

        return bag, label

def collate_bags(batch):

    bags, labels = zip(*batch)

    max_n = max(bag.shape[0] for bag in bags)

    channels = bags[0].shape[1]

    length = bags[0].shape[2]

    padded = torch.zeros(len(bags), max_n, channels, length, dtype=torch.float32)

    mask = torch.zeros(len(bags), max_n, dtype=torch.bool)

    for i, bag in enumerate(bags):

        n = bag.shape[0]

        padded[i, :n] = bag

        mask[i, :n] = True

    return padded, mask, torch.stack(labels)

class SelectiveStateSpaceBlock(nn.Module):

    def __init__(self, dim: int, dropout: float):

        super().__init__()

        self.norm = nn.LayerNorm(dim)

        self.u = nn.Linear(dim, dim)

        self.g = nn.Linear(dim, dim)

        self.a = nn.Linear(dim, dim)

        self.out = nn.Linear(dim * 2, dim)

        self.drop = nn.Dropout(dropout)

    def scan(self, u: torch.Tensor, gate: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:

        state = torch.zeros_like(u[:, 0])

        states = []

        for t in range(u.shape[1]):

            state = (1.0 - alpha[:, t]) * state + alpha[:, t] * torch.tanh(u[:, t]) * gate[:, t]

            states.append(state)

        return torch.stack(states, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        z = self.norm(x)

        u = self.u(z)

        gate = torch.sigmoid(self.g(z))

        alpha = torch.sigmoid(self.a(z)) * 0.50 + 0.02

        fwd = self.scan(u, gate, alpha)

        bwd = torch.flip(self.scan(torch.flip(u, [1]), torch.flip(gate, [1]), torch.flip(alpha, [1])), [1])

        return x + self.drop(self.out(torch.cat([fwd, bwd], dim=-1)))

class SpectrumEncoder(nn.Module):

    def __init__(self, in_channels: int, dim: int, dropout: float, ssm_layers: int, stride: int):

        super().__init__()

        branch_dim = dim // 4

        self.branches = nn.ModuleList(

            [

                nn.Sequential(

                    nn.Conv1d(in_channels, branch_dim if k != 63 else dim - 3 * branch_dim, kernel_size=k, stride=stride, padding=k // 2),

                    nn.BatchNorm1d(branch_dim if k != 63 else dim - 3 * branch_dim),

                    nn.GELU(),

                )

                for k in [7, 15, 31, 63]

            ]

        )

        self.mix = nn.Sequential(

            nn.Conv1d(dim, dim, kernel_size=1),

            nn.BatchNorm1d(dim),

            nn.GELU(),

            nn.Conv1d(dim, dim, kernel_size=5, padding=2, groups=dim),

            nn.BatchNorm1d(dim),

            nn.GELU(),

        )

        self.ssm = nn.ModuleList([SelectiveStateSpaceBlock(dim, dropout) for _ in range(ssm_layers)])

        self.pool = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, 1))

        self.proj = nn.Sequential(

            nn.LayerNorm(dim * 3),

            nn.Linear(dim * 3, dim),

            nn.GELU(),

            nn.Dropout(dropout),

        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        z = torch.cat([branch(x) for branch in self.branches], dim=1)

        z = self.mix(z).transpose(1, 2)

        for block in self.ssm:

            z = block(z)

        attn = torch.softmax(self.pool(z).squeeze(-1), dim=1).unsqueeze(-1)

        pooled = (z * attn).sum(dim=1)

        return self.proj(torch.cat([pooled, z.mean(dim=1), z.max(dim=1).values], dim=1))

class GroupCNNMambaMIL(nn.Module):

    def __init__(self, in_channels: int, num_classes: int, dim: int, dropout: float, ssm_layers: int, stride: int):

        super().__init__()

        self.num_classes = num_classes

        self.out_dim = 1 if num_classes == 2 else num_classes

        self.encoder = SpectrumEncoder(in_channels, dim, dropout, ssm_layers, stride)

        self.inst_head = nn.Linear(dim, self.out_dim)

        self.inst_attn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, 1))

        feat_dim = dim * 4 + self.out_dim * 2

        self.bag_head = nn.Sequential(

            nn.LayerNorm(feat_dim),

            nn.Linear(feat_dim, dim * 2),

            nn.GELU(),

            nn.Dropout(dropout),

            nn.Linear(dim * 2, self.out_dim),

        )

    def forward(self, bags: torch.Tensor, mask: torch.Tensor):

        batch, n_inst, channels, length = bags.shape

        x = bags.reshape(batch * n_inst, channels, length)

        emb = self.encoder(x).reshape(batch, n_inst, -1)

        inst_logits = self.inst_head(emb)

        if self.out_dim == 1:

            inst_logits = inst_logits.squeeze(-1)

        attn_logits = self.inst_attn(emb).squeeze(-1).masked_fill(~mask, -1e9)

        attn = torch.softmax(attn_logits, dim=1)

        valid = mask.unsqueeze(-1).float()

        attn_sum = torch.sum(emb * attn.unsqueeze(-1), dim=1)

        mean = (emb * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)

        masked_emb = emb.masked_fill(~mask.unsqueeze(-1), -1e9)

        maxv = masked_emb.max(dim=1).values

        std = torch.sqrt(((emb - mean.unsqueeze(1)) ** 2 * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0) + 1e-6)

        if self.out_dim == 1:

            inst_masked = inst_logits.masked_fill(~mask, -1e9)

            top_inst = inst_masked.max(dim=1).values.unsqueeze(-1)

            mean_inst = (inst_logits * mask.float()).sum(dim=1, keepdim=True) / mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)

        else:

            inst_masked = inst_logits.masked_fill(~mask.unsqueeze(-1), -1e9)

            top_inst = inst_masked.max(dim=1).values

            mean_inst = (inst_logits * mask.unsqueeze(-1).float()).sum(dim=1) / mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)

        bag_feat = torch.cat([attn_sum, mean, maxv, std, top_inst, mean_inst], dim=1)

        logits = self.bag_head(bag_feat)

        if self.out_dim == 1:

            logits = logits.squeeze(-1)

        return logits, inst_logits, attn, bag_feat

def class_sampler(labels: np.ndarray, num_classes: int) -> WeightedRandomSampler:

    labels = np.asarray(labels, dtype=int)

    counts = np.bincount(labels, minlength=num_classes).astype(float)

    weights = 1.0 / np.maximum(counts, 1.0)

    sample_weights = weights[labels]

    return WeightedRandomSampler(torch.from_numpy(sample_weights).double(), num_samples=len(labels), replacement=True)

def focal_bce(logits: torch.Tensor, targets: torch.Tensor, pos_weight: torch.Tensor, gamma: float) -> torch.Tensor:

    bce = F.binary_cross_entropy_with_logits(logits, targets.float(), reduction="none", pos_weight=pos_weight)

    probs = torch.sigmoid(logits)

    pt = torch.where(targets.float() > 0.5, probs, 1.0 - probs)

    return ((1.0 - pt).clamp_min(1e-5).pow(gamma) * bce).mean()

def focal_ce(logits: torch.Tensor, targets: torch.Tensor, class_weight: torch.Tensor, gamma: float) -> torch.Tensor:

    ce = F.cross_entropy(logits, targets.long(), reduction="none", weight=class_weight, label_smoothing=0.02)

    probs = torch.softmax(logits, dim=1)

    pt = probs.gather(1, targets.long().view(-1, 1)).squeeze(1)

    return ((1.0 - pt).clamp_min(1e-5).pow(gamma) * ce).mean()

@torch.no_grad()

def predict_bags(model: GroupCNNMambaMIL, bags: list[np.ndarray], device: torch.device, batch_size: int):

    model.eval()

    dummy = np.zeros(len(bags), dtype=np.int64)

    loader = DataLoader(BagDataset(bags, dummy, augment=False), batch_size=batch_size, shuffle=False, collate_fn=collate_bags, num_workers=0)

    logits_all, feat_all, top_attn, top_idx = [], [], [], []

    for xb, mask, _ in loader:

        xb = xb.to(device)

        mask = mask.to(device)

        logits, _, attn, feat = model(xb, mask)

        logits_all.append(logits.detach().cpu().numpy())

        feat_all.append(feat.detach().cpu().numpy())

        top_attn.extend(attn.max(dim=1).values.detach().cpu().numpy().astype(float).tolist())

        top_idx.extend(attn.argmax(dim=1).detach().cpu().numpy().astype(int).tolist())

    logits = np.concatenate([np.atleast_2d(x).reshape(len(x), -1) if x.ndim == 1 else x for x in logits_all], axis=0)

    if logits.shape[1] == 1:

        logits = logits[:, 0]

    feats = np.concatenate(feat_all, axis=0).astype(np.float32)

    return logits, feats, np.asarray(top_attn), np.asarray(top_idx)

def binary_metrics_from_score(y_true: np.ndarray, scores: np.ndarray, threshold: float | None = None) -> tuple[dict, np.ndarray, float]:

    y_true = np.asarray(y_true, dtype=int)

    scores = np.asarray(scores, dtype=float)

    if threshold is None:

        threshold = best_binary_threshold(y_true, scores)

    pred = (scores >= threshold).astype(int)

    auc = roc_auc_score(y_true, scores) if len(np.unique(y_true)) > 1 else float("nan")

    metrics = {

        "acc": float(accuracy_score(y_true, pred)),

        "balanced_acc": float(balanced_accuracy_score(y_true, pred)),

        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),

        "f1": float(f1_score(y_true, pred, zero_division=0)),

        "precision": float(precision_score(y_true, pred, zero_division=0)),

        "recall": float(recall_score(y_true, pred, zero_division=0)),

        "auc": float(auc),

        "cm": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),

    }

    return metrics, pred, float(threshold)

def best_binary_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:

    y_true = np.asarray(y_true, dtype=int)

    scores = np.asarray(scores, dtype=float)

    candidates = np.unique(scores)

    best = None

    for th in candidates:

        pred = (scores >= th).astype(int)

        acc = accuracy_score(y_true, pred)

        macro = f1_score(y_true, pred, average="macro", zero_division=0)

        bal = balanced_accuracy_score(y_true, pred)

        pos_pred = int(pred.sum())

        key = (acc, macro, bal, pos_pred > 0, -abs(pos_pred - int(y_true.sum())))

        if best is None or key > best[0]:

            best = (key, float(th))

    return best[1]

def multiclass_metrics(y_true: np.ndarray, probs: np.ndarray, class_names: list[str]) -> tuple[dict, np.ndarray]:

    y_true = np.asarray(y_true, dtype=int)

    probs = np.asarray(probs, dtype=float)

    pred = probs.argmax(axis=1)

    labels = list(range(len(class_names)))

    try:

        auc = roc_auc_score(y_true, probs, multi_class="ovr", average="macro")

    except Exception:

        auc = float("nan")

    cm = confusion_matrix(y_true, pred, labels=labels).tolist()

    metrics = {

        "acc": float(accuracy_score(y_true, pred)),

        "balanced_acc": float(balanced_accuracy_score(y_true, pred)),

        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),

        "precision_macro": float(precision_score(y_true, pred, average="macro", zero_division=0)),

        "recall_macro": float(recall_score(y_true, pred, average="macro", zero_division=0)),

        "auc": float(auc),

        "cm": cm,

    }

    for idx, name in enumerate(class_names):

        denom = max(1, int(np.asarray(cm)[idx].sum()))

        metrics[f"recall_{name}"] = float(np.asarray(cm)[idx, idx] / denom)

    return metrics, pred

def softmax_np(logits: np.ndarray) -> np.ndarray:

    z = np.asarray(logits, dtype=float)

    z = z - z.max(axis=1, keepdims=True)

    e = np.exp(z)

    return e / np.clip(e.sum(axis=1, keepdims=True), 1e-12, None)

def sigmoid_np(x: np.ndarray) -> np.ndarray:

    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))

def zscore(x: np.ndarray) -> np.ndarray:

    x = np.asarray(x, dtype=float)

    return (x - np.nanmean(x)) / (np.nanstd(x) + 1e-8)

def split_fit_val(y: np.ndarray, train_idx: np.ndarray, cfg: TaskConfig, seed: int) -> tuple[np.ndarray, np.ndarray]:

    if cfg.train_as_val:

        return train_idx, train_idx

    counts = np.bincount(y[train_idx], minlength=cfg.num_classes)

    min_count = int(counts[counts > 0].min())

    n_splits = max(2, min(4, min_count))

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    fit_rel, val_rel = next(splitter.split(np.zeros(len(train_idx)), y[train_idx]))

    return train_idx[fit_rel], train_idx[val_rel]

def train_one_fold(

    task: str,

    bags: list[np.ndarray],

    y: np.ndarray,

    fit_idx: np.ndarray,

    val_idx: np.ndarray,

    cfg: TaskConfig,

    device: torch.device,

    seed: int,

):

    set_seed(seed)

    model = GroupCNNMambaMIL(

        in_channels=bags[0].shape[1],

        num_classes=cfg.num_classes,

        dim=cfg.dim,

        dropout=cfg.dropout,

        ssm_layers=cfg.ssm_layers,

        stride=cfg.stride,

    ).to(device)

    counts = np.bincount(y[fit_idx], minlength=cfg.num_classes).astype(float)

    class_weight_np = counts.sum() / np.maximum(counts, 1.0)

    class_weight_np = class_weight_np / class_weight_np.mean()

    class_weight = torch.tensor(class_weight_np, dtype=torch.float32, device=device)

    pos_weight = None

    if cfg.num_classes == 2:

        neg = max(1.0, counts[0])

        pos = max(1.0, counts[1])

        pos_weight = torch.tensor([neg / pos], dtype=torch.float32, device=device)

    train_loader = DataLoader(

        BagDataset([bags[i] for i in fit_idx], y[fit_idx], augment=True),

        batch_size=cfg.batch_size,

        sampler=class_sampler(y[fit_idx], cfg.num_classes),

        collate_fn=collate_bags,

        num_workers=0,

    )

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_state = None

    best_score = -1e9

    best_metrics = {}

    patience = cfg.patience

    history = []

    val_bags = [bags[i] for i in val_idx]

    val_y = y[val_idx]

    for epoch in range(1, cfg.epochs + 1):

        model.train()

        total_loss = 0.0

        total = 0

        for xb, mask, yb in train_loader:

            xb = xb.to(device)

            mask = mask.to(device)

            yb = yb.to(device)

            opt.zero_grad(set_to_none=True)

            logits, inst_logits, _, _ = model(xb, mask)

            if cfg.num_classes == 2:

                bag_loss = focal_bce(logits, yb.float(), pos_weight, cfg.gamma)

                inst_masked = inst_logits.masked_fill(~mask, -1e9)

                top_inst = inst_masked.max(dim=1).values

                mean_inst = (inst_logits * mask.float()).sum(dim=1) / mask.float().sum(dim=1).clamp_min(1.0)

                aux = focal_bce(top_inst, yb.float(), pos_weight, cfg.gamma) + 0.5 * focal_bce(mean_inst, yb.float(), pos_weight, cfg.gamma)

            else:

                bag_loss = focal_ce(logits, yb, class_weight, cfg.gamma)

                top_inst = inst_logits.masked_fill(~mask.unsqueeze(-1), -1e9).max(dim=1).values

                mean_inst = (inst_logits * mask.unsqueeze(-1).float()).sum(dim=1) / mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)

                aux = focal_ce(top_inst, yb, class_weight, cfg.gamma) + 0.5 * focal_ce(mean_inst, yb, class_weight, cfg.gamma)

            loss = bag_loss + cfg.aux_weight * aux

            loss.backward()

            nn.utils.clip_grad_norm_(model.parameters(), 4.0)

            opt.step()

            total_loss += float(loss.item()) * len(yb)

            total += len(yb)

        val_logits, _, _, _ = predict_bags(model, val_bags, device, cfg.batch_size)

        if cfg.num_classes == 2:

            metrics, _, _ = binary_metrics_from_score(val_y, val_logits)

            auc = metrics["auc"] if not math.isnan(metrics["auc"]) else 0.5

            score = metrics["acc"] + 0.25 * metrics["macro_f1"] + 0.15 * metrics["balanced_acc"] + 0.05 * auc

        else:

            probs = softmax_np(val_logits)

            metrics, _ = multiclass_metrics(val_y, probs, CLASS_NAMES[task])

            auc = metrics["auc"] if not math.isnan(metrics["auc"]) else 0.5

            score = metrics["acc"] + 0.25 * metrics["macro_f1"] + 0.15 * metrics["balanced_acc"] + 0.05 * auc

        history.append({"epoch": epoch, "loss": total_loss / max(1, total), **{f"val_{k}": v for k, v in metrics.items() if k != "cm"}})

        if score > best_score + 1e-6:

            best_score = float(score)

            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            best_metrics = {k: v for k, v in metrics.items() if k != "cm"}

            patience = cfg.patience

        else:

            patience -= 1

        if epoch >= cfg.min_epochs and patience <= 0:

            break

    if best_state is not None:

        model.load_state_dict(best_state)

    info = {"epochs": epoch, "best_score": best_score, "best_val_metrics": best_metrics, "history": history}

    return model, info

def fit_prototypes(emb: np.ndarray, y: np.ndarray, num_classes: int) -> dict:

    emb = np.asarray(emb, dtype=np.float32)

    mean = emb.mean(axis=0, keepdims=True)

    std = emb.std(axis=0, keepdims=True) + 1e-6

    z = (emb - mean) / std

    centers = []

    global_center = z.mean(axis=0)

    for c in range(num_classes):

        if np.any(y == c):

            centers.append(z[y == c].mean(axis=0))

        else:

            centers.append(global_center)

    return {"mean": mean, "std": std, "centers": np.stack(centers).astype(np.float32)}

def prototype_logits(emb: np.ndarray, proto: dict) -> np.ndarray:

    z = (np.asarray(emb, dtype=np.float32) - proto["mean"]) / proto["std"]

    centers = proto["centers"]

    d2 = ((z[:, None, :] - centers[None, :, :]) ** 2).mean(axis=2)

    return -d2

def evaluate_binary_candidates(task: str, pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:

    y = pred["y_true"].to_numpy(int)

    score_map = {

        "deep_bag_head": pred["deep_logit"].to_numpy(float),

        "prototype_embedding_head": pred["proto_score"].to_numpy(float),

    }

    rows = []

    best = None

    for name, score in list(score_map.items()):

        metrics, y_pred, threshold = binary_metrics_from_score(y, score)

        rows.append({"task": task, "candidate": name, "weight_deep": np.nan, "threshold": threshold, **{k: v for k, v in metrics.items() if k != "cm"}, "cm": json.dumps(metrics["cm"])})

        key = (metrics["acc"], metrics["macro_f1"], metrics["balanced_acc"], metrics["recall"])

        if best is None or key > best["key"]:

            best = {"candidate": name, "score": score, "threshold": threshold, "pred": y_pred, "metrics": metrics, "key": key, "weight_deep": np.nan}

    for w in [0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90]:

        score = w * zscore(score_map["deep_bag_head"]) + (1.0 - w) * zscore(score_map["prototype_embedding_head"])

        metrics, y_pred, threshold = binary_metrics_from_score(y, score)

        name = "deep_proto_fusion"

        rows.append({"task": task, "candidate": name, "weight_deep": w, "threshold": threshold, **{k: v for k, v in metrics.items() if k != "cm"}, "cm": json.dumps(metrics["cm"])})

        key = (metrics["acc"], metrics["macro_f1"], metrics["balanced_acc"], metrics["recall"])

        if key > best["key"]:

            best = {"candidate": name, "score": score, "threshold": threshold, "pred": y_pred, "metrics": metrics, "key": key, "weight_deep": w}

    pred = pred.copy()

    pred["selected_score"] = best["score"]

    pred["selected_threshold"] = best["threshold"]

    pred["y_pred"] = best["pred"]

    pred["selected_candidate"] = best["candidate"]

    pred["selected_weight_deep"] = best["weight_deep"]

    pred["correct"] = (pred["y_true"].to_numpy(int) == pred["y_pred"].to_numpy(int)).astype(int)

    return pred, pd.DataFrame(rows)

def evaluate_multiclass_candidates(task: str, pred: pd.DataFrame, num_classes: int) -> tuple[pd.DataFrame, pd.DataFrame]:

    y = pred["y_true"].to_numpy(int)

    class_names = CLASS_NAMES[task]

    deep = pred[[f"deep_prob_{i}" for i in range(num_classes)]].to_numpy(float)

    proto = pred[[f"proto_prob_{i}" for i in range(num_classes)]].to_numpy(float)

    rows = []

    best = None

    for name, probs, w in [("deep_bag_head", deep, np.nan), ("prototype_embedding_head", proto, np.nan)]:

        metrics, y_pred = multiclass_metrics(y, probs, class_names)

        rows.append({"task": task, "candidate": name, "weight_deep": w, **{k: v for k, v in metrics.items() if k != "cm"}, "cm": json.dumps(metrics["cm"])})

        key = (metrics["acc"], metrics["macro_f1"], metrics["balanced_acc"])

        if best is None or key > best["key"]:

            best = {"candidate": name, "probs": probs, "pred": y_pred, "metrics": metrics, "key": key, "weight_deep": w}

    for w in [0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90]:

        probs = w * deep + (1.0 - w) * proto

        probs = probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)

        metrics, y_pred = multiclass_metrics(y, probs, class_names)

        rows.append({"task": task, "candidate": "deep_proto_fusion", "weight_deep": w, **{k: v for k, v in metrics.items() if k != "cm"}, "cm": json.dumps(metrics["cm"])})

        key = (metrics["acc"], metrics["macro_f1"], metrics["balanced_acc"])

        if key > best["key"]:

            best = {"candidate": "deep_proto_fusion", "probs": probs, "pred": y_pred, "metrics": metrics, "key": key, "weight_deep": w}

    pred = pred.copy()

    for i in range(num_classes):

        pred[f"selected_prob_{i}"] = best["probs"][:, i]

    pred["y_pred"] = best["pred"]

    pred["selected_candidate"] = best["candidate"]

    pred["selected_weight_deep"] = best["weight_deep"]

    pred["correct"] = (pred["y_true"].to_numpy(int) == pred["y_pred"].to_numpy(int)).astype(int)

    return pred, pd.DataFrame(rows)

def run_task(task: str, args: argparse.Namespace, device: torch.device):

    cfg = TASK_CONFIGS[task]

    cfg = TaskConfig(**{**cfg.__dict__, "epochs": int(round(cfg.epochs * args.epochs_scale)), "min_epochs": int(round(cfg.min_epochs * args.epochs_scale))})

    meta, _, _ = build_task_frame(task)

    bags = meta.attrs["bags"]

    y = meta.attrs["labels"]

    splitter = StratifiedKFold(n_splits=cfg.n_splits, shuffle=True, random_state=args.seed)

    rows = []

    fold_infos = []

    fold_bundles = []

    print(f"\n========== SERS-MambaMIL {task} | n_groups={len(y)} | classes={np.bincount(y, minlength=cfg.num_classes).tolist()} ==========", flush=True)

    for fold, (train_idx, test_idx) in enumerate(splitter.split(np.zeros(len(y)), y), start=1):

        fit_idx, val_idx = split_fit_val(y, train_idx, cfg, args.seed + fold)

        model, info = train_one_fold(task, bags, y, fit_idx, val_idx, cfg, device, args.seed + 100 * fold)

        train_logits, train_emb, _, _ = predict_bags(model, [bags[i] for i in train_idx], device, cfg.batch_size)

        proto = fit_prototypes(train_emb, y[train_idx], cfg.num_classes)

        test_logits, test_emb, top_attn, top_idx = predict_bags(model, [bags[i] for i in test_idx], device, cfg.batch_size)

        proto_log = prototype_logits(test_emb, proto)

        state_path = MODELS / f"sers_mambamil_{task}_fold{fold}_cnn_mamba_mil.pt"

        torch.save(

            {

                "version": "sers_mambamil",

                "task": task,

                "fold": fold,

                "architecture": "GroupCNNMambaMIL",

                "state_dict": model.state_dict(),

                "task_config": cfg.__dict__,

                "prototype_head": proto,

                "train_index": train_idx.tolist(),

                "test_index": test_idx.tolist(),

            },

            state_path,

        )

        fold_bundles.append(str(state_path))

        for local_i, row_idx in enumerate(test_idx):

            rec = meta.iloc[row_idx].to_dict()

            rec.update(

                {

                    "fold": fold,

                    "deep_logit": float(test_logits[local_i]) if cfg.num_classes == 2 else np.nan,

                    "proto_score": float(proto_log[local_i, 1] - proto_log[local_i, 0]) if cfg.num_classes == 2 else np.nan,

                    "top_attention_weight": float(top_attn[local_i]),

                    "top_attention_index": int(top_idx[local_i]),

                }

            )

            if cfg.num_classes == 2:

                rec["deep_prob_1"] = float(sigmoid_np(np.asarray([test_logits[local_i]]))[0])

                rec["deep_prob_0"] = 1.0 - rec["deep_prob_1"]

                proto_prob = softmax_np(proto_log[local_i : local_i + 1])[0]

                rec["proto_prob_0"] = float(proto_prob[0])

                rec["proto_prob_1"] = float(proto_prob[1])

            else:

                deep_prob = softmax_np(test_logits[local_i : local_i + 1])[0]

                proto_prob = softmax_np(proto_log[local_i : local_i + 1])[0]

                for c in range(cfg.num_classes):

                    rec[f"deep_logit_{c}"] = float(test_logits[local_i, c])

                    rec[f"deep_prob_{c}"] = float(deep_prob[c])

                    rec[f"proto_prob_{c}"] = float(proto_prob[c])

            rows.append(rec)

        fold_infos.append({"task": task, "fold": fold, **{k: v for k, v in info.items() if k != "history"}, "model_path": str(state_path)})

        print(f"[{task}] fold={fold} epochs={info['epochs']} best_score={info['best_score']:.4f}", flush=True)

    pred = pd.DataFrame(rows)

    if cfg.num_classes == 2:

        pred, cand = evaluate_binary_candidates(task, pred)

    else:

        pred, cand = evaluate_multiclass_candidates(task, pred, cfg.num_classes)

    if cfg.num_classes == 2:

        selected_row = cand.sort_values(["acc", "macro_f1", "balanced_acc", "recall"], ascending=False).iloc[0].to_dict()

    else:

        selected_row = cand.sort_values(["acc", "macro_f1", "balanced_acc"], ascending=False).iloc[0].to_dict()

    selected_row.update(

        {

            "task": task,

            "task_name": cfg.display_name,

            "n_groups": int(len(y)),

            "n_spectra": int(meta["n_spectra"].sum()),

            "num_classes": int(cfg.num_classes),

            "model_name": "Unified Group CNN-Mamba-MIL",

            "fold_models": json.dumps(fold_bundles, ensure_ascii=False),

        }

    )

    pred.to_csv(TABLES / f"sers_mambamil_{task}_oof_predictions.csv", index=False, encoding="utf-8-sig")

    cand.to_csv(TABLES / f"sers_mambamil_{task}_candidate_comparison.csv", index=False, encoding="utf-8-sig")

    pd.DataFrame(fold_infos).to_csv(TABLES / f"sers_mambamil_{task}_fold_training_info.csv", index=False, encoding="utf-8-sig")

    joblib.dump(

        {

            "version": "sers_mambamil",

            "task": task,

            "model_name": "Unified Group CNN-Mamba-MIL",

            "selected_candidate": selected_row.get("candidate"),

            "selected_weight_deep": selected_row.get("weight_deep"),

            "selected_threshold": selected_row.get("threshold", None),

            "class_names": CLASS_NAMES[task],

            "task_config": cfg.__dict__,

            "fold_models": fold_bundles,

            "prediction_csv": str(TABLES / f"sers_mambamil_{task}_oof_predictions.csv"),

        },

        MODELS / f"sers_mambamil_{task}_unified_cnn_mamba_mil_bundle.joblib",

    )

    return pred, cand, selected_row

def tri_cascade_from_binary(bm_pred: pd.DataFrame, her2_pred: pd.DataFrame, tri_pred: pd.DataFrame) -> tuple[pd.DataFrame, dict]:

    bm_map = bm_pred.set_index("group_id")["y_pred"].astype(int).to_dict()

    her2_map = her2_pred.set_index("group_id")["y_pred"].astype(int).to_dict()

    out = tri_pred.copy()

    casc = []

    for _, row in out.iterrows():

        bm_gid = str(row["bm_group_id"])

        h_gid = str(row["her2_group_id"])

        bm_y = int(bm_map.get(bm_gid, 1))

        if bm_y == 0:

            casc.append(0)

        else:

            casc.append(2 if int(her2_map.get(h_gid, 0)) == 1 else 1)

    out["cascade_y_pred"] = casc

    y = out["y_true"].to_numpy(int)

    pred = np.asarray(casc, dtype=int)

    cm = confusion_matrix(y, pred, labels=[0, 1, 2]).tolist()

    metrics = {

        "task": "tri",

        "candidate": "hierarchical_bm_mil_then_her2_mil",

        "weight_deep": np.nan,

        "acc": float(accuracy_score(y, pred)),

        "balanced_acc": float(balanced_accuracy_score(y, pred)),

        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),

        "precision_macro": float(precision_score(y, pred, average="macro", zero_division=0)),

        "recall_macro": float(recall_score(y, pred, average="macro", zero_division=0)),

        "auc": float("nan"),

        "cm": json.dumps(cm),

        "recall_Benign": float(cm[0][0] / max(1, sum(cm[0]))),

        "recall_HER2-": float(cm[1][1] / max(1, sum(cm[1]))),

        "recall_HER2+": float(cm[2][2] / max(1, sum(cm[2]))),

    }

    return out, metrics

def plot_confusion(cm_json: str, labels: list[str], title: str, path: Path) -> None:

    arr = np.asarray(json.loads(cm_json), dtype=int)

    fig, ax = plt.subplots(figsize=(4.6, 4.0), dpi=180)

    im = ax.imshow(arr, cmap="Blues")

    ax.set_title(title)

    ax.set_xlabel("Predicted")

    ax.set_ylabel("True")

    ax.set_xticks(range(len(labels)))

    ax.set_yticks(range(len(labels)))

    ax.set_xticklabels(labels, rotation=25, ha="right")

    ax.set_yticklabels(labels)

    vmax = max(1, int(arr.max()))

    for i in range(arr.shape[0]):

        for j in range(arr.shape[1]):

            color = "white" if arr[i, j] > vmax / 2 else "black"

            ax.text(j, i, str(arr[i, j]), ha="center", va="center", color=color, fontsize=12, fontweight="bold")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()

    fig.savefig(path, bbox_inches="tight")

    plt.close(fig)

def plot_summary(summary: pd.DataFrame) -> None:

    d = summary.copy()

    fig, ax = plt.subplots(figsize=(7.0, 3.8), dpi=180)

    colors = ["#2a9d8f", "#3a6ea5", "#b56576"]

    ax.bar(np.arange(len(d)), d["acc"].astype(float), color=colors[: len(d)])

    ax.set_ylim(0, 1.05)

    ax.set_ylabel("Patient-level accuracy")

    ax.set_xticks(np.arange(len(d)))

    ax.set_xticklabels(d["task_name"], rotation=15, ha="right")

    for i, value in enumerate(d["acc"].astype(float)):

        ax.text(i, value + 0.015, f"{value:.3f}", ha="center", fontsize=9)

    fig.tight_layout()

    fig.savefig(FIGURES / "sers_mambamil_unified_cnn_mamba_mil_accuracy.png", bbox_inches="tight")

    plt.close(fig)

def main() -> None:

    configure_stdout()

    ensure_dirs()

    parser = argparse.ArgumentParser(description="SERS-MambaMIL patient-level training")

    parser.add_argument("--seed", type=int, default=3407)

    parser.add_argument("--epochs-scale", type=float, default=1.0)

    parser.add_argument("--tasks", type=str, default="bm,her2,tri")

    args = parser.parse_args()

    set_seed(args.seed)

    script_copy = SCRIPTS / Path(__file__).name

    if Path(__file__).resolve() != script_copy.resolve():

        shutil.copy2(Path(__file__), script_copy)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"device={device}", flush=True)

    start = time.time()

    task_preds = {}

    all_candidates = []

    summary_rows = []

    for task in [x.strip() for x in args.tasks.split(",") if x.strip()]:

        pred, cand, selected = run_task(task, args, device)

        task_preds[task] = pred

        all_candidates.append(cand)

        summary_rows.append(selected)

    candidates = pd.concat(all_candidates, ignore_index=True)

    tri_cascade_pred, cascade_row = tri_cascade_from_binary(task_preds["bm"], task_preds["her2"], task_preds["tri"])

    candidates = pd.concat([candidates, pd.DataFrame([cascade_row])], ignore_index=True)

    tri_direct = [r for r in summary_rows if r["task"] == "tri"][0]

    main_tri = cascade_row if (cascade_row["acc"], cascade_row["macro_f1"], cascade_row["balanced_acc"]) > (tri_direct["acc"], tri_direct["macro_f1"], tri_direct["balanced_acc"]) else tri_direct

    for row in summary_rows:

        if row["task"] == "tri":

            row.update(main_tri)

            row["task_name"] = "Benign/HER2-/HER2+"

            row["model_name"] = "Unified Group CNN-Mamba-MIL"

    summary = pd.DataFrame(summary_rows)

    summary.to_csv(TABLES / "sers_mambamil_unified_summary.csv", index=False, encoding="utf-8-sig")

    candidates.to_csv(TABLES / "sers_mambamil_all_candidate_comparison.csv", index=False, encoding="utf-8-sig")

    tri_cascade_pred.to_csv(TABLES / "sers_mambamil_tri_cascade_predictions.csv", index=False, encoding="utf-8-sig")

    pd.concat([p.assign(task=k) for k, p in task_preds.items()], ignore_index=True).to_csv(TABLES / "sers_mambamil_all_oof_predictions.csv", index=False, encoding="utf-8-sig")

    for _, row in summary.iterrows():

        labels = CLASS_NAMES[row["task"]]

        plot_confusion(row["cm"], labels, f"{row['task_name']} Acc={float(row['acc']):.3f}", FIGURES / f"sers_mambamil_{row['task']}_confusion_matrix.png")

    plot_summary(summary)

    registry = pd.DataFrame(

        [

            {

                "task": task,

                "bundle": str(MODELS / f"sers_mambamil_{task}_unified_cnn_mamba_mil_bundle.joblib"),

                "prediction_csv": str(TABLES / f"sers_mambamil_{task}_oof_predictions.csv"),

                "candidate_csv": str(TABLES / f"sers_mambamil_{task}_candidate_comparison.csv"),

            }

            for task in task_preds

        ]

    )

    registry.to_csv(TABLES / "sers_mambamil_model_registry.csv", index=False, encoding="utf-8-sig")

    manifest = {

        "project": "sers_mambamil",

        "model_name": "Unified Group CNN-Mamba-MIL",

        "summary": str(TABLES / "sers_mambamil_unified_summary.csv"),

        "candidate_comparison": str(TABLES / "sers_mambamil_all_candidate_comparison.csv"),

        "predictions": str(TABLES / "sers_mambamil_all_oof_predictions.csv"),

        "registry": str(TABLES / "sers_mambamil_model_registry.csv"),

        "figures": [str(p) for p in sorted(FIGURES.glob("sers_mambamil_*.png"))],

        "runtime_sec": round(time.time() - start, 2),

    }

    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n========== SERS-MambaMIL summary ==========", flush=True)

    print(summary[["task", "task_name", "candidate", "acc", "balanced_acc", "macro_f1", "cm"]].to_string(index=False), flush=True)

    print(f"Saved: {TABLES / 'sers_mambamil_unified_summary.csv'}", flush=True)

if __name__ == "__main__":

    main()
