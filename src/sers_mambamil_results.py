from __future__ import annotations

import ast
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

CLASS_LABELS = {
    "bm": ["Benign", "Malignant"],
    "her2": ["HER2-", "HER2+"],
    "tri": ["Benign", "HER2-", "HER2+"],
}

def _parse_matrix(value: str) -> np.ndarray:
    return np.asarray(ast.literal_eval(value), dtype=int)

def plot_confusion_matrix(matrix: np.ndarray, labels: list[str], title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 4.0), dpi=180)
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_yticklabels(labels)
    vmax = max(1, int(matrix.max()))
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            color = "white" if matrix[i, j] > vmax / 2 else "black"
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color=color, fontsize=11)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)

def plot_summary(summary: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 3.5), dpi=180)
    values = summary["acc"].astype(float).to_numpy()
    ax.bar(np.arange(len(values)), values, color=["#2a9d8f", "#3a6ea5", "#b56576"][: len(values)])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Patient-level accuracy")
    ax.set_xticks(np.arange(len(values)))
    ax.set_xticklabels(summary["task_name"], rotation=18, ha="right")
    for i, value in enumerate(values):
        ax.text(i, value + 0.015, f"{value:.3f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)

def main() -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    summary = pd.read_csv(RESULTS_DIR / "summary.csv")
    for _, row in summary.iterrows():
        task = row["task"]
        matrix = _parse_matrix(row["cm"])
        plot_confusion_matrix(matrix, CLASS_LABELS[task], f"{row['task_name']} Acc={float(row['acc']):.3f}", FIGURES_DIR / f"{task}_confusion_matrix.png")
    plot_summary(summary, FIGURES_DIR / "accuracy_summary.png")
    print(summary[["task", "task_name", "n_groups", "acc", "balanced_acc", "macro_f1", "cm"]].to_string(index=False))

if __name__ == "__main__":
    main()
