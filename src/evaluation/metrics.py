from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.utils.io import write_json
from src.utils.config import get_config
from src.utils.labels import get_label_to_class


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob_positive: np.ndarray,
    class_names: tuple[str, str],
) -> dict:
    config = get_config()
    label_to_name = get_label_to_class(config)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    unique_classes = np.unique(y_true)
    roc_auc = None
    pr_auc = None
    if len(unique_classes) > 1:
        roc_auc = float(roc_auc_score(y_true, y_prob_positive))
        pr_auc = float(average_precision_score(y_true, y_prob_positive))

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "infected_precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "infected_recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "infected_f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "specificity_uninfected": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        "sensitivity_infected": float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            target_names=[label_to_name[0], label_to_name[1]],
            output_dict=True,
            zero_division=0,
        ),
    }


def save_confusion_matrix_figure(confusion: np.ndarray, class_names: tuple[str, str], output_path: Path) -> None:
    config = get_config()
    label_to_name = get_label_to_class(config)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        confusion,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[label_to_name[0], label_to_name[1]],
        yticklabels=[label_to_name[0], label_to_name[1]],
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_roc_curve(y_true: np.ndarray, y_prob_positive: np.ndarray, output_path: Path) -> None:
    if len(np.unique(y_true)) < 2:
        return
    fpr, tpr, _ = roc_curve(y_true, y_prob_positive)
    roc_auc = roc_auc_score(y_true, y_prob_positive)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.4f}", linewidth=2)
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_pr_curve(y_true: np.ndarray, y_prob_positive: np.ndarray, output_path: Path) -> None:
    if len(np.unique(y_true)) < 2:
        return
    precision, recall, _ = precision_recall_curve(y_true, y_prob_positive)
    pr_auc = average_precision_score(y_true, y_prob_positive)
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, label=f"PR-AUC = {pr_auc:.4f}", linewidth=2)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend(loc="lower left")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_training_curves(history_df: pd.DataFrame, output_path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history_df["epoch"], history_df["train_loss"], label="Train Loss")
    axes[0].plot(history_df["epoch"], history_df["val_loss"], label="Val Loss")
    axes[0].set_title("Loss Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(history_df["epoch"], history_df["train_f1_macro"], label="Train F1")
    axes[1].plot(history_df["epoch"], history_df["val_f1_macro"], label="Val F1")
    axes[1].set_title("Macro F1 Curves")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro F1")
    axes[1].legend()

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_metrics_bundle(metrics: dict, output_path: Path) -> None:
    write_json(metrics, output_path)
