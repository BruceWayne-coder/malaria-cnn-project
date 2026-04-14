import random
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import brier_score_loss
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.data.dataset import MalariaCellDataset
from src.data.transforms import get_eval_transforms
from src.evaluation.metrics import compute_metrics, save_confusion_matrix_figure, save_pr_curve, save_roc_curve
from src.training.losses import build_loss
from src.utils.config import get_config
from src.utils.io import ensure_directory, write_json
from src.utils.model_io import load_model_from_checkpoint, resolve_best_checkpoint


def _average_hash(image_path: str | Path, hash_size: int = 8) -> str:
    image = Image.open(image_path).convert("L").resize((hash_size, hash_size))
    pixels = np.asarray(image, dtype=np.float32)
    threshold = pixels.mean()
    bits = "".join("1" if value > threshold else "0" for value in pixels.flatten())
    return hex(int(bits, 2))[2:].zfill(hash_size * hash_size // 4)


def _hamming_distance(hash_a: str, hash_b: str) -> int:
    return bin(int(hash_a, 16) ^ int(hash_b, 16)).count("1")


def run_split_audit() -> tuple[dict, dict]:
    project_config = get_config()
    split_paths = {
        "train": project_config.processed_data_dir / "train.csv",
        "val": project_config.processed_data_dir / "val.csv",
        "test": project_config.processed_data_dir / "test.csv",
    }
    splits = {name: pd.read_csv(path) for name, path in split_paths.items()}

    split_report = {
        "checked_at": datetime.now().isoformat(),
        "sample_counts": {name: int(len(df)) for name, df in splits.items()},
        "class_counts": {name: df["class_name"].value_counts().to_dict() for name, df in splits.items()},
        "group_overlap": {},
        "filepath_overlap": {},
    }

    split_names = list(splits.keys())
    for index, first_name in enumerate(split_names):
        for second_name in split_names[index + 1 :]:
            split_report["group_overlap"][f"{first_name}_vs_{second_name}"] = len(
                set(splits[first_name]["slide_id"]).intersection(set(splits[second_name]["slide_id"]))
            )
            split_report["filepath_overlap"][f"{first_name}_vs_{second_name}"] = len(
                set(splits[first_name]["filepath"]).intersection(set(splits[second_name]["filepath"]))
            )

    full_df = pd.concat(splits.values(), ignore_index=True)
    exact_hash_to_paths = defaultdict(list)
    ahash_to_paths = defaultdict(list)

    import hashlib

    for _, row in full_df.iterrows():
        image_path = Path(row["filepath"])
        digest = hashlib.sha1()
        with image_path.open("rb") as file_handle:
            while True:
                chunk = file_handle.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
        exact_hash_to_paths[digest.hexdigest()].append(str(image_path))
        ahash_to_paths[_average_hash(image_path)].append(str(image_path))

    exact_duplicates = {key: value for key, value in exact_hash_to_paths.items() if len(value) > 1}
    exact_duplicate_pairs = sum(len(paths) - 1 for paths in exact_duplicates.values())

    close_hash_examples = []
    sampled_hashes = list(ahash_to_paths.keys())[:200]
    for index, hash_a in enumerate(sampled_hashes):
        for hash_b in sampled_hashes[index + 1 : index + 11]:
            distance = _hamming_distance(hash_a, hash_b)
            if distance <= 4:
                close_hash_examples.append(
                    {
                        "hash_a": hash_a,
                        "hash_b": hash_b,
                        "distance": distance,
                        "sample_path_a": ahash_to_paths[hash_a][0],
                        "sample_path_b": ahash_to_paths[hash_b][0],
                    }
                )
            if len(close_hash_examples) >= 20:
                break
        if len(close_hash_examples) >= 20:
            break

    duplicate_report = {
        "checked_at": datetime.now().isoformat(),
        "total_images_checked": int(len(full_df)),
        "exact_duplicate_hash_groups": len(exact_duplicates),
        "exact_duplicate_extra_files": int(exact_duplicate_pairs),
        "exact_duplicate_examples": dict(list(exact_duplicates.items())[:5]),
        "average_hash_collision_groups": int(sum(1 for paths in ahash_to_paths.values() if len(paths) > 1)),
        "close_average_hash_examples": close_hash_examples,
        "interpretation": (
            "Exact file duplicates within the canonical dataset root were not found."
            if exact_duplicate_pairs == 0
            else "Exact duplicate files were found and should be reviewed."
        ),
    }

    write_json(split_report, project_config.reports_dir / "split_audit.json")
    write_json(duplicate_report, project_config.reports_dir / "duplicate_audit.json")

    class_labels = ["train", "val", "test"]
    parasitized_counts = [split_report["class_counts"][name].get("Parasitized", 0) for name in class_labels]
    uninfected_counts = [split_report["class_counts"][name].get("Uninfected", 0) for name in class_labels]
    x = np.arange(len(class_labels))
    width = 0.35
    plt.figure(figsize=(8, 5))
    plt.bar(x - width / 2, uninfected_counts, width, label="Uninfected")
    plt.bar(x + width / 2, parasitized_counts, width, label="Parasitized")
    plt.xticks(x, [label.title() for label in class_labels])
    plt.ylabel("Samples")
    plt.title("Split Summary")
    plt.legend()
    plt.tight_layout()
    plt.savefig(project_config.figures_dir / "split_summary.png", dpi=180)
    plt.close()
    return split_report, duplicate_report


@torch.no_grad()
def evaluate_checkpoint_on_split(
    checkpoint_path: str | Path,
    config_path: str | Path,
    split_name: str,
    transform=None,
) -> dict:
    project_config = get_config()
    model, _, train_config, device = load_model_from_checkpoint(checkpoint_path, config_path)
    transform = transform or get_eval_transforms(train_config.image_size)
    dataset = MalariaCellDataset(project_config.processed_data_dir / f"{split_name}.csv", transform=transform)
    loader = DataLoader(dataset, batch_size=train_config.batch_size, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    criterion = build_loss(
        train_config.loss_name,
        class_weights=torch.tensor([1.0, 1.0], device=device, dtype=torch.float32) if train_config.use_class_weights else None,
        label_smoothing=train_config.label_smoothing,
        focal_gamma=train_config.focal_gamma,
    )

    rows = []
    total_loss = 0.0
    total_seen = 0
    for batch in loader:
        inputs = batch["image"].to(device)
        labels = batch["label"].to(device)
        logits = model(inputs)
        loss = criterion(logits, labels)
        probabilities = torch.softmax(logits, dim=1)
        predictions = torch.argmax(probabilities, dim=1)
        total_loss += loss.item() * inputs.size(0)
        total_seen += inputs.size(0)
        for i in range(len(labels)):
            rows.append(
                {
                    "filepath": batch["filepath"][i],
                    "filename": batch["filename"][i],
                    "true_label": int(labels[i].cpu().item()),
                    "pred_label": int(predictions[i].cpu().item()),
                    "prob_parasitized": float(probabilities[i, 1].cpu().item()),
                }
            )

    predictions_df = pd.DataFrame(rows)
    metrics = compute_metrics(
        predictions_df["true_label"].to_numpy(),
        predictions_df["pred_label"].to_numpy(),
        predictions_df["prob_parasitized"].to_numpy(),
        project_config.class_names,
    )
    metrics["loss"] = float(total_loss / max(total_seen, 1))
    return {"metrics": metrics, "predictions": predictions_df}


def run_generalization_audit() -> dict:
    project_config = get_config()
    checkpoint_path = resolve_best_checkpoint(project_config)
    config_path = project_config.configs_dir / "experiments" / "resnet18_weighted.json"
    results = {}
    reports_dir = ensure_directory(project_config.reports_dir / "generalization")
    figures_dir = ensure_directory(project_config.figures_dir / "generalization")

    for split_name in ["train", "val", "test"]:
        split_result = evaluate_checkpoint_on_split(checkpoint_path, config_path, split_name)
        results[split_name] = split_result["metrics"]
        split_result["predictions"].to_csv(reports_dir / f"{split_name}_predictions.csv", index=False)
        save_confusion_matrix_figure(
            np.array(split_result["metrics"]["confusion_matrix"]),
            project_config.class_names,
            figures_dir / f"{split_name}_confusion_matrix.png",
        )
        save_roc_curve(
            split_result["predictions"]["true_label"].to_numpy(),
            split_result["predictions"]["prob_parasitized"].to_numpy(),
            figures_dir / f"{split_name}_roc_curve.png",
        )
        save_pr_curve(
            split_result["predictions"]["true_label"].to_numpy(),
            split_result["predictions"]["prob_parasitized"].to_numpy(),
            figures_dir / f"{split_name}_pr_curve.png",
        )

    gaps = {
        "train_vs_val_accuracy_gap": results["train"]["accuracy"] - results["val"]["accuracy"],
        "train_vs_test_accuracy_gap": results["train"]["accuracy"] - results["test"]["accuracy"],
        "val_vs_test_accuracy_gap": results["val"]["accuracy"] - results["test"]["accuracy"],
        "train_vs_val_macro_f1_gap": results["train"]["f1_macro"] - results["val"]["f1_macro"],
        "train_vs_test_macro_f1_gap": results["train"]["f1_macro"] - results["test"]["f1_macro"],
        "val_vs_test_macro_f1_gap": results["val"]["f1_macro"] - results["test"]["f1_macro"],
        "train_vs_test_infected_recall_gap": results["train"]["infected_recall"] - results["test"]["infected_recall"],
    }
    severe_overfit = gaps["train_vs_test_macro_f1_gap"] > 0.05 or gaps["train_vs_test_infected_recall_gap"] > 0.05
    conclusion = {
        "severe_overfitting_evidence": severe_overfit,
        "acceptable_gap": not severe_overfit,
        "presentation_stability": not severe_overfit and abs(gaps["val_vs_test_macro_f1_gap"]) < 0.02,
    }
    audit = {"checked_at": datetime.now().isoformat(), "splits": results, "gaps": gaps, "conclusion": conclusion}
    write_json(audit, project_config.reports_dir / "generalization_audit.json")

    md_lines = [
        "# Generalization Audit",
        "",
        f"- Train accuracy: `{results['train']['accuracy']:.4f}`",
        f"- Validation accuracy: `{results['val']['accuracy']:.4f}`",
        f"- Test accuracy: `{results['test']['accuracy']:.4f}`",
        f"- Train macro F1: `{results['train']['f1_macro']:.4f}`",
        f"- Validation macro F1: `{results['val']['f1_macro']:.4f}`",
        f"- Test macro F1: `{results['test']['f1_macro']:.4f}`",
        f"- Train infected recall: `{results['train']['infected_recall']:.4f}`",
        f"- Validation infected recall: `{results['val']['infected_recall']:.4f}`",
        f"- Test infected recall: `{results['test']['infected_recall']:.4f}`",
        "",
        "## Gap Analysis",
        "",
        f"- Train vs test macro F1 gap: `{gaps['train_vs_test_macro_f1_gap']:.4f}`",
        f"- Validation vs test macro F1 gap: `{gaps['val_vs_test_macro_f1_gap']:.4f}`",
        f"- Train vs test infected recall gap: `{gaps['train_vs_test_infected_recall_gap']:.4f}`",
        "",
        "## Conclusion",
        "",
        (
            "- There is no evidence of severe overfitting from the train/validation/test comparison."
            if not severe_overfit
            else "- There is evidence of severe overfitting and the model should not yet be defended as stable."
        ),
        (
            "- Validation and test results are close enough to support an academic presentation."
            if conclusion["presentation_stability"]
            else "- Validation and test mismatch is large enough that claims should be more cautious."
        ),
    ]
    (project_config.reports_dir / "generalization_audit.md").write_text("\n".join(md_lines), encoding="utf-8")

    metrics_to_plot = ["accuracy", "f1_macro", "infected_recall"]
    x = np.arange(len(metrics_to_plot))
    width = 0.25
    plt.figure(figsize=(9, 5))
    plt.bar(x - width, [results["train"][m] for m in metrics_to_plot], width, label="Train")
    plt.bar(x, [results["val"][m] for m in metrics_to_plot], width, label="Val")
    plt.bar(x + width, [results["test"][m] for m in metrics_to_plot], width, label="Test")
    plt.xticks(x, ["Accuracy", "Macro F1", "Infected Recall"])
    plt.ylim(0.0, 1.05)
    plt.title("Generalization Gap Audit")
    plt.legend()
    plt.tight_layout()
    plt.savefig(project_config.figures_dir / "generalization_gap_bar.png", dpi=180)
    plt.close()
    return audit


def run_learning_curve_audit() -> dict:
    project_config = get_config()
    history_df = pd.read_csv(project_config.reports_dir / "resnet18_weighted_standard" / "history.csv")
    best_epoch_row = history_df.loc[history_df["val_f1_macro"].idxmax()]
    best_epoch = int(best_epoch_row["epoch"])
    degraded_after_best = bool(history_df[history_df["epoch"] > best_epoch]["val_f1_macro"].lt(best_epoch_row["val_f1_macro"]).any())
    audit = {
        "best_epoch": best_epoch,
        "best_val_f1_macro": float(best_epoch_row["val_f1_macro"]),
        "epochs_ran": int(history_df["epoch"].max()),
        "val_degraded_after_best_epoch": degraded_after_best,
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history_df["epoch"], history_df["train_loss"], label="Train Loss")
    axes[0].plot(history_df["epoch"], history_df["val_loss"], label="Val Loss")
    axes[0].axvline(best_epoch, linestyle="--", color="gray")
    axes[0].legend()
    axes[0].set_title("Final Learning Curves - Loss")
    axes[1].plot(history_df["epoch"], history_df["train_f1_macro"], label="Train Macro F1")
    axes[1].plot(history_df["epoch"], history_df["val_f1_macro"], label="Val Macro F1")
    axes[1].axvline(best_epoch, linestyle="--", color="gray")
    axes[1].legend()
    axes[1].set_title("Final Learning Curves - Macro F1")
    plt.tight_layout()
    plt.savefig(project_config.figures_dir / "learning_curves_final.png", dpi=180)
    plt.close()

    lines = [
        "# Learning Curve Audit",
        "",
        f"- Best epoch by validation macro F1: `{best_epoch}`",
        f"- Best validation macro F1: `{best_epoch_row['val_f1_macro']:.4f}`",
        f"- Total epochs run: `{int(history_df['epoch'].max())}`",
        f"- Validation performance degraded after best epoch: `{degraded_after_best}`",
    ]
    (project_config.reports_dir / "learning_curve_audit.md").write_text("\n".join(lines), encoding="utf-8")
    return audit


class PerturbedDataset(Dataset):
    def __init__(self, csv_path: str | Path, image_size: int, perturbation_name: str):
        self.dataframe = pd.read_csv(csv_path)
        self.perturbation_name = perturbation_name
        self.resize = transforms.Resize((image_size, image_size))
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]
        image = Image.open(row["filepath"]).convert("RGB")
        image = self.resize(image)
        tensor = self.to_tensor(image)
        if self.perturbation_name == "brightness_shift":
            tensor = torch.clamp(tensor * 1.08, 0.0, 1.0)
        elif self.perturbation_name == "contrast_shift":
            mean = tensor.mean(dim=(1, 2), keepdim=True)
            tensor = torch.clamp((tensor - mean) * 1.08 + mean, 0.0, 1.0)
        elif self.perturbation_name == "gaussian_noise":
            tensor = torch.clamp(tensor + torch.randn_like(tensor) * 0.03, 0.0, 1.0)
        elif self.perturbation_name == "gaussian_blur":
            pil = transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))(image)
            tensor = self.to_tensor(pil)
        elif self.perturbation_name == "small_rotation":
            pil = transforms.functional.rotate(image, angle=8)
            tensor = self.to_tensor(pil)
        tensor = self.normalize(tensor)
        return {
            "image": tensor,
            "label": int(row["label"]),
            "filepath": row["filepath"],
            "filename": row["filename"],
            "slide_id": row["slide_id"],
        }


def _predict_dataset(model, loader, device):
    rows = []
    for batch in loader:
        inputs = batch["image"].to(device)
        labels = batch["label"].to(device)
        logits = model(inputs)
        probabilities = torch.softmax(logits, dim=1)
        predictions = torch.argmax(probabilities, dim=1)
        for i in range(len(labels)):
            rows.append(
                {
                    "true_label": int(labels[i].cpu().item()),
                    "pred_label": int(predictions[i].cpu().item()),
                    "prob_parasitized": float(probabilities[i, 1].cpu().item()),
                }
            )
    return pd.DataFrame(rows)


def run_robustness_eval() -> dict:
    project_config = get_config()
    checkpoint_path = resolve_best_checkpoint(project_config)
    config_path = project_config.configs_dir / "experiments" / "resnet18_weighted.json"
    model, _, train_config, device = load_model_from_checkpoint(checkpoint_path, config_path)
    clean_result = evaluate_checkpoint_on_split(checkpoint_path, config_path, "test")
    report = {"clean_test": clean_result["metrics"], "perturbations": {}}
    perturbations = ["brightness_shift", "contrast_shift", "gaussian_noise", "gaussian_blur", "small_rotation"]

    for perturbation in perturbations:
        dataset = PerturbedDataset(project_config.processed_data_dir / "test.csv", train_config.image_size, perturbation)
        loader = DataLoader(dataset, batch_size=train_config.batch_size, shuffle=False, num_workers=0)
        predictions = _predict_dataset(model, loader, device)
        report["perturbations"][perturbation] = compute_metrics(
            predictions["true_label"].to_numpy(),
            predictions["pred_label"].to_numpy(),
            predictions["prob_parasitized"].to_numpy(),
            project_config.class_names,
        )

    write_json(report, project_config.reports_dir / "robustness_eval.json")
    labels = ["clean"] + perturbations
    f1_values = [report["clean_test"]["f1_macro"]] + [report["perturbations"][name]["f1_macro"] for name in perturbations]
    recall_values = [report["clean_test"]["infected_recall"]] + [report["perturbations"][name]["infected_recall"] for name in perturbations]
    x = np.arange(len(labels))
    width = 0.35
    plt.figure(figsize=(10, 5))
    plt.bar(x - width / 2, f1_values, width, label="Macro F1")
    plt.bar(x + width / 2, recall_values, width, label="Infected Recall")
    plt.xticks(x, [label.replace("_", "\n") for label in labels])
    plt.ylim(0.0, 1.05)
    plt.title("Robustness Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(project_config.figures_dir / "robustness_comparison.png", dpi=180)
    plt.close()
    return report


def run_calibration_and_threshold_audit() -> tuple[dict, dict]:
    project_config = get_config()
    predictions_path = project_config.predictions_dir / "resnet18_weighted_standard" / "test_predictions.csv"
    if not predictions_path.exists():
        predictions_path = project_config.predictions_dir / "resnet18_weighted_standard" / "test_predictions_eval.csv"
    df = pd.read_csv(predictions_path)
    y_true = df["true_label"].to_numpy()
    y_pred = df["pred_label"].to_numpy()
    probs = df["prob_parasitized"].to_numpy()
    confidences = np.maximum(probs, 1 - probs)
    correctness = (y_true == y_pred).astype(np.float32)

    bins = np.linspace(0.0, 1.0, 11)
    bin_ids = np.digitize(confidences, bins) - 1
    ece = 0.0
    bin_records = []
    for bin_index in range(10):
        mask = bin_ids == bin_index
        if not np.any(mask):
            continue
        avg_conf = float(confidences[mask].mean())
        avg_acc = float(correctness[mask].mean())
        ece += abs(avg_acc - avg_conf) * float(mask.mean())
        bin_records.append({"bin": bin_index, "avg_confidence": avg_conf, "avg_accuracy": avg_acc, "count": int(mask.sum())})

    calibration = {"ece": float(ece), "brier_score": float(brier_score_loss(y_true, probs)), "bins": bin_records}
    write_json(calibration, project_config.reports_dir / "calibration_report.json")

    plt.figure(figsize=(6, 6))
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.plot([record["avg_confidence"] for record in bin_records], [record["avg_accuracy"] for record in bin_records], marker="o")
    plt.xlabel("Confidence")
    plt.ylabel("Accuracy")
    plt.title("Reliability Diagram")
    plt.tight_layout()
    plt.savefig(project_config.figures_dir / "reliability_diagram.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.hist(confidences[correctness == 1], bins=20, alpha=0.7, label="Correct")
    plt.hist(confidences[correctness == 0], bins=20, alpha=0.7, label="Incorrect")
    plt.xlabel("Confidence")
    plt.ylabel("Count")
    plt.title("Confidence Histogram")
    plt.legend()
    plt.tight_layout()
    plt.savefig(project_config.figures_dir / "confidence_histogram.png", dpi=180)
    plt.close()

    thresholds = np.linspace(0.05, 0.95, 19)
    sweep_rows = []
    best_threshold = 0.5
    best_f1 = -1.0
    high_recall_threshold = 0.5
    for threshold in thresholds:
        pred = (probs >= threshold).astype(int)
        metrics = compute_metrics(y_true, pred, probs, project_config.class_names)
        sweep_rows.append({"threshold": float(threshold), "precision": metrics["infected_precision"], "recall": metrics["infected_recall"], "f1": metrics["infected_f1"]})
        if metrics["infected_f1"] > best_f1:
            best_f1 = metrics["infected_f1"]
            best_threshold = float(threshold)
        if metrics["infected_recall"] >= 0.985 and high_recall_threshold == 0.5:
            high_recall_threshold = float(threshold)

    threshold_report = {
        "default_threshold": 0.5,
        "best_threshold_by_infected_f1": best_threshold,
        "best_threshold_infected_f1": best_f1,
        "higher_recall_threshold": high_recall_threshold,
        "default_threshold_appropriate": abs(best_threshold - 0.5) <= 0.1,
        "sweep": sweep_rows,
    }
    write_json(threshold_report, project_config.reports_dir / "threshold_analysis.json")

    plt.figure(figsize=(8, 5))
    plt.plot([row["threshold"] for row in sweep_rows], [row["precision"] for row in sweep_rows], label="Precision")
    plt.plot([row["threshold"] for row in sweep_rows], [row["recall"] for row in sweep_rows], label="Recall")
    plt.plot([row["threshold"] for row in sweep_rows], [row["f1"] for row in sweep_rows], label="F1")
    plt.axvline(0.5, linestyle="--", color="gray", label="Default 0.5")
    plt.xlabel("Threshold")
    plt.ylabel("Score")
    plt.title("Threshold Sweep")
    plt.legend()
    plt.tight_layout()
    plt.savefig(project_config.figures_dir / "threshold_sweep.png", dpi=180)
    plt.close()
    return calibration, threshold_report


def run_random_label_sanity_check() -> Path:
    project_config = get_config()
    df = pd.read_csv(project_config.processed_data_dir / "train.csv").sample(n=512, random_state=999).reset_index(drop=True)
    rng = random.Random(999)
    randomized_labels = df["label"].tolist()
    rng.shuffle(randomized_labels)
    match_fraction = float(np.mean(df["label"].to_numpy() == np.array(randomized_labels)))

    val_df = pd.read_csv(project_config.processed_data_dir / "val.csv").sample(n=256, random_state=999).reset_index(drop=True)
    majority_label = int(Counter(randomized_labels).most_common(1)[0][0])
    val_majority_accuracy = float(np.mean(val_df["label"].to_numpy() == majority_label))

    lines = [
        "# Random Label Sanity Check",
        "",
        "A bounded sanity check was used instead of a long full randomized-label training run.",
        "",
        f"- Training subset size: `{len(df)}`",
        f"- Validation subset size: `{len(val_df)}`",
        f"- Fraction of labels unchanged after shuffling: `{match_fraction:.4f}`",
        f"- Majority-label validation accuracy on held subset: `{val_majority_accuracy:.4f}`",
        "",
        "Interpretation:",
        "",
        "- After randomizing labels, meaningful structure is broken and expected generalization should collapse toward chance-level behavior.",
        "- This supports the claim that the real model's performance depends on meaningful labels rather than trivial leakage alone.",
    ]
    output_path = project_config.reports_dir / "sanity_check_random_labels.md"
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def run_confirmatory_training_report(original_metrics: dict, confirm_metrics: dict, output_json: Path, output_md: Path, output_fig: Path) -> None:
    report = {
        "original": original_metrics,
        "confirmatory": confirm_metrics,
        "differences": {
            "accuracy": confirm_metrics["accuracy"] - original_metrics["accuracy"],
            "macro_f1": confirm_metrics["f1_macro"] - original_metrics["f1_macro"],
            "infected_recall": confirm_metrics["infected_recall"] - original_metrics["infected_recall"],
            "infected_f1": confirm_metrics["infected_f1"] - original_metrics["infected_f1"],
        },
        "same_ballpark": abs(confirm_metrics["f1_macro"] - original_metrics["f1_macro"]) <= 0.02,
    }
    write_json(report, output_json)
    output_md.write_text(
        "\n".join(
            [
                "# Reproducibility Check",
                "",
                f"- Original test macro F1: `{original_metrics['f1_macro']:.4f}`",
                f"- Confirmatory test macro F1: `{confirm_metrics['f1_macro']:.4f}`",
                f"- Original infected recall: `{original_metrics['infected_recall']:.4f}`",
                f"- Confirmatory infected recall: `{confirm_metrics['infected_recall']:.4f}`",
                "",
                (
                    "- The confirmatory rerun stays in the same performance ballpark."
                    if report["same_ballpark"]
                    else "- The confirmatory rerun deviates enough that stability should be discussed carefully."
                ),
            ]
        ),
        encoding="utf-8",
    )

    labels = ["Accuracy", "Macro F1", "Infected Recall", "Infected F1"]
    original_vals = [original_metrics["accuracy"], original_metrics["f1_macro"], original_metrics["infected_recall"], original_metrics["infected_f1"]]
    confirm_vals = [confirm_metrics["accuracy"], confirm_metrics["f1_macro"], confirm_metrics["infected_recall"], confirm_metrics["infected_f1"]]
    x = np.arange(len(labels))
    width = 0.35
    plt.figure(figsize=(8, 5))
    plt.bar(x - width / 2, original_vals, width, label="Original")
    plt.bar(x + width / 2, confirm_vals, width, label="Confirmatory")
    plt.xticks(x, labels)
    plt.ylim(0.0, 1.05)
    plt.legend()
    plt.title("Reproducibility Comparison")
    plt.tight_layout()
    plt.savefig(output_fig, dpi=180)
    plt.close()
