import argparse
import os
import platform
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.dataset import MalariaCellDataset
from src.data.prepare_dataset import prepare_dataset_root
from src.data.transforms import get_eval_transforms
from src.evaluation.artifacts import save_prediction_galleries
from src.evaluation.metrics import (
    compute_metrics,
    save_confusion_matrix_figure,
    save_metrics_bundle,
    save_pr_curve,
    save_roc_curve,
)
from src.models.model_factory import create_model
from src.utils.config import TrainConfig, get_config
from src.utils.device import get_device
from src.utils.labels import label_to_class_name


@torch.no_grad()
def predict(model, loader, project_config, device) -> pd.DataFrame:
    model.eval()
    rows = []
    for batch in loader:
        inputs = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        logits = model(inputs)
        probabilities = torch.softmax(logits, dim=1)
        confidences, predictions = torch.max(probabilities, dim=1)

        for index in range(len(predictions)):
            label_value = int(labels[index].cpu().item())
            pred_value = int(predictions[index].cpu().item())
            rows.append(
                {
                    "filepath": batch["filepath"][index],
                    "filename": batch["filename"][index],
                    "slide_id": batch["slide_id"][index],
                    "true_label": label_value,
                    "pred_label": pred_value,
                    "true_class": label_to_class_name(label_value, project_config),
                    "pred_class": label_to_class_name(pred_value, project_config),
                    "prob_uninfected": float(probabilities[index, 0].cpu().item()),
                    "prob_parasitized": float(probabilities[index, 1].cpu().item()),
                    "confidence": float(confidences[index].cpu().item()),
                    "is_correct": label_value == pred_value,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained malaria detection model.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to the model checkpoint.")
    parser.add_argument("--config", type=str, required=True, help="Path to the experiment JSON config.")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--source-dir", type=str, default=None, help="Optional dataset root override.")
    args = parser.parse_args()

    project_config = get_config()
    os.environ.setdefault("TORCH_HOME", str(project_config.project_root / ".torch"))
    prepare_dataset_root(project_config, explicit_path=args.source_dir, copy_into_project=False)
    train_config = TrainConfig.from_json(args.config)
    device = get_device()

    dataset = MalariaCellDataset(
        project_config.processed_data_dir / f"{args.split}.csv",
        transform=get_eval_transforms(train_config.image_size),
    )
    loader = DataLoader(
        dataset,
        batch_size=train_config.batch_size,
        shuffle=False,
        num_workers=0 if platform.system() == "Windows" else train_config.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = create_model(train_config.model_name, num_classes=2, pretrained=False).to(device)
    state = torch.load(Path(args.checkpoint), map_location=device)
    model.load_state_dict(state["model_state_dict"])

    predictions_df = predict(model, loader, project_config, device)
    prediction_dir = project_config.predictions_dir / train_config.experiment_name
    prediction_dir.mkdir(parents=True, exist_ok=True)
    predictions_df.to_csv(prediction_dir / f"{args.split}_predictions_eval.csv", index=False)

    metrics = compute_metrics(
        predictions_df["true_label"].to_numpy(),
        predictions_df["pred_label"].to_numpy(),
        predictions_df["prob_parasitized"].to_numpy(),
        project_config.class_names,
    )
    reports_dir = project_config.reports_dir / train_config.experiment_name
    figures_dir = project_config.figures_dir / train_config.experiment_name
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    save_metrics_bundle(metrics, reports_dir / f"{args.split}_metrics_eval.json")
    save_confusion_matrix_figure(
        torch.tensor(metrics["confusion_matrix"]).numpy(),
        project_config.class_names,
        figures_dir / f"{args.split}_confusion_matrix_eval.png",
    )
    save_roc_curve(
        predictions_df["true_label"].to_numpy(),
        predictions_df["prob_parasitized"].to_numpy(),
        figures_dir / f"{args.split}_roc_curve_eval.png",
    )
    save_pr_curve(
        predictions_df["true_label"].to_numpy(),
        predictions_df["prob_parasitized"].to_numpy(),
        figures_dir / f"{args.split}_pr_curve_eval.png",
    )
    if args.split == "test":
        save_prediction_galleries(predictions_df, figures_dir)

    print("[INFO] Evaluation complete.")
    print(f"[INFO] Split: {args.split}")
    print(f"[INFO] Accuracy: {metrics['accuracy']:.4f}")
    print(f"[INFO] Macro F1: {metrics['f1_macro']:.4f}")


if __name__ == "__main__":
    main()
