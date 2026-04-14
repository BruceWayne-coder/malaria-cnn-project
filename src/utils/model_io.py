import json
import os
from datetime import datetime
from pathlib import Path

import torch

from src.models.model_factory import create_model
from src.utils.config import ProjectConfig, TrainConfig, get_config
from src.utils.device import get_device
from src.utils.io import write_json
from src.utils.labels import get_label_to_class


def validate_checkpoint_path(checkpoint_path: str | Path) -> Path:
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    return checkpoint_path


def resolve_best_checkpoint(project_config: ProjectConfig | None = None) -> Path:
    project_config = project_config or get_config()
    candidate = project_config.models_dir / "resnet18_weighted_standard" / "best_model.pt"
    return validate_checkpoint_path(candidate)


def load_train_config(config_path: str | Path) -> TrainConfig:
    return TrainConfig.from_json(config_path)


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    config_path: str | Path,
    device: torch.device | None = None,
):
    project_config = get_config()
    os.environ.setdefault("TORCH_HOME", str(project_config.project_root / ".torch"))
    checkpoint_path = validate_checkpoint_path(checkpoint_path)
    train_config = load_train_config(config_path)
    device = device or get_device()

    model = create_model(train_config.model_name, num_classes=2, pretrained=False).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    for parameter in model.parameters():
        parameter.requires_grad = True
    model.eval()
    return model, checkpoint, train_config, device


def save_model_metadata(
    checkpoint_path: str | Path,
    config_path: str | Path,
    metrics: dict,
    output_path: str | Path,
) -> None:
    project_config = get_config()
    train_config = load_train_config(config_path)
    metadata = {
        "created_at": datetime.now().isoformat(),
        "checkpoint_path": str(Path(checkpoint_path).resolve()),
        "config_path": str(Path(config_path).resolve()),
        "model_name": train_config.model_name,
        "experiment_name": train_config.experiment_name,
        "class_mapping": get_label_to_class(project_config),
        "metrics": metrics,
        "seed": project_config.random_seed,
    }
    write_json(metadata, output_path)


def save_best_model_card(output_path: str | Path) -> None:
    project_config = get_config()
    metrics_path = project_config.reports_dir / "resnet18_weighted_standard" / "test_metrics.json"
    if not metrics_path.exists():
        metrics_path = project_config.reports_dir / "resnet18_weighted_standard" / "test_metrics_eval.json"

    with metrics_path.open("r", encoding="utf-8") as file_handle:
        metrics = json.load(file_handle)

    card_lines = [
        "# Best Model Card",
        "",
        "## Model",
        "",
        "- Experiment: `resnet18_weighted_standard`",
        "- Backbone: `ResNet18`",
        "- Loss: weighted cross-entropy",
        "- Split strategy: grouped slide-aware split",
        "- Primary dataset: NIH/NLM `cell_images`",
        "",
        "## Metrics",
        "",
        f"- Test accuracy: `{metrics['accuracy']:.4f}`",
        f"- Test macro F1: `{metrics['f1_macro']:.4f}`",
        f"- Infected recall: `{metrics['infected_recall']:.4f}`",
        f"- Infected F1: `{metrics['infected_f1']:.4f}`",
        f"- ROC-AUC: `{metrics['roc_auc']:.4f}`",
        f"- PR-AUC: `{metrics['pr_auc']:.4f}`",
        "",
        "## Notes",
        "",
        "- This is the current champion model and should remain the final model unless a future bounded experiment beats it fairly on the same grouped split.",
        "- The model is intended for academic demonstration only.",
    ]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(card_lines), encoding="utf-8")
