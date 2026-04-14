from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from src.explainability.gradcam import create_gradcam_for_image
from src.inference.predictor import predict_one_image
from src.utils.config import get_config
from src.utils.model_io import resolve_best_checkpoint


def _render_slide(title: str, image, lines: list[str], output_path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(image)
    axes[0].axis("off")
    axes[0].set_title(title)
    axes[1].axis("off")
    axes[1].text(
        0.0,
        1.0,
        "\n".join(lines),
        va="top",
        ha="left",
        fontsize=11,
        family="monospace",
    )
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close()


def generate_app_demo_assets() -> Path:
    project_config = get_config()
    checkpoint_path = str(resolve_best_checkpoint(project_config))
    config_path = str(project_config.configs_dir / "experiments" / "resnet18_weighted.json")
    metrics = pd.read_json(project_config.reports_dir / "resnet18_weighted_standard" / "test_metrics.json", typ="series").to_dict()
    sample_df = pd.read_csv(project_config.predictions_dir / "resnet18_weighted_standard" / "test_predictions_eval.csv")
    sample_path = sample_df.iloc[0]["filepath"]

    prediction = predict_one_image(sample_path, checkpoint_path, config_path)
    gradcam = create_gradcam_for_image(sample_path, checkpoint_path, config_path)
    output_dir = project_config.figures_dir / "app_demo"

    _render_slide(
        "Demo Screen 1: Upload + Overview",
        Image.open(sample_path).convert("RGB"),
        [
            "Dataset: NIH/NLM cell_images",
            "Model: ResNet18 (weighted CE)",
            f"Test Accuracy: {metrics['accuracy']:.4f}",
            f"Test Macro F1: {metrics['f1_macro']:.4f}",
            f"Infected Recall: {metrics['infected_recall']:.4f}",
            "",
            "For academic demonstration only.",
        ],
        output_dir / "app_demo_overview.png",
    )

    _render_slide(
        "Demo Screen 2: Prediction Result",
        Image.open(sample_path).convert("RGB"),
        [
            f"Predicted Class: {prediction['predicted_class']}",
            f"Confidence: {prediction['confidence']:.4f}",
            f"Uninfected Prob: {prediction['probabilities']['Uninfected']:.4f}",
            f"Parasitized Prob: {prediction['probabilities']['Parasitized']:.4f}",
            "",
            "Inference uses the same deterministic",
            "validation-time preprocessing as evaluation.",
        ],
        output_dir / "app_demo_prediction.png",
    )

    _render_slide(
        "Demo Screen 3: Grad-CAM Explanation",
        gradcam.overlay,
        [
            "Grad-CAM overlay generated from the",
            "last convolutional layer of ResNet18.",
            "",
            f"Predicted Class: {gradcam.predicted_class}",
            f"Confidence: {gradcam.confidence:.4f}",
            "",
            gradcam.note,
        ],
        output_dir / "app_demo_gradcam.png",
    )

    return output_dir
