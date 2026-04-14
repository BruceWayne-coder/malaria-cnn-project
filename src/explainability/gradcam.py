import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

from src.inference.predictor import predict_one_image
from src.utils.config import get_config
from src.utils.io import ensure_directory
from src.utils.labels import label_to_class_name
from src.utils.model_io import resolve_best_checkpoint


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class GradCAMResult:
    image_path: str
    predicted_label: int
    predicted_class: str
    confidence: float
    target_label: int
    true_label: int | None
    true_class: str | None
    heatmap: np.ndarray
    overlay: np.ndarray
    original_rgb: np.ndarray
    note: str


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self.forward_handle = self.target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inputs, output):
        self.activations = output.detach()
        if output.requires_grad:
            output.register_hook(self._activation_gradient_hook)

    def _activation_gradient_hook(self, gradient):
        self.gradients = gradient.detach()

    def __call__(self, input_tensor: torch.Tensor, target_index: int) -> np.ndarray:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(input_tensor)
        score = logits[:, target_index]
        score.backward(retain_graph=True)

        pooled_gradients = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        weighted_activations = pooled_gradients * self.activations
        heatmap = weighted_activations.sum(dim=1).squeeze()
        heatmap = torch.relu(heatmap)
        heatmap = heatmap / (heatmap.max() + 1e-8)
        return heatmap.detach().cpu().numpy()

    def close(self):
        self.forward_handle.remove()


def find_last_conv_layer(model: nn.Module) -> nn.Module:
    last_conv = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    if last_conv is None:
        raise ValueError("No convolutional layer found for Grad-CAM.")
    return last_conv


def tensor_to_rgb(input_tensor: torch.Tensor) -> np.ndarray:
    image = input_tensor.detach().cpu().squeeze(0).permute(1, 2, 0).numpy()
    image = (image * IMAGENET_STD) + IMAGENET_MEAN
    image = np.clip(image, 0.0, 1.0)
    return (image * 255).astype(np.uint8)


def overlay_heatmap(original_rgb: np.ndarray, heatmap: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_resized = cv2.resize(heatmap_uint8, (original_rgb.shape[1], original_rgb.shape[0]))
    colored = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    overlay = np.clip((0.55 * original_rgb + 0.45 * colored), 0, 255).astype(np.uint8)
    return heatmap_resized, overlay


def estimate_interpretation_note(heatmap: np.ndarray, original_rgb: np.ndarray, outcome_group: str) -> str:
    normalized = heatmap.astype(np.float32) / 255.0
    binary_mask = normalized > max(0.45, float(normalized.mean()))
    if not np.any(binary_mask):
        return "Model attention is diffuse, suggesting low-confidence or weak localization."

    height, width = binary_mask.shape
    yy, xx = np.indices(binary_mask.shape)
    center_region = (
        (xx > width * 0.25)
        & (xx < width * 0.75)
        & (yy > height * 0.25)
        & (yy < height * 0.75)
    )
    edge_region = ~center_region
    center_focus_ratio = float(binary_mask[center_region].mean()) if np.any(center_region) else 0.0
    edge_focus_ratio = float(binary_mask[edge_region].mean()) if np.any(edge_region) else 0.0

    gray = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    focus_phrase = (
        "Model focuses mainly on the central cell body."
        if center_focus_ratio >= edge_focus_ratio
        else "Model attention extends noticeably toward image edges or background."
    )
    blur_phrase = (
        "The image appears somewhat blurred/noisy, which may affect the decision."
        if blur_score < 150.0
        else "The cell texture appears reasonably sharp."
    )

    if outcome_group in {"false_positive", "false_negative"}:
        error_phrase = (
            "This failure may be influenced by stain variation, distracting background, or ambiguous intracellular texture."
        )
    else:
        error_phrase = "Attention pattern looks reasonably aligned with medically relevant cell regions for a decision-support demo."

    return f"{focus_phrase} {blur_phrase} {error_phrase}"


def save_gradcam_panels(result: GradCAMResult, output_dir: Path) -> dict[str, str]:
    ensure_directory(output_dir)
    original_path = output_dir / "original.png"
    heatmap_path = output_dir / "heatmap.png"
    overlay_path = output_dir / "overlay.png"
    metadata_path = output_dir / "metadata.txt"

    Image.fromarray(result.original_rgb).save(original_path)
    Image.fromarray(cv2.applyColorMap(result.heatmap, cv2.COLORMAP_JET)[:, :, ::-1]).save(heatmap_path)
    Image.fromarray(result.overlay).save(overlay_path)

    metadata_lines = [
        f"image_path: {result.image_path}",
        f"predicted_label: {result.predicted_label}",
        f"predicted_class: {result.predicted_class}",
        f"confidence: {result.confidence:.4f}",
        f"target_label: {result.target_label}",
        f"true_label: {result.true_label}",
        f"true_class: {result.true_class}",
        f"note: {result.note}",
    ]
    metadata_path.write_text("\n".join(metadata_lines), encoding="utf-8")
    return {
        "original": str(original_path),
        "heatmap": str(heatmap_path),
        "overlay": str(overlay_path),
        "metadata": str(metadata_path),
    }


def create_gradcam_for_image(
    image_path: str | Path,
    checkpoint_path: str | Path,
    config_path: str | Path,
    target_label: int | None = None,
    true_label: int | None = None,
    output_dir: str | Path | None = None,
    outcome_group: str = "single_image",
) -> GradCAMResult:
    prediction = predict_one_image(image_path, checkpoint_path, config_path, return_tensor=True)
    model = prediction["model"]
    input_tensor = prediction["input_tensor"]
    target_layer = find_last_conv_layer(model)
    gradcam = GradCAM(model, target_layer)

    try:
        target_index = prediction["predicted_label"] if target_label is None else int(target_label)
        raw_heatmap = gradcam(input_tensor, target_index)
        original_rgb = np.array(prediction["image"].convert("RGB"))
        heatmap_uint8, overlay = overlay_heatmap(original_rgb, raw_heatmap)
        project_config = get_config()
        note = estimate_interpretation_note(heatmap_uint8, original_rgb, outcome_group)
        result = GradCAMResult(
            image_path=str(image_path),
            predicted_label=prediction["predicted_label"],
            predicted_class=prediction["predicted_class"],
            confidence=prediction["confidence"],
            target_label=target_index,
            true_label=true_label,
            true_class=label_to_class_name(true_label, project_config) if true_label is not None else None,
            heatmap=heatmap_uint8,
            overlay=overlay,
            original_rgb=original_rgb,
            note=note,
        )
    finally:
        gradcam.close()

    if output_dir is not None:
        save_gradcam_panels(result, Path(output_dir))
    return result


def outcome_bucket(true_label: int, pred_label: int) -> str:
    if true_label == 1 and pred_label == 1:
        return "true_positive"
    if true_label == 0 and pred_label == 0:
        return "true_negative"
    if true_label == 0 and pred_label == 1:
        return "false_positive"
    return "false_negative"


def render_gallery(case_rows: list[dict], title: str, output_path: Path) -> None:
    if not case_rows:
        return
    columns = min(2, len(case_rows))
    rows = int(np.ceil(len(case_rows) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(7 * columns, 5 * rows))
    axes = np.atleast_1d(axes).flatten()
    for axis in axes:
        axis.axis("off")

    for index, row in enumerate(case_rows):
        overlay = np.array(Image.open(row["overlay_path"]).convert("RGB"))
        axes[index].imshow(overlay)
        axes[index].set_title(
            f"{row['bucket']} | Pred: {row['predicted_class']} | True: {row['true_class']}\nConf: {row['confidence']:.3f}",
            fontsize=9,
        )
    figure.suptitle(title, fontsize=14)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close()


def generate_testset_galleries(
    checkpoint_path: str | Path,
    config_path: str | Path,
    predictions_csv: str | Path,
    limit_per_bucket: int = 2,
) -> Path:
    project_config = get_config()
    predictions_df = pd.read_csv(predictions_csv)
    predictions_df["bucket"] = predictions_df.apply(
        lambda row: outcome_bucket(int(row["true_label"]), int(row["pred_label"])),
        axis=1,
    )
    base_output_dir = ensure_directory(project_config.gradcam_dir / "resnet18_weighted_standard")
    summary_lines = [
        "# Grad-CAM Summary",
        "",
        "Using the current champion model: `resnet18_weighted_standard`.",
        "",
    ]

    for bucket in ["true_positive", "true_negative", "false_positive", "false_negative"]:
        bucket_df = predictions_df[predictions_df["bucket"] == bucket].sort_values("confidence", ascending=False).head(limit_per_bucket)
        case_rows = []
        summary_lines.append(f"## {bucket.replace('_', ' ').title()}")
        summary_lines.append("")
        if bucket_df.empty:
            summary_lines.append("No examples were available in this bucket.")
            summary_lines.append("")
            continue

        for local_index, (_, row) in enumerate(bucket_df.iterrows(), start=1):
            output_dir = base_output_dir / bucket / f"sample_{local_index:02d}"
            result = create_gradcam_for_image(
                row["filepath"],
                checkpoint_path,
                config_path,
                target_label=int(row["pred_label"]),
                true_label=int(row["true_label"]),
                output_dir=output_dir,
                outcome_group=bucket,
            )
            case_rows.append(
                {
                    "overlay_path": str(output_dir / "overlay.png"),
                    "bucket": bucket.replace("_", " ").title(),
                    "predicted_class": result.predicted_class,
                    "true_class": result.true_class,
                    "confidence": result.confidence,
                }
            )
            summary_lines.extend(
                [
                    f"### Sample {local_index}",
                    "",
                    f"- File: `{row['filename']}`",
                    f"- Predicted class: `{result.predicted_class}`",
                    f"- True class: `{result.true_class}`",
                    f"- Confidence: `{result.confidence:.4f}`",
                    f"- Interpretation: {result.note}",
                    "",
                ]
            )

        render_gallery(case_rows, bucket.replace("_", " ").title(), base_output_dir / f"{bucket}_gallery.png")

    summary_path = project_config.reports_dir / "gradcam_summary.md"
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")
    return summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Grad-CAM outputs for the malaria classifier.")
    parser.add_argument("--image", type=str, default=None, help="Path to a single image.")
    parser.add_argument(
        "--config",
        type=str,
        default="e:\\ai\\malaria-cnn-project\\configs\\experiments\\resnet18_weighted.json",
        help="Path to the experiment config.",
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional checkpoint path.")
    parser.add_argument("--true-label", type=int, default=None, help="Optional true label for a single image.")
    parser.add_argument("--target-label", type=int, default=None, help="Optional Grad-CAM target class.")
    parser.add_argument("--generate-gallery", action="store_true", help="Generate TP/TN/FP/FN galleries from the saved test predictions.")
    parser.add_argument("--predictions-csv", type=str, default=None, help="Optional predictions CSV path.")
    args = parser.parse_args()

    project_config = get_config()
    checkpoint_path = args.checkpoint or str(resolve_best_checkpoint(project_config))

    if args.image:
        output_dir = project_config.gradcam_dir / "single_image"
        result = create_gradcam_for_image(
            args.image,
            checkpoint_path,
            args.config,
            target_label=args.target_label,
            true_label=args.true_label,
            output_dir=output_dir,
        )
        print("[INFO] Grad-CAM complete.")
        print(f"[INFO] Predicted class: {result.predicted_class}")
        print(f"[INFO] Confidence: {result.confidence:.4f}")
        print(f"[INFO] Saved to: {output_dir}")

    if args.generate_gallery:
        predictions_csv = args.predictions_csv or str(
            project_config.predictions_dir / "resnet18_weighted_standard" / "test_predictions.csv"
        )
        summary_path = generate_testset_galleries(checkpoint_path, args.config, predictions_csv)
        print("[INFO] Grad-CAM galleries generated.")
        print(f"[INFO] Summary: {summary_path}")


if __name__ == "__main__":
    main()
