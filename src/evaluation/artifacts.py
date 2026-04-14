from math import ceil
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image


def _plot_image_grid(dataframe: pd.DataFrame, output_path: Path, title: str, max_images: int = 12) -> None:
    subset = dataframe.head(max_images).copy()
    if subset.empty:
        return

    columns = 4
    rows = ceil(len(subset) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(4 * columns, 4 * rows))
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for axis in axes:
        axis.axis("off")

    for index, (_, row) in enumerate(subset.iterrows()):
        image = Image.open(row["filepath"]).convert("RGB")
        axes[index].imshow(image)
        axes[index].set_title(
            f"T:{row['true_class']} | P:{row['pred_class']}\nConf:{row['confidence']:.3f}",
            fontsize=9,
        )

    figure.suptitle(title, fontsize=14)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_prediction_galleries(predictions_df: pd.DataFrame, figures_dir: Path) -> None:
    correct_df = predictions_df[predictions_df["is_correct"]].sort_values("confidence", ascending=False)
    incorrect_df = predictions_df[~predictions_df["is_correct"]].sort_values("confidence", ascending=False)
    _plot_image_grid(correct_df, figures_dir / "correct_predictions.png", "High-Confidence Correct Predictions")
    _plot_image_grid(incorrect_df, figures_dir / "misclassified_predictions.png", "High-Confidence Misclassifications")
