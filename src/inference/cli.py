import argparse
from pathlib import Path

import pandas as pd

from src.inference.predictor import predict_batch_from_csv, predict_one_image
from src.utils.config import get_config
from src.utils.io import ensure_directory
from src.utils.model_io import resolve_best_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict malaria class for one image or a small batch.")
    parser.add_argument("--image", type=str, default=None, help="Path to a single image.")
    parser.add_argument("--csv", type=str, default=None, help="Optional CSV file for small-batch prediction.")
    parser.add_argument(
        "--config",
        type=str,
        default="e:\\ai\\malaria-cnn-project\\configs\\experiments\\resnet18_weighted.json",
        help="Path to the experiment config.",
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to the checkpoint.")
    parser.add_argument("--limit", type=int, default=8, help="Batch limit for CSV mode.")
    args = parser.parse_args()

    project_config = get_config()
    checkpoint_path = args.checkpoint or str(resolve_best_checkpoint(project_config))

    if args.image:
        result = predict_one_image(args.image, checkpoint_path, args.config)
        output_dir = ensure_directory(project_config.predictions_dir / "single_image")
        pd.DataFrame([result]).to_csv(output_dir / "single_prediction.csv", index=False)
        print("[INFO] Prediction complete.")
        print(f"[INFO] Predicted class: {result['predicted_class']}")
        print(f"[INFO] Confidence: {result['confidence']:.4f}")
        return

    if args.csv:
        dataframe = predict_batch_from_csv(args.csv, checkpoint_path, args.config, limit=args.limit)
        output_dir = ensure_directory(project_config.predictions_dir / "batch")
        dataframe.to_csv(output_dir / "batch_predictions.csv", index=False)
        print("[INFO] Batch prediction complete.")
        print(f"[INFO] Saved rows: {len(dataframe)}")
        return

    raise SystemExit("Provide either --image or --csv.")
