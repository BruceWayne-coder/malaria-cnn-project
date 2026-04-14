import json
from datetime import datetime

from src.app.demo_assets import generate_app_demo_assets
from src.explainability.gradcam import create_gradcam_for_image
from src.inference.predictor import predict_batch_from_csv, predict_one_image
from src.utils.config import get_config
from src.utils.io import write_json
from src.utils.model_io import resolve_best_checkpoint, save_best_model_card, save_model_metadata


def main() -> None:
    project_config = get_config()
    checkpoint_path = resolve_best_checkpoint(project_config)
    config_path = project_config.configs_dir / "experiments" / "resnet18_weighted.json"
    metrics_path = project_config.reports_dir / "resnet18_weighted_standard" / "test_metrics.json"

    with metrics_path.open("r", encoding="utf-8") as file_handle:
        metrics = json.load(file_handle)

    save_model_metadata(
        checkpoint_path=checkpoint_path,
        config_path=config_path,
        metrics=metrics,
        output_path=project_config.reports_dir / "best_model_metadata.json",
    )
    save_best_model_card(project_config.reports_dir / "best_model_card.md")

    sample_csv = project_config.processed_data_dir / "test.csv"
    batch_df = predict_batch_from_csv(sample_csv, checkpoint_path, config_path, limit=8)
    batch_output = project_config.predictions_dir / "quality_check_batch.csv"
    batch_df.to_csv(batch_output, index=False)

    sample_image = batch_df.iloc[0]["filepath"]
    single_prediction = predict_one_image(sample_image, checkpoint_path, config_path)
    create_gradcam_for_image(
        sample_image,
        checkpoint_path,
        config_path,
        output_dir=project_config.gradcam_dir / "quality_check_single",
    )

    app_demo_dir = generate_app_demo_assets()
    summary = {
        "run_at": datetime.now().isoformat(),
        "checkpoint_exists": True,
        "single_image_prediction": {
            "filepath": sample_image,
            "predicted_class": single_prediction["predicted_class"],
            "confidence": single_prediction["confidence"],
        },
        "batch_sanity_count": int(len(batch_df)),
        "batch_output": str(batch_output),
        "gradcam_output_dir": str(project_config.gradcam_dir / "quality_check_single"),
        "app_demo_dir": str(app_demo_dir),
    }
    write_json(summary, project_config.reports_dir / "quality_check_summary.json")
    print("[INFO] Quality checks complete.")
