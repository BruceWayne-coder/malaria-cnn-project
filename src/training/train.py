import argparse
import os
from pathlib import Path

from src.data.prepare_dataset import analyze_dataset, collect_image_records, create_group_stratified_splits, prepare_dataset_root
from src.training.trainer import ExperimentTrainer
from src.utils.config import TrainConfig, get_config
from src.utils.seed import set_seed


def ensure_dataset_ready(project_config, source_dir: str | None = None) -> None:
    dataset_root = prepare_dataset_root(project_config, explicit_path=source_dir, copy_into_project=False)
    dataframe = collect_image_records(dataset_root, project_config.class_names)
    splits = create_group_stratified_splits(dataframe, project_config.processed_data_dir, project_config.random_seed)
    analyze_dataset(dataframe, project_config.figures_dir, project_config.reports_dir, splits, dataset_root)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the malaria detection model.")
    parser.add_argument("--config", type=str, required=True, help="Path to an experiment JSON config.")
    parser.add_argument("--source-dir", type=str, default=None, help="Optional dataset root override.")
    args = parser.parse_args()

    project_config = get_config()
    os.environ.setdefault("TORCH_HOME", str(project_config.project_root / ".torch"))
    set_seed(project_config.random_seed)
    ensure_dataset_ready(project_config, source_dir=args.source_dir)

    train_config = TrainConfig.from_json(Path(args.config))
    trainer = ExperimentTrainer(project_config, train_config)
    summary = trainer.train()

    print("[INFO] Training complete.")
    print(f"[INFO] Experiment: {summary['experiment_name']}")
    print(f"[INFO] Validation macro F1: {summary['val_metrics']['f1_macro']:.4f}")
    print(f"[INFO] Test macro F1: {summary['test_metrics']['f1_macro']:.4f}")


if __name__ == "__main__":
    main()
