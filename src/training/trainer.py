import csv
import platform
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.data.dataset import MalariaCellDataset
from src.data.transforms import get_eval_transforms, get_train_transforms
from src.evaluation.artifacts import save_prediction_galleries
from src.evaluation.metrics import (
    compute_metrics,
    save_confusion_matrix_figure,
    save_metrics_bundle,
    save_pr_curve,
    save_roc_curve,
    save_training_curves,
)
from src.models.model_factory import count_total_parameters, count_trainable_parameters, create_model
from src.training.losses import build_loss
from src.utils.config import ProjectConfig, TrainConfig
from src.utils.device import get_device, suggest_batch_size
from src.utils.io import ensure_directory, write_json
from src.utils.labels import label_to_class_name
from src.utils.seed import set_seed


class ExperimentTrainer:
    def __init__(self, project_config: ProjectConfig, train_config: TrainConfig) -> None:
        self.project_config = project_config
        self.train_config = train_config
        self.device = get_device()
        self.use_amp = self.device.type == "cuda" and train_config.mixed_precision
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.class_names = project_config.class_names

        if train_config.batch_size <= 0:
            self.train_config.batch_size = suggest_batch_size(train_config.model_name, self.device)

        self.run_root = ensure_directory(project_config.outputs_dir / "models" / train_config.experiment_name)
        self.figures_dir = ensure_directory(project_config.figures_dir / train_config.experiment_name)
        self.reports_dir = ensure_directory(project_config.reports_dir / train_config.experiment_name)
        self.predictions_dir = ensure_directory(project_config.predictions_dir / train_config.experiment_name)
        self.history_path = self.reports_dir / "history.csv"
        self.best_model_path = self.run_root / "best_model.pt"
        self.last_model_path = self.run_root / "last_model.pt"
        self.effective_num_workers = 0 if platform.system() == "Windows" else self.train_config.num_workers

        set_seed(train_config.seed)

    def _build_dataloaders(self) -> dict[str, DataLoader]:
        train_dataset = MalariaCellDataset(
            self.project_config.processed_data_dir / "train.csv",
            transform=get_train_transforms(self.train_config.image_size, self.train_config.augmentation_profile),
        )
        val_dataset = MalariaCellDataset(
            self.project_config.processed_data_dir / "val.csv",
            transform=get_eval_transforms(self.train_config.image_size),
        )
        test_dataset = MalariaCellDataset(
            self.project_config.processed_data_dir / "test.csv",
            transform=get_eval_transforms(self.train_config.image_size),
        )

        sampler = None
        shuffle = True
        class_weights = self._compute_class_weights(train_dataset)
        if self.train_config.use_weighted_sampler:
            labels = train_dataset.dataframe["label"].to_numpy()
            sample_weights = np.where(labels == 1, class_weights[1], class_weights[0]).astype(np.float32)
            sampler = WeightedRandomSampler(
                weights=torch.tensor(sample_weights, dtype=torch.double),
                num_samples=len(sample_weights),
                replacement=True,
            )
            shuffle = False

        common_kwargs = {
            "batch_size": self.train_config.batch_size,
            "num_workers": self.effective_num_workers,
            "pin_memory": self.train_config.pin_memory and self.device.type == "cuda",
        }
        return {
            "train": DataLoader(train_dataset, shuffle=shuffle if sampler is None else False, sampler=sampler, **common_kwargs),
            "val": DataLoader(val_dataset, shuffle=False, **common_kwargs),
            "test": DataLoader(test_dataset, shuffle=False, **common_kwargs),
        }

    def _compute_class_weights(self, dataset: MalariaCellDataset) -> np.ndarray:
        labels = dataset.dataframe["label"].to_numpy()
        counts = np.bincount(labels, minlength=2)
        total = counts.sum()
        weights = total / (2 * counts)
        return weights.astype(np.float32)

    def _build_model(self) -> torch.nn.Module:
        pretrained = self.train_config.model_name != "baseline_cnn"
        model = create_model(self.train_config.model_name, num_classes=2, pretrained=pretrained)
        if self.train_config.model_name != "baseline_cnn" and not self.train_config.freeze_backbone:
            for parameter in model.parameters():
                parameter.requires_grad = True
        return model.to(self.device)

    def _configure_fine_tuning(self, model: torch.nn.Module, unfreeze: bool) -> None:
        if self.train_config.model_name == "baseline_cnn" or not unfreeze:
            return
        for parameter in model.parameters():
            parameter.requires_grad = True

    def _build_optimizer(self, model: torch.nn.Module, fine_tuning: bool = False):
        learning_rate = self.train_config.fine_tune_learning_rate if fine_tuning else self.train_config.learning_rate
        trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        return AdamW(trainable_parameters, lr=learning_rate, weight_decay=self.train_config.weight_decay)

    def _build_scheduler(self, optimizer):
        if self.train_config.scheduler_name == "plateau":
            return ReduceLROnPlateau(
                optimizer,
                mode="max",
                factor=self.train_config.scheduler_factor,
                patience=self.train_config.scheduler_patience,
                min_lr=self.train_config.min_learning_rate,
            )
        return CosineAnnealingLR(
            optimizer,
            T_max=max(self.train_config.epochs, 1),
            eta_min=self.train_config.min_learning_rate,
        )

    def _build_criterion(self, class_weights: np.ndarray):
        weights_tensor = None
        if self.train_config.use_class_weights:
            weights_tensor = torch.tensor(class_weights, device=self.device, dtype=torch.float32)
        return build_loss(
            self.train_config.loss_name,
            class_weights=weights_tensor,
            label_smoothing=self.train_config.label_smoothing,
            focal_gamma=self.train_config.focal_gamma,
        )

    def _run_epoch(self, model, loader, criterion, optimizer=None, max_batches: int | None = None) -> dict:
        is_training = optimizer is not None
        model.train(is_training)
        total_loss = 0.0
        all_labels = []
        all_predictions = []
        total_seen = 0

        for batch_index, batch in enumerate(loader, start=1):
            inputs = batch["image"].to(self.device, non_blocking=True)
            labels = batch["label"].to(self.device, non_blocking=True)

            if is_training:
                optimizer.zero_grad(set_to_none=True)

            with torch.set_grad_enabled(is_training):
                autocast_device = "cuda" if self.device.type == "cuda" else "cpu"
                with torch.amp.autocast(device_type=autocast_device, enabled=self.use_amp):
                    logits = model(inputs)
                    loss = criterion(logits, labels)

                if is_training:
                    self.scaler.scale(loss).backward()
                    if self.train_config.max_grad_norm:
                        self.scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), self.train_config.max_grad_norm)
                    self.scaler.step(optimizer)
                    self.scaler.update()

            predictions = torch.argmax(logits, dim=1)
            total_loss += loss.item() * inputs.size(0)
            total_seen += inputs.size(0)
            all_labels.extend(labels.detach().cpu().numpy().tolist())
            all_predictions.extend(predictions.detach().cpu().numpy().tolist())
            if max_batches is not None and batch_index >= max_batches:
                break

        denominator = total_seen if total_seen > 0 else len(loader.dataset)
        mean_loss = total_loss / denominator
        f1_macro = f1_score(all_labels, all_predictions, average="macro", zero_division=0)
        return {"loss": mean_loss, "f1_macro": float(f1_macro)}

    @torch.no_grad()
    def predict(self, model, loader, max_batches: int | None = None) -> pd.DataFrame:
        model.eval()
        rows = []
        for batch_index, batch in enumerate(loader, start=1):
            inputs = batch["image"].to(self.device, non_blocking=True)
            labels = batch["label"].to(self.device, non_blocking=True)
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
                        "true_class": label_to_class_name(label_value, self.project_config),
                        "pred_class": label_to_class_name(pred_value, self.project_config),
                        "prob_uninfected": float(probabilities[index, 0].cpu().item()),
                        "prob_parasitized": float(probabilities[index, 1].cpu().item()),
                        "confidence": float(confidences[index].cpu().item()),
                        "is_correct": label_value == pred_value,
                    }
                )
            if max_batches is not None and batch_index >= max_batches:
                break
        return pd.DataFrame(rows)

    def train(self) -> dict:
        dataloaders = self._build_dataloaders()
        class_weights = self._compute_class_weights(dataloaders["train"].dataset)
        model = self._build_model()
        if self.train_config.freeze_backbone:
            self._configure_fine_tuning(model, unfreeze=False)

        optimizer = self._build_optimizer(model, fine_tuning=False)
        scheduler = self._build_scheduler(optimizer)
        criterion = self._build_criterion(class_weights)
        best_val_f1 = -1.0
        epochs_without_improvement = 0
        history_rows = []
        training_start = time.perf_counter()

        for epoch in range(1, self.train_config.epochs + 1):
            if self.train_config.freeze_backbone and epoch == self.train_config.unfreeze_at_epoch + 1:
                self._configure_fine_tuning(model, unfreeze=True)
                optimizer = self._build_optimizer(model, fine_tuning=True)
                scheduler = self._build_scheduler(optimizer)

            train_metrics = self._run_epoch(
                model,
                dataloaders["train"],
                criterion,
                optimizer,
                max_batches=self.train_config.limit_train_batches,
            )
            val_metrics = self._run_epoch(
                model,
                dataloaders["val"],
                criterion,
                max_batches=self.train_config.limit_val_batches,
            )

            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(val_metrics["f1_macro"])
            else:
                scheduler.step()

            history_rows.append(
                {
                    "epoch": epoch,
                    "train_loss": train_metrics["loss"],
                    "val_loss": val_metrics["loss"],
                    "train_f1_macro": train_metrics["f1_macro"],
                    "val_f1_macro": val_metrics["f1_macro"],
                    "learning_rate": optimizer.param_groups[0]["lr"],
                }
            )

            if self.train_config.save_every_epoch:
                self._save_checkpoint(model, optimizer, epoch, val_metrics["f1_macro"], self.run_root / f"epoch_{epoch:02d}.pt")

            if val_metrics["f1_macro"] > best_val_f1:
                best_val_f1 = val_metrics["f1_macro"]
                epochs_without_improvement = 0
                self._save_checkpoint(model, optimizer, epoch, best_val_f1, self.best_model_path)
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= self.train_config.early_stopping_patience:
                break

        total_training_time_sec = time.perf_counter() - training_start
        self._save_checkpoint(model, optimizer, epoch, best_val_f1, self.last_model_path)

        history_df = pd.DataFrame(history_rows)
        history_df.to_csv(self.history_path, index=False)
        save_training_curves(history_df, self.figures_dir / "training_curves.png")

        best_state = torch.load(self.best_model_path, map_location=self.device)
        model.load_state_dict(best_state["model_state_dict"])

        val_predictions = self.predict(model, dataloaders["val"], max_batches=self.train_config.limit_val_batches)
        test_predictions = self.predict(model, dataloaders["test"], max_batches=self.train_config.limit_test_batches)

        val_metrics = self._finalize_split_outputs("val", val_predictions)
        test_metrics = self._finalize_split_outputs("test", test_predictions)
        comparison_row = self._build_summary_row(model, total_training_time_sec, val_metrics, test_metrics)
        self._append_comparison_row(comparison_row)

        run_summary = {
            "experiment_name": self.train_config.experiment_name,
            "device": str(self.device),
            "used_mixed_precision": self.use_amp,
            "total_training_time_sec": total_training_time_sec,
            "best_val_f1_macro": best_val_f1,
            "model_total_parameters": count_total_parameters(model),
            "model_trainable_parameters": count_trainable_parameters(model),
            "train_config": asdict(self.train_config),
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
        }
        write_json(run_summary, self.reports_dir / "run_summary.json")
        return run_summary

    def _finalize_split_outputs(self, split_name: str, predictions_df: pd.DataFrame) -> dict:
        y_true = predictions_df["true_label"].to_numpy()
        y_pred = predictions_df["pred_label"].to_numpy()
        y_prob = predictions_df["prob_parasitized"].to_numpy()
        metrics = compute_metrics(y_true, y_pred, y_prob, self.class_names)

        predictions_df.to_csv(self.predictions_dir / f"{split_name}_predictions.csv", index=False)
        save_metrics_bundle(metrics, self.reports_dir / f"{split_name}_metrics.json")
        save_confusion_matrix_figure(np.array(metrics["confusion_matrix"]), self.class_names, self.figures_dir / f"{split_name}_confusion_matrix.png")
        save_roc_curve(y_true, y_prob, self.figures_dir / f"{split_name}_roc_curve.png")
        save_pr_curve(y_true, y_prob, self.figures_dir / f"{split_name}_pr_curve.png")

        if split_name == "test":
            save_prediction_galleries(predictions_df, self.figures_dir)

        return metrics

    def _save_checkpoint(self, model, optimizer, epoch: int, val_f1: float, output_path: Path) -> None:
        torch.save(
            {
                "epoch": epoch,
                "val_f1_macro": val_f1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_config": asdict(self.train_config),
            },
            output_path,
        )

    def _build_summary_row(self, model, training_time: float, val_metrics: dict, test_metrics: dict) -> dict:
        is_smoke_test = any(
            value is not None
            for value in [
                self.train_config.limit_train_batches,
                self.train_config.limit_val_batches,
                self.train_config.limit_test_batches,
            ]
        )
        return {
            "experiment_name": self.train_config.experiment_name,
            "model_name": self.train_config.model_name,
            "is_smoke_test": is_smoke_test,
            "augmentation_profile": self.train_config.augmentation_profile,
            "loss_name": self.train_config.loss_name,
            "use_class_weights": self.train_config.use_class_weights,
            "use_weighted_sampler": self.train_config.use_weighted_sampler,
            "parameter_count_total": count_total_parameters(model),
            "parameter_count_trainable": count_trainable_parameters(model),
            "training_time_sec": round(training_time, 2),
            "val_accuracy": val_metrics["accuracy"],
            "val_f1_macro": val_metrics["f1_macro"],
            "val_infected_recall": val_metrics["infected_recall"],
            "val_infected_f1": val_metrics["infected_f1"],
            "test_accuracy": test_metrics["accuracy"],
            "test_f1_macro": test_metrics["f1_macro"],
            "test_infected_recall": test_metrics["infected_recall"],
            "test_infected_f1": test_metrics["infected_f1"],
            "test_roc_auc": test_metrics["roc_auc"],
            "test_pr_auc": test_metrics["pr_auc"],
            "pros": "",
            "cons": "",
        }

    def _append_comparison_row(self, row: dict) -> None:
        comparison_path = self.project_config.reports_dir / "model_comparison.csv"
        write_header = not comparison_path.exists()
        with comparison_path.open("a", encoding="utf-8", newline="") as file_handle:
            writer = csv.DictWriter(file_handle, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)
