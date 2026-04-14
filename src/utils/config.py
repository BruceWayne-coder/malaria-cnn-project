import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class ProjectConfig:
    project_root: Path = Path(__file__).resolve().parents[2]
    data_dir: Path = field(init=False)
    raw_data_dir: Path = field(init=False)
    processed_data_dir: Path = field(init=False)
    outputs_dir: Path = field(init=False)
    figures_dir: Path = field(init=False)
    reports_dir: Path = field(init=False)
    models_dir: Path = field(init=False)
    predictions_dir: Path = field(init=False)
    gradcam_dir: Path = field(init=False)
    configs_dir: Path = field(init=False)
    dataset_url: str = "https://data.lhncbc.nlm.nih.gov/public/Malaria/cell_images.zip"
    dataset_zip_name: str = "cell_images.zip"
    dataset_folder_name: str = "cell_images"
    class_names: tuple[str, str] = ("Parasitized", "Uninfected")
    negative_class_name: str = "Uninfected"
    positive_class_name: str = "Parasitized"
    random_seed: int = 42
    image_size: int = 224
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    split_strategy: str = "slide_group_7fold"

    def __post_init__(self) -> None:
        self.data_dir = self.project_root / "data"
        self.raw_data_dir = self.data_dir / "raw"
        self.processed_data_dir = self.data_dir / "processed"
        self.outputs_dir = self.project_root / "outputs"
        self.figures_dir = self.outputs_dir / "figures"
        self.reports_dir = self.outputs_dir / "reports"
        self.models_dir = self.outputs_dir / "models"
        self.predictions_dir = self.outputs_dir / "predictions"
        self.gradcam_dir = self.outputs_dir / "gradcam"
        self.configs_dir = self.project_root / "configs"

    @property
    def dataset_candidates(self) -> list[Path]:
        return [
            self.raw_data_dir / self.dataset_folder_name,
            self.raw_data_dir / self.dataset_folder_name / self.dataset_folder_name,
            self.project_root.parent / "archive" / self.dataset_folder_name,
            self.project_root.parent / "archive" / self.dataset_folder_name / self.dataset_folder_name,
        ]

    def resolve_dataset_root(self, explicit_path: str | None = None) -> Path:
        candidates: list[Path] = []
        if explicit_path:
            candidates.append(Path(explicit_path))
        candidates.extend(self.dataset_candidates)

        for candidate in candidates:
            candidate = candidate.resolve()
            if all((candidate / class_name).exists() for class_name in self.class_names):
                return candidate

        raise FileNotFoundError(
            "Could not find the NIH/NLM `cell_images` dataset. "
            "Expected class folders `Parasitized` and `Uninfected` under one of: "
            + ", ".join(str(path) for path in candidates)
        )


@dataclass
class TrainConfig:
    experiment_name: str
    model_name: str
    seed: int = 42
    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 2
    epochs: int = 12
    warmup_epochs: int = 2
    learning_rate: float = 3e-4
    fine_tune_learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    early_stopping_patience: int = 5
    scheduler_name: str = "cosine"
    scheduler_patience: int = 2
    scheduler_factor: float = 0.5
    min_learning_rate: float = 1e-6
    optimizer_name: str = "adamw"
    loss_name: str = "cross_entropy"
    use_class_weights: bool = False
    use_weighted_sampler: bool = False
    focal_gamma: float = 2.0
    label_smoothing: float = 0.0
    mixed_precision: bool = True
    freeze_backbone: bool = False
    unfreeze_at_epoch: int = 2
    trainable_backbone_layers: int | None = None
    augmentation_profile: str = "standard"
    save_every_epoch: bool = True
    pin_memory: bool = True
    max_grad_norm: float | None = None
    limit_train_batches: int | None = None
    limit_val_batches: int | None = None
    limit_test_batches: int | None = None

    @classmethod
    def from_json(cls, path: str | Path) -> "TrainConfig":
        with Path(path).open("r", encoding="utf-8") as file_handle:
            payload = json.load(file_handle)
        config = cls(**payload)
        config.validate()
        return config

    def to_dict(self) -> dict:
        return asdict(self)

    def validate(self) -> None:
        if self.batch_size == 0:
            raise ValueError("batch_size cannot be 0. Use a positive integer or -1 for auto sizing.")
        if self.epochs <= 0:
            raise ValueError("epochs must be positive.")
        if self.learning_rate <= 0 or self.fine_tune_learning_rate <= 0:
            raise ValueError("learning rates must be positive.")
        if self.model_name not in {"baseline_cnn", "resnet18", "resnet50", "efficientnet_b0"}:
            raise ValueError(f"Unsupported model_name: {self.model_name}")


def get_config() -> ProjectConfig:
    return ProjectConfig()
