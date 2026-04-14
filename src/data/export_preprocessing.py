from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.data.transforms import get_eval_transforms, get_train_transforms
from src.utils.config import get_config
from src.utils.io import ensure_directory


plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    }
)


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)


@dataclass
class ExportRecord:
    sample_id: str
    label: int
    class_name: str
    filepath: str


def denormalize_for_display(tensor) -> np.ndarray:
    array = tensor.detach().cpu().numpy()
    array = array * IMAGENET_STD + IMAGENET_MEAN
    array = np.clip(array, 0.0, 1.0)
    return np.transpose(array, (1, 2, 0))


def _save_image_array(array: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(path, np.clip(array, 0.0, 1.0))


def _sample_examples(dataframe: pd.DataFrame, total_samples: int, seed: int) -> pd.DataFrame:
    per_class = max(total_samples // 2, 1)
    pieces = []
    for class_name in sorted(dataframe["class_name"].unique()):
        class_df = dataframe[dataframe["class_name"] == class_name]
        pieces.append(class_df.sample(min(per_class, len(class_df)), random_state=seed))
    sampled = pd.concat(pieces).reset_index(drop=True)
    if len(sampled) < total_samples:
        remaining = dataframe.drop(sampled.index, errors="ignore")
        if not remaining.empty:
            extra = remaining.sample(min(total_samples - len(sampled), len(remaining)), random_state=seed)
            sampled = pd.concat([sampled, extra], ignore_index=True)
    return sampled.head(total_samples).copy()


def _build_contact_sheet(
    output_path: Path,
    title: str,
    panels: list[np.ndarray],
    panel_titles: list[str],
    footer: str | None = None,
) -> None:
    fig, axes = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3.6))
    if len(panels) == 1:
        axes = [axes]
    for axis, panel, panel_title in zip(axes, panels, panel_titles):
        axis.imshow(panel)
        axis.set_title(panel_title)
        axis.axis("off")
    fig.suptitle(title, fontsize=14)
    if footer:
        fig.text(0.5, 0.03, footer, ha="center", va="center", fontsize=10)
    plt.tight_layout(rect=[0, 0.05, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()


def _export_transform_table(output_dir: Path) -> None:
    rows = [
        {
            "stage": "Offline dataset preparation",
            "transform_name": "Slide-group split creation",
            "purpose": "Create leakage-aware train/val/test CSV files",
            "applied_during_train": "Indirectly, via CSV selection",
            "applied_during_val_test": "Indirectly, via CSV selection",
            "deterministic_or_random": "Deterministic after seed is fixed",
            "why_used": "Keeps related cells from the same slide out of different splits",
        },
        {
            "stage": "Train loader",
            "transform_name": "Resize(224x224)",
            "purpose": "Match the ResNet18 input size",
            "applied_during_train": "Yes",
            "applied_during_val_test": "Yes",
            "deterministic_or_random": "Deterministic",
            "why_used": "Makes image size consistent across all batches",
        },
        {
            "stage": "Train loader",
            "transform_name": "RandomHorizontalFlip(p=0.5)",
            "purpose": "Improve orientation robustness",
            "applied_during_train": "Yes",
            "applied_during_val_test": "No",
            "deterministic_or_random": "Random",
            "why_used": "Cells can appear mirrored without changing class",
        },
        {
            "stage": "Train loader",
            "transform_name": "RandomVerticalFlip(p=0.2)",
            "purpose": "Improve robustness to vertical orientation changes",
            "applied_during_train": "Yes",
            "applied_during_val_test": "No",
            "deterministic_or_random": "Random",
            "why_used": "Microscope crops do not have a fixed top/bottom orientation",
        },
        {
            "stage": "Train loader",
            "transform_name": "RandomRotation(15 deg)",
            "purpose": "Handle mild rotation variability",
            "applied_during_train": "Yes",
            "applied_during_val_test": "No",
            "deterministic_or_random": "Random",
            "why_used": "Cells are not always centered with the same angle",
        },
        {
            "stage": "Train loader",
            "transform_name": "ColorJitter(brightness, contrast, saturation, hue)",
            "purpose": "Handle stain and illumination variation",
            "applied_during_train": "Yes",
            "applied_during_val_test": "No",
            "deterministic_or_random": "Random",
            "why_used": "Microscopy images vary in brightness and color balance",
        },
        {
            "stage": "Train loader",
            "transform_name": "RandomApply(GaussianBlur, p=0.15)",
            "purpose": "Improve tolerance to mild blur",
            "applied_during_train": "Yes",
            "applied_during_val_test": "No",
            "deterministic_or_random": "Random",
            "why_used": "Some cells are slightly out of focus",
        },
        {
            "stage": "Train loader",
            "transform_name": "ToTensor()",
            "purpose": "Convert image into tensor format",
            "applied_during_train": "Yes",
            "applied_during_val_test": "Yes",
            "deterministic_or_random": "Deterministic",
            "why_used": "PyTorch models operate on tensors, not PIL images",
        },
        {
            "stage": "Train loader",
            "transform_name": "RandomApply(AddGaussianNoise(std=0.02), p=0.15)",
            "purpose": "Improve tolerance to mild sensor/noise artifacts",
            "applied_during_train": "Yes",
            "applied_during_val_test": "No",
            "deterministic_or_random": "Random",
            "why_used": "Adds gentle perturbations without distorting class structure",
        },
        {
            "stage": "All splits",
            "transform_name": "Normalize(ImageNet mean/std)",
            "purpose": "Match the scale expected by pretrained ResNet18",
            "applied_during_train": "Yes",
            "applied_during_val_test": "Yes",
            "deterministic_or_random": "Deterministic",
            "why_used": "Stabilizes training and keeps inference consistent with transfer learning",
        },
    ]

    dataframe = pd.DataFrame(rows)
    csv_path = output_dir / "preprocessing_transform_table.csv"
    md_path = output_dir / "preprocessing_transform_table.md"
    dataframe.to_csv(csv_path, index=False)

    lines = [
        "# Preprocessing Transform Table",
        "",
        "| Stage | Transform | Purpose | Train? | Val/Test? | Type | Why Used |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for _, row in dataframe.iterrows():
        lines.append(
            f"| {row['stage']} | {row['transform_name']} | {row['purpose']} | "
            f"{row['applied_during_train']} | {row['applied_during_val_test']} | "
            f"{row['deterministic_or_random']} | {row['why_used']} |"
        )
    md_path.write_text("\n".join(lines), encoding="utf-8")


def _write_explanation_docs(project_root: Path) -> None:
    explained = [
        "# Preprocessing Pipeline Explained",
        "",
        "## 1. Offline work before training",
        "",
        "The repository does not permanently preprocess every image into a new dataset folder before training.",
        "The offline step is dataset preparation: the code scans the NIH/NLM `cell_images` folders, reads file paths and labels, extracts a slide identifier from the filename, and writes `train.csv`, `val.csv`, and `test.csv`.",
        "This happens in `src/data/prepare_dataset.py`.",
        "",
        "Offline outputs include:",
        "- split CSV files in `data/processed/`",
        "- dataset summary and split metadata in `outputs/reports/`",
        "",
        "## 2. Online preprocessing during training",
        "",
        "During training, images are opened from their original file paths and transformed in memory when each batch is loaded.",
        "This happens in `src/data/dataset.py`, which loads the image, then applies the transform object passed into the dataset.",
        "The training transforms are defined in `src/data/transforms.py`.",
        "",
        "Training pipeline used for the final model:",
        "- resize to `224 x 224`",
        "- random horizontal flip",
        "- random vertical flip",
        "- random rotation up to 15 degrees",
        "- mild color jitter",
        "- random mild Gaussian blur",
        "- tensor conversion",
        "- random mild Gaussian noise",
        "- ImageNet normalization",
        "",
        "These steps are on-the-fly. They are not saved back to disk for the real training pipeline.",
        "",
        "## 3. Validation, test, and single-image inference",
        "",
        "Validation, test, and app inference use a simpler deterministic pipeline so evaluation is fair and repeatable.",
        "That pipeline is:",
        "- resize to `224 x 224`",
        "- tensor conversion",
        "- ImageNet normalization",
        "",
        "The validation/test transform is also defined in `src/data/transforms.py`.",
        "Single-image prediction uses the same deterministic transform in `src/inference/predictor.py`.",
        "",
        "## 4. Deterministic vs random steps",
        "",
        "Deterministic steps:",
        "- slide-group split creation after fixing the seed",
        "- resize",
        "- tensor conversion",
        "- normalization",
        "- validation/test/inference preprocessing",
        "",
        "Random steps used only during training:",
        "- horizontal flip",
        "- vertical flip",
        "- rotation",
        "- color jitter",
        "- optional Gaussian blur",
        "- optional Gaussian noise",
        "",
        "## 5. What is stored permanently and what is not",
        "",
        "Stored permanently:",
        "- raw dataset images",
        "- split CSV files",
        "- analysis reports and figures",
        "",
        "Generated on the fly during model use:",
        "- training augmentations",
        "- normalized model inputs",
        "- validation/test transformed tensors",
        "",
        "## 6. Why this design was used",
        "",
        "This is the standard deep-learning pattern for image classification.",
        "It preserves the raw dataset, avoids storing many redundant augmented copies, and gives the model a slightly different but realistic version of each training image at every epoch.",
    ]
    viva = [
        "# Preprocessing Flow For Viva",
        "",
        "## Short version",
        "",
        "The repo uses a mixed pipeline.",
        "Before training, it only prepares the dataset metadata and grouped train/validation/test CSV files.",
        "The actual image preprocessing and augmentation happen when the dataloader reads each image during training or evaluation.",
        "",
        "## If asked for the exact sequence",
        "",
        "1. `prepare_dataset.py` scans the raw NIH/NLM dataset and writes split CSV files.",
        "2. `MalariaCellDataset` opens the original image file when a sample is requested.",
        "3. During training, `get_train_transforms()` applies resize, random augmentation, tensor conversion, and normalization.",
        "4. During validation, test, and app inference, `get_eval_transforms()` applies only resize, tensor conversion, and normalization.",
        "",
        "## What the model actually sees",
        "",
        "During training, the model sees a resized and normalized tensor, sometimes with random flips, rotation, color jitter, blur, or Gaussian noise.",
        "During inference, the model sees a resized and normalized tensor without random changes.",
        "",
        "## Important wording",
        "",
        "Do not say that all images were permanently preprocessed and saved before training.",
        "The correct statement is that split preparation was done offline, while image transforms were applied on the fly in the dataloader.",
    ]
    qa = [
        "# Preprocessing QA For Instructor",
        "",
        "## Question",
        "",
        "Did we preprocess everything once and then train separately, or did preprocessing happen during training?",
        "",
        "## Simple answer",
        "",
        "This project used a mixed setup. The dataset split was prepared once and saved as CSV files, but the image transforms themselves were applied when the model loaded each batch. So the raw images stayed unchanged on disk, while preprocessing and augmentation happened on the fly.",
        "",
        "## Technical answer",
        "",
        "Offline processing in this repository is limited to dataset indexing, slide-group extraction, and train/validation/test CSV generation in `src/data/prepare_dataset.py`. Pixel-level transforms are applied at runtime by `MalariaCellDataset` using `get_train_transforms()` or `get_eval_transforms()` from `src/data/transforms.py`. This means training augmentation is stochastic and in-memory, while validation/test/inference preprocessing is deterministic and reproducible.",
        "",
        "## Why this is standard",
        "",
        "This approach keeps the original dataset intact, reduces storage overhead, and allows the model to see slightly different realistic variants of the same image during training. It is the usual design for image classification pipelines in PyTorch and TensorFlow projects.",
    ]
    (project_root / "PREPROCESSING_PIPELINE_EXPLAINED.md").write_text("\n".join(explained), encoding="utf-8")
    (project_root / "PREPROCESSING_FLOW_FOR_VIVA.md").write_text("\n".join(viva), encoding="utf-8")
    (project_root / "PREPROCESSING_QA_FOR_INSTRUCTOR.md").write_text("\n".join(qa), encoding="utf-8")


def _write_ppt_notes(reports_dir: Path) -> None:
    lines = [
        "# PPT Notes - Preprocessing",
        "",
        "## before_vs_after_preprocessing.png",
        "Caption: The raw RBC crop is resized to the model input size, then normalized before it is fed to the network.",
        "- The panel shows a denormalized display copy so the audience can see what the tensor roughly represents.",
        "- Normalization is part of the model pipeline, not a cosmetic image enhancement step.",
        "",
        "## raw_to_input_to_augmentations.png",
        "Caption: Only the real preprocessing and augmentation steps from the final training pipeline are shown here.",
        "- Resize and normalization happen for every sample.",
        "- The random augmentations appear only during training and are generated on the fly.",
        "",
        "## train_vs_inference_transforms.png",
        "Caption: Training uses stochastic augmentation, while validation, test, and app inference use a deterministic transform.",
        "- This keeps evaluation fair and reproducible.",
        "- It also matches the inference path used by the Streamlit demo.",
        "",
        "## what_the_model_sees.png",
        "Caption: The network does not see a beautified microscopy image; it sees a resized, normalized tensor representation.",
        "- The human-viewable panel is included only to explain normalization visually.",
        "- Raw images are preserved on disk throughout the project.",
    ]
    (reports_dir / "ppt_notes_preprocessing.md").write_text("\n".join(lines), encoding="utf-8")


def export_preprocessing_examples(sample_count: int = 12, seed: int = 42) -> dict:
    config = get_config()
    processed_dir = config.processed_data_dir
    reports_dir = ensure_directory(config.reports_dir)
    evidence_root = ensure_directory(config.outputs_dir / "preprocessing_evidence")
    raw_dir = ensure_directory(evidence_root / "raw")
    resized_dir = ensure_directory(evidence_root / "resized")
    augmented_dir = ensure_directory(evidence_root / "augmented")
    panels_dir = ensure_directory(evidence_root / "panels")
    ppt_dir = ensure_directory(config.outputs_dir / "ppt_pack" / "02_preprocessing")

    dataframe = pd.read_csv(processed_dir / "test.csv")
    sampled = _sample_examples(dataframe, total_samples=sample_count, seed=seed)
    eval_transform = get_eval_transforms(config.image_size)
    train_transform = get_train_transforms(config.image_size, profile="standard")

    export_rows = []

    for index, row in sampled.reset_index(drop=True).iterrows():
        record = ExportRecord(
            sample_id=f"sample_{index + 1:02d}",
            label=int(row["label"]),
            class_name=str(row["class_name"]),
            filepath=str(row["filepath"]),
        )
        image = Image.open(record.filepath).convert("RGB")
        resized = image.resize((config.image_size, config.image_size))
        eval_tensor = eval_transform(image)
        model_view = denormalize_for_display(eval_tensor)

        raw_path = raw_dir / f"{record.sample_id}_{record.class_name}_raw.png"
        resized_path = resized_dir / f"{record.sample_id}_{record.class_name}_resized.png"
        model_view_path = resized_dir / f"{record.sample_id}_{record.class_name}_model_view.png"

        image.save(raw_path)
        resized.save(resized_path)
        _save_image_array(model_view, model_view_path)

        aug_arrays = []
        aug_paths = []
        for aug_index in range(4):
            augmented_array = denormalize_for_display(train_transform(image))
            aug_arrays.append(augmented_array)
            aug_path = augmented_dir / f"{record.sample_id}_{record.class_name}_aug_{aug_index + 1}.png"
            _save_image_array(augmented_array, aug_path)
            aug_paths.append(str(aug_path))

        title = f"{record.sample_id} | True label: {record.class_name}"
        footer = "Raw image is stored on disk. Resize, normalization, and augmentation are applied in memory."
        panel_path = panels_dir / f"{record.sample_id}_{record.class_name}_panel.png"
        _build_contact_sheet(
            output_path=panel_path,
            title=title,
            panels=[np.array(image), np.array(resized), model_view] + aug_arrays,
            panel_titles=["Raw", "Resized", "Model-view input", "Aug 1", "Aug 2", "Aug 3", "Aug 4"],
            footer=footer,
        )

        export_rows.append(
            {
                "sample_id": record.sample_id,
                "class_name": record.class_name,
                "label": record.label,
                "filepath": record.filepath,
                "raw_path": str(raw_path),
                "resized_path": str(resized_path),
                "model_view_path": str(model_view_path),
                "panel_path": str(panel_path),
                "augmented_paths": " | ".join(aug_paths),
            }
        )

    export_df = pd.DataFrame(export_rows)
    export_df.to_csv(reports_dir / "preprocessing_export_manifest.csv", index=False)

    first = export_rows[0]
    first_raw = np.array(Image.open(first["raw_path"]).convert("RGB"))
    first_resized = np.array(Image.open(first["resized_path"]).convert("RGB"))
    first_model = np.array(Image.open(first["model_view_path"]).convert("RGB"))
    first_aug_paths = first["augmented_paths"].split(" | ")
    first_augs = [np.array(Image.open(path).convert("RGB")) for path in first_aug_paths[:3]]

    _build_contact_sheet(
        output_path=ppt_dir / "before_vs_after_preprocessing.png",
        title="Before vs After Preprocessing",
        panels=[first_raw, first_resized, first_model],
        panel_titles=["Raw image", "Resized to 224x224", "Human-viewable model input"],
        footer="Normalization is shown here as a display-friendly view, not as a separate saved training dataset.",
    )

    _build_contact_sheet(
        output_path=ppt_dir / "raw_to_input_to_augmentations.png",
        title="Raw to Input to Augmented Training Views",
        panels=[first_raw, first_resized, first_model] + first_augs,
        panel_titles=["Raw", "Resized", "Model-view input", "Aug 1", "Aug 2", "Aug 3"],
        footer="Augmentations are generated on the fly only for the training split.",
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].axis("off")
    axes[1].axis("off")
    axes[0].text(
        0.03,
        0.95,
        "\n".join(
            [
                "Training transform",
                "",
                "1. Resize to 224x224",
                "2. Random horizontal flip",
                "3. Random vertical flip",
                "4. Random rotation",
                "5. Mild color jitter",
                "6. Optional Gaussian blur",
                "7. ToTensor",
                "8. Optional Gaussian noise",
                "9. Normalize",
            ]
        ),
        va="top",
        ha="left",
        fontsize=12,
        bbox=dict(boxstyle="round,pad=0.5", fc="#F8F9FA", ec="#4E79A7", lw=1.8),
    )
    axes[1].text(
        0.03,
        0.95,
        "\n".join(
            [
                "Validation / test / inference transform",
                "",
                "1. Resize to 224x224",
                "2. ToTensor",
                "3. Normalize",
                "",
                "No random augmentation is applied.",
                "This keeps evaluation and app predictions reproducible.",
            ]
        ),
        va="top",
        ha="left",
        fontsize=12,
        bbox=dict(boxstyle="round,pad=0.5", fc="#F8F9FA", ec="#59A14F", lw=1.8),
    )
    plt.tight_layout()
    plt.savefig(ppt_dir / "train_vs_inference_transforms.png", dpi=180, bbox_inches="tight")
    plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    axes[0].imshow(first_resized)
    axes[0].set_title("Readable resized crop")
    axes[1].imshow(first_model)
    axes[1].set_title("Display-friendly normalized view")
    axes[2].axis("off")
    axes[2].text(
        0.02,
        0.95,
        "\n".join(
            [
                "What the model sees",
                "",
                "A tensor created from the resized image,",
                "scaled with ImageNet mean/std normalization.",
                "",
                "The tensor itself is numeric, not a saved PNG.",
                "The figure shows a denormalized display copy",
                "so the preprocessing can be explained in class.",
            ]
        ),
        va="top",
        ha="left",
        fontsize=11,
        bbox=dict(boxstyle="round,pad=0.5", fc="#F8F9FA", ec="#E15759", lw=1.8),
    )
    for axis in axes[:2]:
        axis.axis("off")
    plt.tight_layout()
    plt.savefig(ppt_dir / "what_the_model_sees.png", dpi=180, bbox_inches="tight")
    plt.close()

    _write_explanation_docs(config.project_root)
    _write_ppt_notes(reports_dir)
    _export_transform_table(reports_dir)

    return {
        "sample_count": len(export_rows),
        "evidence_root": str(evidence_root),
        "ppt_preprocessing_dir": str(ppt_dir),
        "manifest_csv": str(reports_dir / "preprocessing_export_manifest.csv"),
    }
