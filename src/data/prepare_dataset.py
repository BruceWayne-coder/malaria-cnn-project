import argparse
import hashlib
import json
import random
import re
import shutil
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import requests
import seaborn as sns
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

from src.utils.config import get_config
from src.utils.io import write_json
from src.utils.labels import get_class_to_label
from src.utils.seed import set_seed


def download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists():
        print(f"[INFO] Dataset zip already exists at: {destination}")
        return

    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()
    total_size = int(response.headers.get("content-length", 0))

    print(f"[INFO] Downloading dataset from: {url}")
    with destination.open("wb") as file_handle, tqdm(
        total=total_size,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
    ) as progress_bar:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                file_handle.write(chunk)
                progress_bar.update(len(chunk))


def extract_zip(zip_path: Path, extract_to: Path) -> None:
    print(f"[INFO] Extracting dataset to: {extract_to}")
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extract_to)


def infer_slide_id(filename: str) -> str:
    match = re.match(r"(.+)_cell_\d+\.png$", filename)
    return match.group(1) if match else filename.rsplit(".", maxsplit=1)[0]


def hash_file_quickly(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as file_handle:
        while True:
            chunk = file_handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def collect_image_records(dataset_root: Path, class_names: tuple[str, str]) -> pd.DataFrame:
    records = []
    config = get_config()
    label_map = get_class_to_label(config)

    for class_name in class_names:
        class_dir = dataset_root / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Expected class directory not found: {class_dir}")

        for image_path in sorted(class_dir.glob("*.png")):
            records.append(
                {
                    "filepath": str(image_path.resolve()),
                    "filename": image_path.name,
                    "class_name": class_name,
                    "label": label_map[class_name],
                    "slide_id": infer_slide_id(image_path.name),
                }
            )

    dataframe = pd.DataFrame(records)
    if dataframe.empty:
        raise ValueError("No images were found in the dataset directory.")
    dataframe["slide_id"] = dataframe["slide_id"].astype(str)
    return dataframe


def create_group_stratified_splits(
    dataframe: pd.DataFrame,
    processed_dir: Path,
    seed: int,
) -> dict[str, pd.DataFrame]:
    splitter = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    fold_assignments: dict[int, list[int]] = {}
    for fold_index, (_, valid_indices) in enumerate(
        splitter.split(
            dataframe["filepath"],
            dataframe["label"],
            groups=dataframe["slide_id"],
        )
    ):
        fold_assignments[fold_index] = valid_indices.tolist()

    test_fold = 0
    val_fold = 1
    train_folds = [2, 3, 4, 5, 6]

    train_df = dataframe.iloc[sum((fold_assignments[idx] for idx in train_folds), [])].copy()
    val_df = dataframe.iloc[fold_assignments[val_fold]].copy()
    test_df = dataframe.iloc[fold_assignments[test_fold]].copy()

    processed_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(processed_dir / "train.csv", index=False)
    val_df.to_csv(processed_dir / "val.csv", index=False)
    test_df.to_csv(processed_dir / "test.csv", index=False)

    return {"train": train_df, "val": val_df, "test": test_df}


def summarize_leakage_risk(splits: dict[str, pd.DataFrame]) -> dict:
    split_names = list(splits.keys())
    slide_overlap = {}
    filepath_overlap = {}

    for first_index, first_name in enumerate(split_names):
        for second_name in split_names[first_index + 1 :]:
            first_slides = set(splits[first_name]["slide_id"])
            second_slides = set(splits[second_name]["slide_id"])
            first_paths = set(splits[first_name]["filepath"])
            second_paths = set(splits[second_name]["filepath"])

            slide_overlap[f"{first_name}_vs_{second_name}"] = len(first_slides.intersection(second_slides))
            filepath_overlap[f"{first_name}_vs_{second_name}"] = len(first_paths.intersection(second_paths))

    return {
        "slide_overlap_counts": slide_overlap,
        "filepath_overlap_counts": filepath_overlap,
        "slide_level_group_split_used": True,
    }


def save_class_distribution_figure(dataframe: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 5))
    sns.countplot(data=dataframe, x="class_name", hue="class_name", palette="Set2", legend=False)
    plt.title("Class Distribution in Full Dataset")
    plt.xlabel("Class")
    plt.ylabel("Number of Images")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_sample_grid(dataframe: pd.DataFrame, output_path: Path, samples_per_class: int = 4) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    class_names = sorted(dataframe["class_name"].unique())
    sampled_by_class = {
        class_name: dataframe[dataframe["class_name"] == class_name].sample(
            n=min(samples_per_class, len(dataframe[dataframe["class_name"] == class_name])),
            random_state=42,
        ).reset_index(drop=True)
        for class_name in class_names
    }

    rows = len(class_names)
    cols = samples_per_class
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))

    if rows == 1:
        axes = [axes]

    for row_index, class_name in enumerate(class_names):
        class_samples = sampled_by_class[class_name]
        for col_index in range(cols):
            axis = axes[row_index][col_index] if rows > 1 else axes[col_index]
            axis.axis("off")
            if col_index < len(class_samples):
                image = Image.open(class_samples.loc[col_index, "filepath"]).convert("RGB")
                axis.imshow(image)
                axis.set_title(class_name)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_dataset_summary(
    dataframe: pd.DataFrame,
    splits: dict[str, pd.DataFrame],
    output_path: Path,
    dataset_root: Path,
) -> None:
    leakage_summary = summarize_leakage_risk(splits)
    duplicate_filename_count = int(dataframe["filename"].duplicated().sum())
    summary = {
        "dataset_root": str(dataset_root),
        "total_images": int(len(dataframe)),
        "class_counts": dataframe["class_name"].value_counts().to_dict(),
        "split_sizes": {split_name: int(len(split_df)) for split_name, split_df in splits.items()},
        "split_class_counts": {
            split_name: split_df["class_name"].value_counts().to_dict()
            for split_name, split_df in splits.items()
        },
        "split_slide_counts": {
            split_name: int(split_df["slide_id"].nunique())
            for split_name, split_df in splits.items()
        },
        "duplicate_filename_count_within_canonical_root": duplicate_filename_count,
        "leakage_summary": leakage_summary,
        "notes": [
            "Only one canonical dataset root is used even if duplicate nested folders exist elsewhere in the workspace.",
            "Splits are created at slide level using StratifiedGroupKFold to reduce leakage from related cells appearing across train and test.",
        ],
    }
    write_json(summary, output_path)


def save_split_metadata(
    splits: dict[str, pd.DataFrame],
    output_path: Path,
    dataset_root: Path,
) -> None:
    metadata = {
        "dataset_root": str(dataset_root),
        "split_files": {
            split_name: f"data/processed/{split_name}.csv"
            for split_name in splits
        },
        "split_counts": {split_name: int(len(split_df)) for split_name, split_df in splits.items()},
        "class_counts": {
            split_name: split_df["class_name"].value_counts().to_dict()
            for split_name, split_df in splits.items()
        },
        "unique_slide_counts": {
            split_name: int(split_df["slide_id"].nunique())
            for split_name, split_df in splits.items()
        },
        "leakage_checks": summarize_leakage_risk(splits),
    }
    write_json(metadata, output_path)


def analyze_dataset(dataframe: pd.DataFrame, figures_dir: Path, reports_dir: Path, splits: dict[str, pd.DataFrame], dataset_root: Path) -> None:
    save_class_distribution_figure(dataframe, figures_dir / "class_distribution.png")
    save_sample_grid(dataframe, figures_dir / "sample_grid.png")
    save_dataset_summary(dataframe, splits, reports_dir / "dataset_summary.json", dataset_root)
    save_split_metadata(splits, reports_dir / "split_metadata.json", dataset_root)


def prepare_dataset_root(config, explicit_path: str | None = None, copy_into_project: bool = False) -> Path:
    dataset_root = config.resolve_dataset_root(explicit_path)
    canonical_root = config.raw_data_dir / config.dataset_folder_name

    if dataset_root == canonical_root:
        return dataset_root

    if copy_into_project:
        if canonical_root.exists():
            return canonical_root
        print(f"[INFO] Copying dataset into project folder: {canonical_root}")
        shutil.copytree(dataset_root, canonical_root)
        return canonical_root

    return dataset_root


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the malaria RBC dataset.")
    parser.add_argument("--download", action="store_true", help="Download and extract the dataset.")
    parser.add_argument("--analyze", action="store_true", help="Generate dataset analysis artifacts.")
    parser.add_argument("--source-dir", type=str, default=None, help="Optional dataset root override.")
    parser.add_argument("--copy-into-project", action="store_true", help="Copy a detected external dataset into data/raw/cell_images.")
    args = parser.parse_args()

    config = get_config()
    set_seed(config.random_seed)

    zip_path = config.raw_data_dir / config.dataset_zip_name

    if args.download:
        download_file(config.dataset_url, zip_path)
        extract_zip(zip_path, config.raw_data_dir)

    dataset_root = prepare_dataset_root(config, args.source_dir, args.copy_into_project)

    dataframe = collect_image_records(dataset_root, config.class_names)
    random.seed(config.random_seed)
    splits = create_group_stratified_splits(dataframe, config.processed_data_dir, config.random_seed)

    if args.analyze:
        analyze_dataset(dataframe, config.figures_dir, config.reports_dir, splits, dataset_root)

    print("[INFO] Dataset preparation complete.")
    print(f"[INFO] Total images found: {len(dataframe)}")
    print(f"[INFO] Canonical dataset root used: {dataset_root}")
    print(f"[INFO] Split files saved in: {config.processed_data_dir}")


if __name__ == "__main__":
    main()
