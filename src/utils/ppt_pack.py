import json
import math
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from torchvision import transforms

from src.data.transforms import get_eval_transforms, get_train_transforms
from src.utils.config import get_config


plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.size": 12,
        "axes.titlesize": 16,
        "axes.labelsize": 12,
        "legend.fontsize": 11,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
    }
)


def _ensure(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _save_markdown(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines), encoding="utf-8")


def _load_image(path: str | Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def _make_grid(image_paths: list[str], titles: list[str], output_path: Path, title: str, cols: int = 4) -> None:
    rows = math.ceil(len(image_paths) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = np.atleast_1d(axes).flatten()
    for ax in axes:
        ax.axis("off")
    for i, image_path in enumerate(image_paths):
        axes[i].imshow(_load_image(image_path))
        axes[i].set_title(titles[i], fontsize=10)
    fig.suptitle(title, fontsize=16)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()


def _denormalize_for_display(tensor):
    mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
    arr = tensor.numpy()
    arr = arr * std + mean
    arr = np.clip(arr, 0.0, 1.0)
    return np.transpose(arr, (1, 2, 0))


def build_pack() -> None:
    cfg = get_config()
    ppt_root = _ensure(cfg.outputs_dir / "ppt_pack")
    phase1 = _ensure(ppt_root / "01_problem_and_data")
    phase2 = _ensure(ppt_root / "02_preprocessing")
    phase3 = _ensure(ppt_root / "03_models")
    phase4 = _ensure(ppt_root / "04_results")
    phase5 = _ensure(ppt_root / "05_error_analysis")
    phase6 = _ensure(ppt_root / "06_explainability")

    reports_dir = cfg.reports_dir
    figures_dir = cfg.figures_dir
    preds_dir = cfg.predictions_dir / "resnet18_weighted_standard"

    dataset_summary = _read_json(reports_dir / "dataset_summary.json")
    split_metadata = _read_json(reports_dir / "split_metadata.json")
    split_audit = _read_json(reports_dir / "split_audit.json")
    generalization = _read_json(reports_dir / "generalization_audit.json")
    calibration = _read_json(reports_dir / "calibration_report.json")
    threshold = _read_json(reports_dir / "threshold_analysis.json")
    robustness = _read_json(reports_dir / "robustness_eval.json")
    reproducibility = _read_json(reports_dir / "reproducibility_check.json")
    gradcam_summary = (reports_dir / "gradcam_summary.md").read_text(encoding="utf-8")
    champion = _read_json(reports_dir / "resnet18_weighted_standard" / "run_summary.json")
    baseline = _read_json(reports_dir / "baseline_cnn_ce_standard" / "run_summary.json")
    efficientnet = _read_json(reports_dir / "efficientnet_b0_smoke_fast" / "test_metrics_eval.json")
    confirm = _read_json(reports_dir / "resnet18_weighted_confirm_seed123" / "run_summary.json")

    test_preds = pd.read_csv(preds_dir / "test_predictions.csv")
    train_df = pd.read_csv(cfg.processed_data_dir / "train.csv")
    val_df = pd.read_csv(cfg.processed_data_dir / "val.csv")
    test_df = pd.read_csv(cfg.processed_data_dir / "test.csv")

    # Phase A
    class_counts = dataset_summary["class_counts"]
    plt.figure(figsize=(7, 5))
    plt.bar(["Uninfected", "Parasitized"], [class_counts["Uninfected"], class_counts["Parasitized"]], color=["#5DA5DA", "#F15854"])
    plt.title("Class Distribution in NIH/NLM Malaria RBC Dataset")
    plt.ylabel("Number of Images")
    plt.tight_layout()
    plt.savefig(phase1 / "class_distribution_chart.png", dpi=180)
    plt.close()

    plt.figure(figsize=(7, 5))
    split_names = ["Train", "Validation", "Test"]
    split_counts = [split_audit["sample_counts"]["train"], split_audit["sample_counts"]["val"], split_audit["sample_counts"]["test"]]
    plt.bar(split_names, split_counts, color=["#4E79A7", "#F28E2B", "#59A14F"])
    plt.title("Grouped Train / Validation / Test Split Counts")
    plt.ylabel("Number of Images")
    plt.tight_layout()
    plt.savefig(phase1 / "split_counts_chart.png", dpi=180)
    plt.close()

    uninfected_examples = test_df[test_df["class_name"] == "Uninfected"].sample(8, random_state=42)
    parasitized_examples = test_df[test_df["class_name"] == "Parasitized"].sample(8, random_state=42)
    _make_grid(uninfected_examples["filepath"].tolist(), [Path(p).name[:18] for p in uninfected_examples["filepath"]], phase1 / "uninfected_sample_grid.png", "Sample Uninfected RBC Images")
    _make_grid(parasitized_examples["filepath"].tolist(), [Path(p).name[:18] for p in parasitized_examples["filepath"]], phase1 / "parasitized_sample_grid.png", "Sample Parasitized RBC Images")

    mixed_examples = pd.concat(
        [
            test_df[test_df["class_name"] == "Uninfected"].sample(4, random_state=7),
            test_df[test_df["class_name"] == "Parasitized"].sample(4, random_state=7),
        ]
    ).sample(frac=1.0, random_state=7)
    mixed_titles = [f"{row.class_name}" for _, row in mixed_examples.iterrows()]
    _make_grid(mixed_examples["filepath"].tolist(), mixed_titles, phase1 / "mixed_variability_grid.png", "Sample Variability: Stain, Texture, Background, and Cell Appearance")

    plt.figure(figsize=(8, 5))
    x = np.arange(3)
    width = 0.35
    slide_counts = [
        split_metadata["unique_slide_counts"]["train"],
        split_metadata["unique_slide_counts"]["val"],
        split_metadata["unique_slide_counts"]["test"],
    ]
    sample_counts = [
        split_audit["sample_counts"]["train"],
        split_audit["sample_counts"]["val"],
        split_audit["sample_counts"]["test"],
    ]
    plt.bar(x - width / 2, sample_counts, width, label="Samples", color="#76B7B2")
    plt.bar(x + width / 2, slide_counts, width, label="Unique Slide Groups", color="#E15759")
    plt.xticks(x, split_names)
    plt.title("Grouped Split Summary")
    plt.legend()
    plt.tight_layout()
    plt.savefig(phase1 / "grouped_split_summary.png", dpi=180)
    plt.close()

    _save_markdown(
        reports_dir / "ppt_notes_data.md",
        [
            "# PPT Notes - Problem And Data",
            "",
            "## class_distribution_chart.png",
            "Caption: The NIH/NLM malaria RBC dataset is nearly perfectly balanced between Uninfected and Parasitized classes.",
            "- This reduces the chance that high accuracy is caused by class imbalance alone.",
            "- It also makes macro F1 and infected recall meaningful summary metrics.",
            "",
            "## split_counts_chart.png",
            "Caption: The grouped split preserves a large training set while keeping separate validation and test sets.",
            "- The split is performed at slide-group level rather than naive cell level.",
            "- This makes the evaluation more defensible against leakage concerns.",
            "",
            "## grouped_split_summary.png",
            "Caption: Sample counts and unique slide-group counts both remain separated across train, validation, and test.",
            "- This is the main defense against related-cell leakage.",
            "- No exact group overlap exists between splits.",
        ],
    )

    # Phase B
    sample_path = mixed_examples.iloc[0]["filepath"]
    original = _load_image(sample_path)
    resized = original.resize((224, 224))
    eval_transform = get_eval_transforms(224)
    eval_tensor = eval_transform(original)
    display_eval = _denormalize_for_display(eval_tensor)
    train_transform = get_train_transforms(224, "standard")
    aug_imgs = []
    for i in range(4):
        tensor = train_transform(original)
        aug_imgs.append(_denormalize_for_display(tensor))

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(original)
    axes[0].set_title("Raw Original")
    axes[1].imshow(resized)
    axes[1].set_title("Resized to 224x224")
    axes[2].imshow(display_eval)
    axes[2].set_title("Human-Viewable Model Input")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(phase2 / "pipeline_view_raw_resize_input.png", dpi=180)
    plt.close()

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for i, ax in enumerate(axes):
        ax.imshow(aug_imgs[i])
        ax.set_title(f"Augmented Variant {i+1}")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(phase2 / "augmentation_variants.png", dpi=180)
    plt.close()

    fig, axes = plt.subplots(1, 6, figsize=(18, 4))
    panels = [np.array(original), np.array(resized), (display_eval * 255).astype(np.uint8)] + [(img * 255).astype(np.uint8) for img in aug_imgs[:3]]
    titles = ["Raw", "Resized", "Model Input", "Aug 1", "Aug 2", "Aug 3"]
    for ax, panel, title in zip(axes, panels, titles):
        ax.imshow(panel)
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(phase2 / "raw_to_input_to_augmentations.png", dpi=180)
    plt.close()

    _save_markdown(
        reports_dir / "ppt_notes_preprocessing.md",
        [
            "# PPT Notes - Preprocessing",
            "",
            "## pipeline_view_raw_resize_input.png",
            "Caption: The inference pipeline uses the raw RBC image, resizes it to 224x224, and applies deterministic validation preprocessing.",
            "- The displayed model-input image is denormalized for human readability.",
            "- Normalization is a model step, not a visual enhancement step.",
            "",
            "## augmentation_variants.png",
            "Caption: Only transformations actually used in the real training pipeline are shown here.",
            "- These augmentations improve robustness to stain variation, orientation, blur, and mild noise.",
            "- No artificial preprocessing steps such as CLAHE or denoising were added because they were not part of the real pipeline.",
        ],
    )

    # Phase C
    fig, ax = plt.subplots(figsize=(14, 3))
    ax.axis("off")
    stages = ["Dataset", "Preprocessing", "Training", "Evaluation", "Grad-CAM", "App Demo"]
    descriptions = [
        "NIH/NLM cell_images\nGrouped split",
        "Resize + normalize\nAugment train only",
        "ResNet18\nWeighted cross-entropy",
        "Confusion matrix\nROC / PR / gap audit",
        "Original | Heatmap | Overlay",
        "Upload image\nPrediction + explanation",
    ]
    xs = np.linspace(0.08, 0.92, len(stages))
    for i, (x, stage, desc) in enumerate(zip(xs, stages, descriptions)):
        ax.text(x, 0.55, f"{stage}\n{desc}", ha="center", va="center", bbox=dict(boxstyle="round,pad=0.5", fc="#F8F9FA", ec="#4E79A7", lw=2))
        if i < len(stages) - 1:
            ax.annotate("", xy=(xs[i + 1] - 0.06, 0.55), xytext=(x + 0.06, 0.55), arrowprops=dict(arrowstyle="->", lw=2, color="#333333"))
    plt.tight_layout()
    plt.savefig(phase3 / "project_pipeline_diagram.png", dpi=180)
    plt.close()

    comparison_rows = [
        ["Baseline CNN", f"{baseline['test_metrics']['accuracy']:.4f}", f"{baseline['test_metrics']['f1_macro']:.4f}", f"{baseline['test_metrics']['infected_recall']:.4f}", "Reference"],
        ["ResNet18 Champion", f"{champion['test_metrics']['accuracy']:.4f}", f"{champion['test_metrics']['f1_macro']:.4f}", f"{champion['test_metrics']['infected_recall']:.4f}", "Final model"],
        ["EfficientNetB0 Smoke", f"{efficientnet['accuracy']:.4f}", f"{efficientnet['f1_macro']:.4f}", f"{efficientnet['infected_recall']:.4f}", "Smoke only"],
    ]
    fig, ax = plt.subplots(figsize=(11, 3))
    ax.axis("off")
    table = ax.table(cellText=comparison_rows, colLabels=["Model", "Test Acc", "Test Macro F1", "Infected Recall", "Note"], loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.6)
    plt.tight_layout()
    plt.savefig(phase3 / "model_comparison_table.png", dpi=180, bbox_inches="tight")
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axis("off")
    summary_lines = [
        "Final Model Summary",
        "",
        "Model: ResNet18",
        "Loss: Weighted Cross-Entropy",
        "Split: Grouped slide-aware split",
        f"Test Accuracy: {champion['test_metrics']['accuracy']:.4f}",
        f"Test Macro F1: {champion['test_metrics']['f1_macro']:.4f}",
        f"Infected Recall: {champion['test_metrics']['infected_recall']:.4f}",
        f"Infected F1: {champion['test_metrics']['infected_f1']:.4f}",
        "",
        "Chosen because it beat the baseline",
        "and remained stable under audits.",
    ]
    ax.text(0.05, 0.95, "\n".join(summary_lines), va="top", ha="left", fontsize=14, bbox=dict(boxstyle="round,pad=0.6", fc="#F8F9FA", ec="#59A14F", lw=2))
    plt.tight_layout()
    plt.savefig(phase3 / "final_model_summary_card.png", dpi=180)
    plt.close()

    _save_markdown(
        reports_dir / "ppt_notes_models.md",
        [
            "# PPT Notes - Models",
            "",
            "## project_pipeline_diagram.png",
            "Caption: High-level workflow from grouped data preparation to deployment-ready prediction and Grad-CAM explanation.",
            "- This shows the project is end-to-end rather than only a training notebook.",
            "- The same final model powers evaluation, Grad-CAM, and the demo app.",
            "",
            "## model_comparison_table.png",
            "Caption: Only actually-run models and real metrics are included.",
            "- ResNet18 is the final champion.",
            "- EfficientNetB0 is shown honestly as a smoke test, not as a final contender.",
        ],
    )

    # Phase D
    history = pd.read_csv(reports_dir / "resnet18_weighted_standard" / "history.csv")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history["epoch"], history["train_loss"], label="Train Loss", linewidth=2)
    ax.plot(history["epoch"], history["val_loss"], label="Validation Loss", linewidth=2)
    ax.set_title("Training and Validation Loss Curves")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    plt.tight_layout()
    plt.savefig(phase4 / "training_loss_curve.png", dpi=180)
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history["epoch"], history["train_f1_macro"], label="Train Macro F1", linewidth=2)
    ax.plot(history["epoch"], history["val_f1_macro"], label="Validation Macro F1", linewidth=2)
    ax.set_title("Train vs Validation Macro F1")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Macro F1")
    ax.legend()
    plt.tight_layout()
    plt.savefig(phase4 / "train_val_metric_curve.png", dpi=180)
    plt.close()

    mapping = {
        figures_dir / "resnet18_weighted_standard" / "test_confusion_matrix.png": phase4 / "confusion_matrix.png",
        figures_dir / "resnet18_weighted_standard" / "test_roc_curve.png": phase4 / "roc_curve.png",
        figures_dir / "resnet18_weighted_standard" / "test_pr_curve.png": phase4 / "precision_recall_curve.png",
        figures_dir / "generalization_gap_bar.png": phase4 / "generalization_gap_plot.png",
        figures_dir / "reproducibility_comparison.png": phase4 / "reproducibility_comparison.png",
        figures_dir / "robustness_comparison.png": phase4 / "robustness_comparison.png",
        figures_dir / "reliability_diagram.png": phase4 / "reliability_diagram.png",
        figures_dir / "confidence_histogram.png": phase4 / "confidence_histogram.png",
        figures_dir / "threshold_sweep.png": phase4 / "threshold_sweep.png",
    }
    for src, dst in mapping.items():
        _copy(src, dst)

    metrics_table = pd.DataFrame(
        [
            ["Train", generalization["splits"]["train"]["accuracy"], generalization["splits"]["train"]["f1_macro"], generalization["splits"]["train"]["infected_recall"], generalization["splits"]["train"]["infected_f1"], generalization["splits"]["train"]["roc_auc"], generalization["splits"]["train"]["pr_auc"]],
            ["Validation", generalization["splits"]["val"]["accuracy"], generalization["splits"]["val"]["f1_macro"], generalization["splits"]["val"]["infected_recall"], generalization["splits"]["val"]["infected_f1"], generalization["splits"]["val"]["roc_auc"], generalization["splits"]["val"]["pr_auc"]],
            ["Test", generalization["splits"]["test"]["accuracy"], generalization["splits"]["test"]["f1_macro"], generalization["splits"]["test"]["infected_recall"], generalization["splits"]["test"]["infected_f1"], generalization["splits"]["test"]["roc_auc"], generalization["splits"]["test"]["pr_auc"]],
            ["Calibration", calibration["ece"], calibration["brier_score"], generalization["gaps"]["train_vs_test_macro_f1_gap"], reproducibility["confirmatory"]["infected_recall"], np.nan, np.nan],
        ],
        columns=["Split_or_Audit", "Accuracy_or_ECE", "MacroF1_or_Brier", "InfectedRecall_or_Gap", "InfectedF1_or_ConfirmRecall", "ROC_AUC", "PR_AUC"],
    )
    metrics_table.to_csv(reports_dir / "ppt_metrics_table.csv", index=False)
    display_metrics_table = metrics_table.copy()
    for column in display_metrics_table.columns[1:]:
        display_metrics_table[column] = display_metrics_table[column].apply(lambda value: "" if value == "" else f"{value:.4f}")
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.axis("off")
    table = ax.table(cellText=display_metrics_table.values, colLabels=display_metrics_table.columns, loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)
    plt.tight_layout()
    plt.savefig(phase4 / "metrics_summary_table.png", dpi=180, bbox_inches="tight")
    plt.close()

    _save_markdown(
        reports_dir / "ppt_notes_results.md",
        [
            "# PPT Notes - Results",
            "",
            "## metrics_summary_table.png",
            "Caption: One-page summary of train, validation, test, calibration, and reproducibility values for the final model.",
            "- This is the safest one-slide number summary for viva.",
            "- Use this table to answer metric-based follow-up questions quickly.",
            "",
            "## generalization_gap_plot.png",
            "Caption: Train, validation, and test metrics stay close, which argues against severe overfitting.",
            "- Train vs test macro F1 gap is only about 0.0082.",
            "- Validation and test are also very close.",
        ],
    )

    # Phase E
    tp = test_preds[(test_preds["true_label"] == 1) & (test_preds["pred_label"] == 1)].sort_values("confidence", ascending=False).head(8)
    tn = test_preds[(test_preds["true_label"] == 0) & (test_preds["pred_label"] == 0)].sort_values("confidence", ascending=False).head(8)
    fp = test_preds[(test_preds["true_label"] == 0) & (test_preds["pred_label"] == 1)].sort_values("confidence", ascending=False).head(8)
    fn = test_preds[(test_preds["true_label"] == 1) & (test_preds["pred_label"] == 0)].sort_values("confidence", ascending=False).head(8)
    hard_cases = test_preds.sort_values("confidence", ascending=True).head(8)
    sample_preds = test_preds.sample(8, random_state=42)

    def gallery(df: pd.DataFrame, path: Path, title: str):
        titles = [f"T:{r.true_class}\nP:{r.pred_class}\nC:{r.confidence:.3f}" for _, r in df.iterrows()]
        _make_grid(df["filepath"].tolist(), titles, path, title)

    gallery(tp, phase5 / "true_positive_gallery.png", "True Positive Examples")
    gallery(tn, phase5 / "true_negative_gallery.png", "True Negative Examples")
    gallery(fp, phase5 / "false_positive_gallery.png", "False Positive Examples")
    gallery(fn, phase5 / "false_negative_gallery.png", "False Negative Examples")
    gallery(hard_cases, phase5 / "hard_cases_gallery.png", "Hard Cases / Lower-Confidence Cases")
    gallery(sample_preds, phase5 / "sample_predictions_gallery.png", "Sample Predictions with Confidence Scores")

    _save_markdown(
        reports_dir / "error_analysis_ppt_notes.md",
        [
            "# PPT Notes - Error Analysis",
            "",
            "## true_positive_gallery.png",
            "Caption: High-confidence correctly identified infected cells.",
            "- Shows the model can strongly recognize parasite-positive patterns.",
            "",
            "## false_negative_gallery.png",
            "Caption: Missed infected cells highlight the most clinically important failure mode.",
            "- These are useful to discuss limitations honestly.",
            "",
            "## hard_cases_gallery.png",
            "Caption: Lower-confidence examples show the boundary of model certainty.",
            "- This helps show the model is not blindly overconfident on every input.",
        ],
    )

    # Phase F
    grad_root = cfg.gradcam_dir / "resnet18_weighted_standard"
    explain_rows = [
        ("Best True Positive", grad_root / "true_positive" / "sample_01"),
        ("Best True Negative", grad_root / "true_negative" / "sample_01"),
        ("Failure Case 1", grad_root / "false_positive" / "sample_01"),
        ("Failure Case 2", grad_root / "false_negative" / "sample_01"),
    ]
    for label, folder in explain_rows:
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        for ax, name in zip(axes, ["original.png", "heatmap.png", "overlay.png"]):
            ax.imshow(_load_image(folder / name))
            ax.set_title(name.replace(".png", "").title())
            ax.axis("off")
        plt.tight_layout()
        safe_name = label.lower().replace(" ", "_")
        plt.savefig(phase6 / f"{safe_name}_panel.png", dpi=180)
        plt.close()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.axis("off")
    ax.text(
        0.05,
        0.95,
        "\n".join(
            [
                "What is Grad-CAM?",
                "",
                "Grad-CAM highlights image regions that contributed",
                "most strongly to the model's final prediction.",
                "",
                "Why we used it:",
                "- qualitative check on model attention",
                "- helps discuss success and failure cases",
                "- supports medical-image explainability discussion",
                "",
                "Important note:",
                "Grad-CAM is qualitative support, not proof.",
            ]
        ),
        va="top",
        ha="left",
        fontsize=14,
        bbox=dict(boxstyle="round,pad=0.6", fc="#F8F9FA", ec="#4E79A7", lw=2),
    )
    plt.tight_layout()
    plt.savefig(phase6 / "gradcam_explainer_panel.png", dpi=180)
    plt.close()

    _save_markdown(
        reports_dir / "gradcam_ppt_notes.md",
        [
            "# PPT Notes - Explainability",
            "",
            "## best_true_positive_panel.png",
            "Caption: In a strong infected prediction, the model's attention is visualized as a heatmap and overlay.",
            "- Use this to explain what Grad-CAM means in one sentence.",
            "",
            "## failure_case_1_panel.png",
            "Caption: Failure-case Grad-CAM helps discuss where the model may be distracted or uncertain.",
            "- Important for honest discussion: explainability supports analysis but does not guarantee correctness.",
        ],
    )

    # Phase G/H
    figure_index = []
    captions = []
    talking = []
    cheat = []

    assets = sorted(ppt_root.rglob("*.png"))
    for asset in assets:
        figure_index.append(f"- `{asset.relative_to(cfg.project_root)}`")

    captions.extend(
        [
            "# PPT Captions",
            "",
            "- `class_distribution_chart.png`: The NIH/NLM RBC dataset is balanced across infected and uninfected classes.",
            "- `grouped_split_summary.png`: Grouped splitting preserves separate slide groups across train, validation, and test.",
            "- `training_loss_curve.png`: Training and validation loss decrease together without evidence of validation collapse.",
            "- `confusion_matrix.png`: The final ResNet18 model performs strongly on both classes with balanced errors.",
            "- `reproducibility_comparison.png`: A confirmatory rerun stayed in the same performance ballpark as the champion run.",
            "- `best_true_positive_panel.png`: Grad-CAM provides qualitative support for where the model focuses during prediction.",
        ]
    )

    cheat.extend(
        [
            "# PPT Numbers Cheat Sheet",
            "",
            f"- Final model: `ResNet18 weighted cross-entropy champion`",
            f"- Test accuracy: `{champion['test_metrics']['accuracy']:.4f}`",
            f"- Test macro F1: `{champion['test_metrics']['f1_macro']:.4f}`",
            f"- Infected recall: `{champion['test_metrics']['infected_recall']:.4f}`",
            f"- Infected F1: `{champion['test_metrics']['infected_f1']:.4f}`",
            f"- Train accuracy: `{generalization['splits']['train']['accuracy']:.4f}`",
            f"- Validation accuracy: `{generalization['splits']['val']['accuracy']:.4f}`",
            f"- Train-test macro F1 gap: `{generalization['gaps']['train_vs_test_macro_f1_gap']:.4f}`",
            f"- Confirmatory rerun test macro F1: `{reproducibility['confirmatory']['f1_macro']:.4f}`",
            f"- Confirmatory rerun infected recall: `{reproducibility['confirmatory']['infected_recall']:.4f}`",
            f"- ECE: `{calibration['ece']:.4f}`",
            f"- Brier score: `{calibration['brier_score']:.4f}`",
            f"- Best threshold by infected F1: `{threshold['best_threshold_by_infected_f1']:.2f}`",
            f"- Default 0.5 threshold appropriate: `{threshold['default_threshold_appropriate']}`",
            f"- Plateau refinement rejected because test macro F1 dropped from `{champion['test_metrics']['f1_macro']:.4f}` to `0.9729` and infected recall dropped from `{champion['test_metrics']['infected_recall']:.4f}` to `0.9736`.",
        ]
    )

    talking.extend(
        [
            "# PPT Talking Points",
            "",
            "## grouped_split_summary.png",
            "- This figure shows why the evaluation is defensible.",
            "- I used grouped splitting so related cells from the same slide do not leak across splits.",
            "- That makes the 97% result more believable than a naive random split.",
            "",
            "## metrics_summary_table.png",
            "- This is the one-slide summary of the entire model story.",
            "- Train, validation, and test are all strong and closely aligned.",
            "- The train-test gap is small, so there is no strong overfitting signal.",
            "",
            "## reproducibility_comparison.png",
            "- I reran the same setup with a different seed to check stability.",
            "- The second run stayed in the same ballpark, so the result is not a one-off fluke.",
            "",
            "## robustness_comparison.png",
            "- I also tested mild brightness, contrast, noise, blur, and rotation perturbations.",
            "- The model remained strong, which supports practical robustness.",
            "",
            "## best_true_positive_panel.png",
            "- Grad-CAM is used as qualitative support, not as proof.",
            "- It helps show that the model often focuses on the cell region rather than arbitrary background.",
        ]
    )

    recommended = [
        ("outputs/ppt_pack/01_problem_and_data/grouped_split_summary.png", 3, "Best defensibility figure for leakage prevention.", "Explain grouped splitting and why it makes accuracy believable."),
        ("outputs/ppt_pack/02_preprocessing/raw_to_input_to_augmentations.png", 4, "Shows the real pipeline from raw image to model-ready and augmented inputs.", "Say that all displayed steps were actually used in the project."),
        ("outputs/ppt_pack/03_models/project_pipeline_diagram.png", 5, "Gives the audience the end-to-end system view quickly.", "Use this to frame the project before metrics."),
        ("outputs/ppt_pack/03_models/model_comparison_table.png", 6, "Compact comparison using only actually-run models.", "Point out that ResNet18 clearly beat the baseline."),
        ("outputs/ppt_pack/04_results/training_loss_curve.png", 7, "Shows the training process was stable.", "Mention that validation did not collapse."),
        ("outputs/ppt_pack/04_results/confusion_matrix.png", 8, "Best single evaluation figure for the final model.", "Explain that both classes are handled well."),
        ("outputs/ppt_pack/04_results/metrics_summary_table.png", 8, "Quick metric reference for train/val/test.", "Use for exact numbers and gap discussion."),
        ("outputs/ppt_pack/04_results/generalization_gap_plot.png", 9, "Direct anti-overfitting figure.", "Show that train, validation, and test stay close."),
        ("outputs/ppt_pack/04_results/reproducibility_comparison.png", 10, "Supports result stability.", "Mention the confirmatory rerun stayed in the same ballpark."),
        ("outputs/ppt_pack/04_results/robustness_comparison.png", 10, "Supports generalization under mild corruptions.", "Mention contrast and rotation were the slightly harder perturbations."),
        ("outputs/ppt_pack/05_error_analysis/false_negative_gallery.png", 11, "Strong limitation/ethics slide asset.", "Discuss clinically important misses honestly."),
        ("outputs/ppt_pack/06_explainability/best_true_positive_panel.png", 12, "Best Grad-CAM example for explainability.", "Say Grad-CAM is qualitative support, not proof."),
    ]

    _save_markdown(reports_dir / "PPT_FIGURE_INDEX.md", ["# PPT Figure Index", ""] + figure_index)
    _save_markdown(reports_dir / "PPT_CAPTIONS.md", captions)
    _save_markdown(reports_dir / "PPT_NUMBERS_CHEATSHEET.md", cheat)
    _save_markdown(reports_dir / "PPT_TALKING_POINTS.md", talking)
    _save_markdown(
        cfg.project_root / "FINAL_PPT_RECOMMENDED_ASSETS.md",
        ["# Final PPT Recommended Assets", ""]
        + [
            f"{i}. `{path}`\nSlide: `{slide}`\nWhy: {why}\nWhat to say: {say}\n"
            for i, (path, slide, why, say) in enumerate(recommended, start=1)
        ],
    )
