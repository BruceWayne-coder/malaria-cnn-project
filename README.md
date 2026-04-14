# Explainable CNN-Based Malaria Detection from Red Blood Cell Images

This repository contains our undergraduate project on malaria cell classification from red blood cell images. The system combines CNN-based image classification, transfer learning, evaluation utilities, Grad-CAM explainability, and a small Streamlit demo.

## Project Overview

Project goal:

- build a malaria cell classifier that is accurate, interpretable, reproducible, and practical to present in class

What is included in the repo:

- grouped leakage-aware dataset splitting
- baseline CNN
- ResNet18 transfer learning
- EfficientNetB0 bounded challenge setup
- evaluation metrics and plots
- Grad-CAM galleries
- single-image inference pipeline
- Streamlit demo app
- report, PPT, and viva drafts

## Dataset Used

Primary dataset locked for core experiments:

- NIH/NLM malaria `cell_images`
- Classes: `Parasitized` and `Uninfected`
- Total images: `27,558`

Dataset policy:

- this remains the main dataset for all core training and evaluation
- any future secondary dataset may only be used for optional external validation

Dataset path used in this workspace:

- `e:\ai\archive\cell_images`

## Why This Split Is Stronger Than Average Student Work

Instead of a simple random cell-level split, the project uses a **grouped slide-aware split** derived from the filename pattern. This helps reduce leakage from related cells coming from the same smear image.

Saved evidence:

- [dataset_summary.json](e:/ai/malaria-cnn-project/outputs/reports/dataset_summary.json)
- [split_metadata.json](e:/ai/malaria-cnn-project/outputs/reports/split_metadata.json)

## Repository Structure

```text
malaria-cnn-project/
  configs/
    experiments/
  data/
    raw/
    processed/
    external/
  docs/
  notebooks/
  outputs/
    figures/
    gradcam/
    models/
    predictions/
    reports/
  src/
    app/
    data/
    evaluation/
    explainability/
    inference/
    models/
    training/
    utils/
  README.md
  requirements.txt
  PROJECT_LOG.md
  ASSUMPTIONS.md
  NEXT_STEPS.md
  run_train.py
  run_eval.py
  run_gradcam.py
  run_predict.py
  run_reproduce.py
  run_quality_checks.py
  app.py
```

## Current Best Model

Champion model:

- `ResNet18`
- transfer learning
- weighted cross-entropy
- grouped slide-aware split

Canonical test metrics:

- Accuracy: `0.9742`
- Macro F1: `0.9742`
- Infected recall: `0.9752`
- Infected F1: `0.9742`
- ROC-AUC: `0.9964`
- PR-AUC: `0.9967`

Useful files:

- [best_model_card.md](e:/ai/malaria-cnn-project/outputs/reports/best_model_card.md)
- [best_model_metadata.json](e:/ai/malaria-cnn-project/outputs/reports/best_model_metadata.json)
- [model_comparison.csv](e:/ai/malaria-cnn-project/outputs/reports/model_comparison.csv)

## Model Comparison Summary

Baseline CNN:

- Test macro F1: `0.9506`
- Good reference model, lightweight and easy to explain

ResNet18:

- Test macro F1: `0.9742`
- Best real-performing model so far

EfficientNetB0:

- only smoke-tested so far
- not promoted because it has not beaten ResNet18 fairly on a full run

## Environment Setup

### Working setup used in this workspace

This machine had a broken standard `pip` setup, so the working environment here was created with `uv`.

```powershell
cd e:\ai
python -c "import urllib.request, pathlib; pathlib.Path('uv.zip').write_bytes(urllib.request.urlopen('https://github.com/astral-sh/uv/releases/download/0.11.6/uv-x86_64-pc-windows-msvc.zip').read())"
Expand-Archive -Path e:\ai\uv.zip -DestinationPath e:\ai\uv-bin -Force
$env:UV_CACHE_DIR='e:\ai\uv-cache'
e:\ai\uv-bin\uv.exe venv e:\ai\malaria-cnn-project\.venv --python 3.14 --clear
e:\ai\uv-bin\uv.exe pip install --python e:\ai\malaria-cnn-project\.venv\Scripts\python.exe -r e:\ai\malaria-cnn-project\requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

### Simpler generic setup

```powershell
cd e:\ai\malaria-cnn-project
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Exact Commands

### 1. Prepare dataset and reports

```powershell
e:\ai\malaria-cnn-project\.venv\Scripts\python.exe e:\ai\malaria-cnn-project\run_reproduce.py --source-dir e:\ai\archive\cell_images --analyze
```

### 2. Run the baseline training

```powershell
e:\ai\malaria-cnn-project\.venv\Scripts\python.exe e:\ai\malaria-cnn-project\run_train.py --config e:\ai\malaria-cnn-project\configs\experiments\baseline_cnn.json --source-dir e:\ai\archive\cell_images
```

### 3. Evaluate the champion ResNet18 checkpoint

```powershell
e:\ai\malaria-cnn-project\.venv\Scripts\python.exe e:\ai\malaria-cnn-project\run_eval.py --checkpoint e:\ai\malaria-cnn-project\outputs\models\resnet18_weighted_standard\best_model.pt --config e:\ai\malaria-cnn-project\configs\experiments\resnet18_weighted.json --split test --source-dir e:\ai\archive\cell_images
```

### 4. Generate Grad-CAM for one image

```powershell
e:\ai\malaria-cnn-project\.venv\Scripts\python.exe e:\ai\malaria-cnn-project\run_gradcam.py --image E:\path\to\cell_image.png
```

### 5. Generate Grad-CAM galleries from test predictions

```powershell
e:\ai\malaria-cnn-project\.venv\Scripts\python.exe e:\ai\malaria-cnn-project\run_gradcam.py --generate-gallery --predictions-csv e:\ai\malaria-cnn-project\outputs\predictions\resnet18_weighted_standard\test_predictions_eval.csv
```

### 6. Predict one image

```powershell
e:\ai\malaria-cnn-project\.venv\Scripts\python.exe e:\ai\malaria-cnn-project\run_predict.py --image E:\path\to\cell_image.png
```

### 7. Run a small batch sanity prediction

```powershell
e:\ai\malaria-cnn-project\.venv\Scripts\python.exe e:\ai\malaria-cnn-project\run_predict.py --csv e:\ai\malaria-cnn-project\data\processed\test.csv --limit 8
```

### 8. Launch Streamlit app

```powershell
cd e:\ai\malaria-cnn-project
e:\ai\malaria-cnn-project\.venv\Scripts\python.exe -m streamlit run app.py
```

### 9. Run reliability checks

```powershell
e:\ai\malaria-cnn-project\.venv\Scripts\python.exe e:\ai\malaria-cnn-project\run_quality_checks.py
```

### 10. Export preprocessing examples for PPT or viva

```powershell
e:\ai\malaria-cnn-project\.venv\Scripts\python.exe e:\ai\malaria-cnn-project\run_export_preprocessing_examples.py --sample-count 12
```

## Safe Short Runs For Your Laptop

If you want only bounded checks:

```powershell
e:\ai\malaria-cnn-project\.venv\Scripts\python.exe e:\ai\malaria-cnn-project\run_train.py --config e:\ai\malaria-cnn-project\configs\experiments\resnet18_smoke.json --source-dir e:\ai\archive\cell_images
e:\ai\malaria-cnn-project\.venv\Scripts\python.exe e:\ai\malaria-cnn-project\run_train.py --config e:\ai\malaria-cnn-project\configs\experiments\efficientnet_b0_smoke.json --source-dir e:\ai\archive\cell_images
```

## Sample Outputs

Evaluation:

- [test_confusion_matrix.png](e:/ai/malaria-cnn-project/outputs/figures/resnet18_weighted_standard/test_confusion_matrix.png)
- [test_roc_curve.png](e:/ai/malaria-cnn-project/outputs/figures/resnet18_weighted_standard/test_roc_curve.png)
- [test_pr_curve.png](e:/ai/malaria-cnn-project/outputs/figures/resnet18_weighted_standard/test_pr_curve.png)
- [correct_predictions.png](e:/ai/malaria-cnn-project/outputs/figures/resnet18_weighted_standard/correct_predictions.png)
- [misclassified_predictions.png](e:/ai/malaria-cnn-project/outputs/figures/resnet18_weighted_standard/misclassified_predictions.png)

Grad-CAM:

- [gradcam_summary.md](e:/ai/malaria-cnn-project/outputs/reports/gradcam_summary.md)
- [true_positive_gallery.png](e:/ai/malaria-cnn-project/outputs/gradcam/resnet18_weighted_standard/true_positive_gallery.png)
- [false_negative_gallery.png](e:/ai/malaria-cnn-project/outputs/gradcam/resnet18_weighted_standard/false_negative_gallery.png)

App demo assets:

- [app_demo_overview.png](e:/ai/malaria-cnn-project/outputs/figures/app_demo/app_demo_overview.png)
- [app_demo_prediction.png](e:/ai/malaria-cnn-project/outputs/figures/app_demo/app_demo_prediction.png)
- [app_demo_gradcam.png](e:/ai/malaria-cnn-project/outputs/figures/app_demo/app_demo_gradcam.png)

## Reliability And Engineering Notes

- grouped leakage-aware split
- raw images are preserved; image transforms are applied in memory during training and inference
- checkpoint existence validation
- deterministic inference preprocessing
- CPU/GPU fallback
- champion model metadata saved
- best model card saved
- end-to-end smoke checks completed

## Limitations

- trained on a single public dataset
- cropped RBC images only, not full-slide workflow
- Grad-CAM helps interpretation but is not proof of correctness
- EfficientNetB0 has not yet been fairly compared in a full final run

## Preprocessing In One Paragraph

The dataset preparation step creates grouped train/validation/test CSV files and saves metadata, but it does not create a second permanently preprocessed image dataset. During training, images are loaded from the original NIH/NLM folders and transformed on the fly using resize, augmentation, tensor conversion, and normalization. During validation, test, and app inference, the same original images are loaded and passed through a deterministic resize-plus-normalization pipeline.

## Future Work

- one bounded full EfficientNetB0 comparison if time allows
- optional external validation on a secondary dataset
- richer error analysis and Grad-CAM interpretation
- slide-level aggregation

## Disclaimer

For academic demonstration only. Not a substitute for professional medical diagnosis.
