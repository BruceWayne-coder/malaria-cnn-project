# Presentation Draft

## Slide 1 - Title

- Project title
- Your name, course, guide details
- One-line objective: explainable CNN-based malaria detection from RBC images

Figure:

- use one RBC image and one Grad-CAM overlay side by side

## Slide 2 - Problem Motivation

- malaria diagnosis is important and time-sensitive
- manual microscopy is expert-dependent
- AI can support screening and consistency

Talking points:

- emphasize decision-support, not replacement of doctors

## Slide 3 - Dataset And Challenge

- NIH/NLM `cell_images` dataset
- `27,558` RBC images
- classes are balanced
- key challenge: noise, variability, leakage risk, need for interpretability

Figure:

- `outputs/figures/class_distribution.png`
- mention grouped slide-aware split

## Slide 4 - Data Pipeline

- canonical dataset root
- grouped split using slide ID
- no overlap across train/val/test
- training augmentation vs deterministic inference preprocessing

Figure:

- `outputs/figures/sample_grid.png`

## Slide 5 - Model Design

- Baseline CNN
- ResNet18 transfer learning
- EfficientNetB0 bounded smoke challenge
- why transfer learning is better for this problem

Talking points:

- pretrained features help on limited medical-image datasets

## Slide 6 - Training Strategy

- AdamW
- weighted cross-entropy
- mixed precision on GPU
- early stopping
- cosine scheduler
- checkpointing and reproducibility

Talking points:

- mention seed `42`
- mention Windows-safe data loading fix

## Slide 7 - Model Comparison

- baseline vs ResNet18 vs EfficientNet smoke
- explain why ResNet18 remains champion

Figure:

- summarize from `outputs/reports/model_comparison.csv`

Key numbers to show:

- Baseline test F1: `0.9506`
- ResNet18 test F1: `0.9742`
- ResNet18 infected recall: `0.9752`

## Slide 8 - Final Results

- test accuracy `0.9742`
- macro F1 `0.9742`
- infected recall `0.9752`
- ROC-AUC `0.9964`
- PR-AUC `0.9967`

Figures:

- `outputs/figures/resnet18_weighted_standard/test_confusion_matrix.png`
- `outputs/figures/resnet18_weighted_standard/test_roc_curve.png`
- `outputs/figures/resnet18_weighted_standard/test_pr_curve.png`

## Slide 9 - Error Analysis

- show correct and incorrect predictions
- discuss likely reasons for mistakes

Figures:

- `outputs/figures/resnet18_weighted_standard/correct_predictions.png`
- `outputs/figures/resnet18_weighted_standard/misclassified_predictions.png`

Talking points:

- stain variation
- blur/noise
- ambiguous texture

## Slide 10 - Explainability With Grad-CAM

- why Grad-CAM was added
- how it helps experts inspect model attention
- show TP/TN/FP/FN galleries

Figures:

- `outputs/gradcam/resnet18_weighted_standard/true_positive_gallery.png`
- `outputs/gradcam/resnet18_weighted_standard/false_negative_gallery.png`

Talking points:

- correct cases often focus on central cell body
- failure cases sometimes show diffuse or background attention

## Slide 11 - Streamlit Demo

- image upload
- prediction
- confidence
- class probabilities
- Grad-CAM overlay
- disclaimer

Figures:

- `outputs/figures/app_demo/app_demo_overview.png`
- `outputs/figures/app_demo/app_demo_prediction.png`
- `outputs/figures/app_demo/app_demo_gradcam.png`

## Slide 12 - Conclusion And Viva Close

- final champion model: ResNet18
- grouped split and explainability improved trust
- app makes project demo-ready
- future work: bounded EfficientNet full run, external validation, slide-level extension

## Viva Talking Points

- why grouped splitting is better than random splitting
- why infected recall matters
- why ResNet18 was kept over EfficientNet smoke result
- why Grad-CAM is useful but not perfect
