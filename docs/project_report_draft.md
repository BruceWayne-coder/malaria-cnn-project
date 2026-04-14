# Project Report Draft

## Title

Explainable CNN-Based Malaria Detection from Red Blood Cell Images

## 1. Problem Statement

Malaria diagnosis from microscopic blood-smear images is time-sensitive and visually demanding. This project builds an explainable convolutional neural network system that classifies cropped red blood cell images as `Parasitized` or `Uninfected`. The goal is not to replace a medical expert, but to create a decision-support prototype that is accurate, interpretable, and easy to demonstrate in an undergraduate AI/ML project.

## 2. Dataset Used

The project is locked to the NIH/NLM malaria `cell_images` dataset as the primary dataset for all core experiments.

- Total images: `27,558`
- Classes:
  - `Parasitized`: `13,779`
  - `Uninfected`: `13,779`
- Dataset root used in this workspace: `e:\ai\archive\cell_images`

Why this dataset was selected:

- it is one of the most standard binary malaria RBC datasets
- labels are already available
- it is large enough for CNNs and transfer learning
- it is practical for an undergraduate submission

## 3. Data Preparation And Leakage Control

Instead of using a naive random split at cell level, this project uses a **grouped slide-aware split**. The `slide_id` is parsed from filenames so related cells from the same smear image do not leak across train, validation, and test sets.

Split summary:

- Train: `19,674`
- Validation: `3,936`
- Test: `3,948`

Leakage checks from `split_metadata.json`:

- train vs val slide overlap: `0`
- train vs test slide overlap: `0`
- val vs test slide overlap: `0`
- filepath overlap across splits: `0`

This makes the evaluation more trustworthy than a typical student random split.

## 4. Preprocessing And Augmentation

The project uses a mixed preprocessing pipeline. The dataset preparation step writes split CSV files and metadata, while the image-level transforms are applied when the dataloader reads each sample. This keeps the raw dataset intact and avoids storing a second augmented copy of every image.

Training-time transforms were chosen to be medically reasonable while still improving robustness:

- resize to `224 x 224`
- random horizontal flip
- random vertical flip
- small random rotation
- mild brightness and contrast jitter
- mild Gaussian blur
- mild Gaussian noise
- ImageNet normalization

Validation and test preprocessing are deterministic:

- resize to `224 x 224`
- tensor conversion
- ImageNet normalization

Why these steps were used:

- microscope images vary in orientation
- staining and lighting vary between samples
- some cells are slightly blurred or noisy
- deterministic validation/test transforms make evaluation fair and reproducible

## 5. Model Architecture Choices

Three model tracks were prepared:

1. Baseline CNN  
   A small custom CNN used as a simple reference model.

2. ResNet18 Transfer Learning  
   A pretrained ResNet18 backbone with a custom classification head. This became the best-performing and most stable model.

3. EfficientNetB0 Transfer Learning  
   Added as a bounded challenge model. Only a smoke run was completed in this phase, so it was not promoted.

## 6. Training Setup

The training pipeline includes:

- PyTorch-based modular trainer
- AdamW optimizer
- weight decay `1e-4`
- mixed precision on GPU
- cosine learning rate scheduling
- early stopping
- checkpoint saving each epoch
- best model saving
- CSV and JSON logging
- grouped split reproducibility using seed `42`

Imbalance handling options implemented:

- class-weighted cross-entropy
- focal loss
- weighted sampler support

The best model used:

- backbone: `ResNet18`
- loss: weighted cross-entropy
- augmentation: standard
- grouped split: yes

## 7. Real Experimental Results

### 7.1 Baseline CNN

Test metrics:

- Accuracy: `0.9506`
- Macro F1: `0.9506`
- Infected recall: `0.9473`
- Infected F1: `0.9504`
- ROC-AUC: `0.9842`

### 7.2 ResNet18 Transfer Learning

Final champion model metrics:

- Accuracy: `0.9742`
- Macro F1: `0.9742`
- Infected precision: `0.9732`
- Infected recall: `0.9752`
- Infected F1: `0.9742`
- ROC-AUC: `0.9964`
- PR-AUC: `0.9967`

Validation metrics:

- Accuracy: `0.9723`
- Macro F1: `0.9723`

### 7.3 EfficientNetB0 Smoke Challenge

This was only a bounded 1-epoch smoke run and should not be treated as a fair final comparison.

Full-test evaluation of the smoke checkpoint:

- Accuracy: `0.8622`
- Macro F1: `0.8611`
- Infected recall: `0.7723`
- Infected F1: `0.8485`

## 8. Confusion Matrix Discussion

For the final ResNet18 model, the test confusion matrix was:

- True Uninfected predicted Uninfected: `1923`
- True Uninfected predicted Parasitized: `53`
- True Parasitized predicted Uninfected: `49`
- True Parasitized predicted Parasitized: `1923`

This near-symmetric confusion matrix shows that the model performs strongly on both classes. Most importantly, infected recall is high (`0.9752`), which is valuable because missing infected cells is more serious than a small number of false alarms.

## 9. Error Analysis

Misclassified image galleries were generated and saved. Typical causes of failure appear to be:

- stain variation
- ambiguous intracellular texture
- slight blur or noise
- background distraction near cell boundaries

Although errors remain, the number is relatively small compared with the full test set.

## 10. Grad-CAM Interpretability

Grad-CAM was implemented on the final convolutional stage of the ResNet18 model and generated for:

- single uploaded image
- curated test-set examples
- true positives
- true negatives
- false positives
- false negatives

Saved outputs include:

- original image
- heatmap
- overlay
- prediction details
- interpretation notes

Key observation:

- many correct predictions focus on the central cell body, which is a medically sensible region
- some failures show diffuse attention or attention spilling into background regions
- this supports the project’s explainability objective and gives a useful story for viva

See:

- `outputs/gradcam/`
- `outputs/reports/gradcam_summary.md`

## 11. Deployment And Demo

A Streamlit app was built to provide:

- image upload
- image preview
- predicted class
- confidence score
- class probabilities
- Grad-CAM overlay
- model information
- simple explanation of how the system works
- academic-use disclaimer

Three demo-ready app images were generated in:

- `outputs/figures/app_demo/`

## 12. Reliability Checks

The project includes additional engineering checks:

- checkpoint existence validation
- model metadata saving
- best model card generation
- CPU/GPU fallback support
- deterministic inference preprocessing
- small batch sanity test
- end-to-end smoke test from image input to Grad-CAM output

Generated files:

- `outputs/reports/best_model_card.md`
- `outputs/reports/best_model_metadata.json`
- `outputs/reports/quality_check_summary.json`

## 13. Limitations And Ethics

Limitations:

- the project uses cropped RBC images rather than full clinical workflow images
- the model is trained on one public dataset only
- explainability is supportive, not proof of correctness
- some Grad-CAM cases remain diffuse

Ethics note:

This system must not be used as a standalone medical diagnosis tool. It is an academic demonstration and decision-support prototype only.

## 14. Conclusion

The project successfully delivers a strong, explainable malaria classification system with real engineering quality. The final ResNet18 transfer learning model clearly outperformed the baseline CNN and achieved high test accuracy and macro F1 while maintaining strong infected recall. Combined with grouped leakage-aware splitting, Grad-CAM interpretability, and a deployment-ready demo app, the project is suitable for a high-quality undergraduate submission.

## 15. Future Improvements

- run one full bounded EfficientNetB0 comparison if time allows
- add external validation on a secondary dataset without changing the main training source
- improve failure-case interpretability notes with richer image morphology analysis
- extend from cropped cells to slide-level aggregation
