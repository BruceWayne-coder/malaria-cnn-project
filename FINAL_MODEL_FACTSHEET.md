# Final Model Factsheet

## Identity

- Model name: `resnet18_weighted_standard`
- Backbone: `ResNet18`
- Loss: weighted cross-entropy
- Seed of original champion run: `42`
- Confirmatory seed: `123`
- Dataset: NIH/NLM malaria `cell_images`
- Split policy: grouped slide-aware split

## Final Champion Metrics

- Test accuracy: `0.9742`
- Test macro F1: `0.9742`
- Infected precision: `0.9732`
- Infected recall: `0.9752`
- Infected F1: `0.9742`
- ROC-AUC: `0.9964`
- PR-AUC: `0.9967`

## Confirmatory Rerun Metrics

- Test accuracy: `0.9737`
- Test macro F1: `0.9737`
- Infected precision: `0.9665`
- Infected recall: `0.9812`
- Infected F1: `0.9738`

## Robustness Snapshot

Macro F1 under perturbations:

- clean: `0.9742`
- brightness shift: `0.9739`
- contrast shift: `0.9737`
- gaussian noise: `0.9739`
- gaussian blur: `0.9742`
- small rotation: `0.9737`

## Calibration Snapshot

- ECE: `0.0225`
- Brier score: `0.0211`

## Deployment Note

- Works with single-image inference
- Works with Grad-CAM
- Works in Streamlit demo mode

## Final Recommendation

Keep `ResNet18` as the final submission model. It is accurate, stable, explainable, and now backed by leakage, generalization, calibration, robustness, and reproducibility evidence.
