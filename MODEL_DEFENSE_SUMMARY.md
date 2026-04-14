# Model Defense Summary

## Final Model

- Final model: `ResNet18`
- Training setup: weighted cross-entropy, grouped slide-aware split, transfer learning
- Primary dataset: NIH/NLM malaria `cell_images`

## Why The Accuracy Is Believable

- The split is not a naive random cell split. It is a grouped split based on `slide_id`, so related cells from the same smear image do not cross train, validation, and test.
- Exact overlap across file paths is `0` between splits.
- Exact overlap across slide groups is `0` between splits.
- Exact duplicate image hashes across the canonical dataset root are `0`.
- The model was evaluated on a held-out test set and not just on training data.

## Generalization Evidence

Train / validation / test metrics for the champion checkpoint:

- Train accuracy: `0.9824`
- Validation accuracy: `0.9723`
- Test accuracy: `0.9742`
- Train macro F1: `0.9824`
- Validation macro F1: `0.9723`
- Test macro F1: `0.9742`

Key gap:

- Train vs test macro F1 gap: about `0.0082`

This gap is small and does not suggest severe overfitting.

## Reproducibility Evidence

A confirmatory rerun with a different seed was completed:

- Original test macro F1: `0.9742`
- Confirmatory test macro F1: `0.9737`
- Original infected recall: `0.9752`
- Confirmatory infected recall: `0.9812`

The rerun stayed in the same performance ballpark, which supports stability.

## Robustness Evidence

The final model was tested under mild realistic perturbations:

- brightness shift
- contrast shift
- gaussian noise
- gaussian blur
- small rotation

Performance remained strong across all of them, with macro F1 staying around `0.9737` to `0.9742`.

## Calibration Evidence

- Expected Calibration Error (ECE): `0.0225`
- Brier score: `0.0211`

These values support that confidence scores are reasonably calibrated for an academic project.

## Explainability Evidence

Grad-CAM was generated for:

- true positive
- true negative
- false positive
- false negative

This provides qualitative support that the model often focuses on the cell region rather than arbitrary image areas, although Grad-CAM is supportive evidence and not proof.

## Final Position

The current evidence supports keeping `ResNet18` as the final model. There is no strong audit evidence that the reported accuracy is just memorization or leakage.
