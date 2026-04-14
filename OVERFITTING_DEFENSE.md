# Overfitting Defense

## If Asked: "Isn't 97% Too High?"

Suggested answer:

"The accuracy is believable because I did not use a simple random split of individual cells. I used a grouped slide-aware split, so related cells from the same smear image were prevented from leaking across train, validation, and test. I also checked exact filepath overlap, group overlap, and exact duplicate image hashes. Then I compared train, validation, and test performance directly, and the train-to-test macro F1 gap was only about 0.008. I also ran a confirmatory rerun with a different seed, and it achieved nearly the same test performance. So the result looks strong, but it is supported by leakage checks, held-out testing, and reproducibility rather than just one high number." 

## Anti-Overfitting Measures Used

- grouped slide-aware split
- held-out validation and test sets
- transfer learning instead of training a huge model from scratch
- augmentation for noise and variability
- weighted cross-entropy
- early stopping and checkpoint selection
- train/val/test gap audit
- confirmatory rerun with different seed

## Evidence Against Memorization

- no slide overlap across splits
- no filepath overlap across splits
- no exact duplicate image hashes in the canonical dataset root
- train accuracy and test accuracy are close enough to each other
- validation and test metrics are also close to each other
- confirmatory rerun remained stable

## What The Gaps Actually Look Like

- Train accuracy: `0.9824`
- Validation accuracy: `0.9723`
- Test accuracy: `0.9742`
- Train macro F1: `0.9824`
- Test macro F1: `0.9742`

These are not identical, but the gap is small and academically acceptable.

## What Still Needs Honesty

- This is still a single public-dataset project.
- The model is not clinically validated.
- Grad-CAM helps interpretability but does not prove medical correctness.
- Near-duplicate perceptual-hash collisions exist among visually similar cells, which is expected in RBC datasets, but exact duplicates were not found.
