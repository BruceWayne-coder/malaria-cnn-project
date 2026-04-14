# Project Log

## 2026-04-13 to 2026-04-14 - Phase 1 Audit and Phase 2 Build

Verified:

- repository structure exists and entry scripts are wired correctly
- the NIH/NLM dataset is present in the workspace at `e:\ai\archive\cell_images`
- dataset size is `27,558` images with balanced classes
- the data preparation script now runs end-to-end successfully
- the environment now has CUDA-enabled PyTorch working on the local RTX 4060

Fixed:

- corrected dataset discovery so the project can use the existing archive dataset
- avoided the duplicated nested dataset copy by selecting a single canonical root
- replaced naive random split logic with slide-aware grouped splitting
- added split metadata and leakage checks
- fixed the Phase 1 sample-grid bug under the installed pandas version
- redirected pretrained-model cache into the project folder to avoid permission errors
- forced safe single-worker dataloading on Windows to avoid multiprocessing access failures
- added a reusable modular trainer and evaluator
- added smoke-test experiment configs for short runs
- cleaned comparison reporting so smoke runs are clearly marked

Actually run:

- baseline CNN full training run completed
- ResNet18 transfer-learning training progressed to epoch 6 and saved a best checkpoint before the run was manually interrupted
- ResNet18 checkpoint was evaluated successfully on the test split
- EfficientNetB0 smoke training run completed
- EfficientNetB0 smoke checkpoint was evaluated successfully on the full test split

Remaining:

- run a full EfficientNetB0 final training job when time allows
- implement Grad-CAM
- finish inference script and Streamlit prediction workflow
- prepare final report text, PPT content, and viva polish

## 2026-04-14 - Interpretability, Inference, App, And Documentation

Audit checks completed:

- verified current best checkpoint path: `outputs/models/resnet18_weighted_standard/best_model.pt`
- verified evaluation artifacts load correctly
- verified current champion metrics from `run_summary.json`
- verified inference preprocessing now matches validation preprocessing
- audited label mapping and fixed a class-name mismatch in prediction/explainability paths
- checked docs and app for placeholder text before rebuilding them

Built:

- working Grad-CAM for the real ResNet18 champion checkpoint
- single-image inference utility and CLI prediction script
- Streamlit app with prediction, probabilities, Grad-CAM, disclaimer, and session history
- best model card and best model metadata outputs
- quality-check runner and smoke-test outputs
- app demo images for presentation

Actually run:

- refreshed ResNet18 validation and test evaluation after label-mapping fix
- generated Grad-CAM galleries for TP, TN, FP, and FN cases
- generated one single-image Grad-CAM output
- ran single-image prediction smoke test
- ran small-batch prediction sanity test on 8 test images
- ran quality checks that produced metadata, model card, app demo images, and end-to-end smoke outputs

Current champion:

- ResNet18 remains the final best model
- latest canonical test metrics: accuracy `0.9742`, macro F1 `0.9742`, infected recall `0.9752`, infected F1 `0.9742`

## 2026-04-14 - Hardening And Anti-Overfitting Audit

Completed:

- split integrity audit with sample counts, class counts, group overlap, filepath overlap, exact hash duplicate scan, and bounded near-duplicate perceptual-hash scan
- generalization audit on train, validation, and test using the final ResNet18 checkpoint
- learning-curve audit from the real training history
- confirmatory rerun of the ResNet18 setup with seed `123`
- robustness evaluation under mild image perturbations
- calibration audit with ECE, Brier score, reliability diagram, and confidence histogram
- threshold analysis for infected-class precision/recall/F1 tradeoff
- bounded random-label sanity note
- final defense pack markdowns

Key findings:

- no exact file duplicates in the canonical dataset root
- no group overlap across train/val/test
- no filepath overlap across train/val/test
- train vs test macro F1 gap is about `0.0082`
- confirmatory rerun stayed in the same performance ballpark as the original champion run
- mild perturbations caused only small metric changes
- calibration is reasonably good for an academic medical-image project

## 2026-04-14 - One Final Bounded ResNet18 Refinement Attempt

Completed:

- ran exactly one bounded refinement attempt on the same ResNet18 architecture
- kept dataset, grouped split, and champion fallback unchanged
- changed only the learning-rate schedule from cosine decay to `ReduceLROnPlateau`

Result:

- validation macro F1 improved slightly from `0.9723` to `0.9731`
- test macro F1 dropped from `0.9742` to `0.9729`
- infected recall dropped from `0.9752` to `0.9736`
- train vs test macro F1 gap did not worsen materially, but overall test performance was slightly worse

Decision:

- the refinement run does not replace the current champion
- `resnet18_weighted_standard` remains the final model

## 2026-04-14 - Preprocessing Explanation And Export Pack

Completed:

- audited the real preprocessing path from dataset preparation to inference
- documented which steps happen offline and which happen on the fly
- added a preprocessing export utility for PPT and viva use
- exported raw, resized, model-view, augmented, and panel-based examples
- created a transform table in both CSV and Markdown formats
- refreshed the preprocessing PPT figures and speaker notes
- cleaned the tone of the main README and preprocessing-related documentation

Key points confirmed:

- split creation is done offline in `src/data/prepare_dataset.py`
- pixel-level transforms are applied on the fly through `src/data/dataset.py` and `src/data/transforms.py`
- the final model uses stochastic augmentation only during training
- validation, test, and single-image inference use the same deterministic resize-plus-normalization path
- raw dataset images are preserved and not overwritten

## 2026-04-14 - Final Sanity And External Validation Check

Completed:

- verified that the frozen champion checkpoint file still exists and loads
- ran a bounded single-image prediction sanity check
- ran a bounded single-image Grad-CAM sanity check
- verified the Streamlit app entry path imports correctly
- confirmed preprocessing evidence assets and PPT assets exist
- confirmed key final documentation files exist
- created final packaging index files for submission

External validation status:

- inspected `e:\ai\archive` for a second dataset
- no separate external malaria RBC dataset was present
- only the primary NIH/NLM `cell_images` dataset and its nested duplicate copy were found
- external validation was therefore not run in this pass, and this is documented explicitly in `outputs/reports/external_validation_summary.md`
