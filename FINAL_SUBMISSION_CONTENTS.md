# Final Submission Contents

## Keep these in the final submission folder

### 1. Documentation

- `README.md`
- `docs/project_report_draft.md`
- `docs/ppt_draft.md`
- `docs/viva_qa.md`
- `PROJECT_LOG.md`

### 2. Code

- `src/`
- `configs/`
- `run_train.py`
- `run_eval.py`
- `run_gradcam.py`
- `run_predict.py`
- `run_reproduce.py`
- `run_quality_checks.py`
- `run_export_preprocessing_examples.py`
- `app.py`
- `requirements.txt`

### 3. Final model and evaluation outputs

- `outputs/models/resnet18_weighted_standard/best_model.pt`
- `outputs/reports/resnet18_weighted_standard/run_summary.json`
- `outputs/reports/best_model_card.md`
- `outputs/reports/best_model_metadata.json`
- `outputs/reports/generalization_audit.md`
- `outputs/reports/reproducibility_check.md`
- `outputs/reports/robustness_eval.json`
- `outputs/reports/calibration_report.json`
- `outputs/reports/threshold_analysis.json`

### 4. Figures for report and PPT

- `outputs/ppt_pack/`
- `outputs/figures/resnet18_weighted_standard/`
- `outputs/gradcam/resnet18_weighted_standard/`
- `outputs/preprocessing_evidence/`

### 5. Preprocessing explanation files

- `PREPROCESSING_PIPELINE_EXPLAINED.md`
- `PREPROCESSING_FLOW_FOR_VIVA.md`
- `PREPROCESSING_QA_FOR_INSTRUCTOR.md`
- `outputs/reports/preprocessing_transform_table.md`

### 6. Final sanity and packaging files

- `outputs/reports/final_sanity_check.md`
- `outputs/reports/external_validation_summary.md`
- `FINAL_FILE_INDEX.md`
- `FINAL_PPT_RECOMMENDED_ASSETS.md`

## Optional large items

- `data/processed/` can be kept because the split CSV files are useful for reproducibility.
- `data/raw/` does not need to be duplicated if the dataset is already available separately.
- Old smoke-test outputs can be archived if submission size becomes a problem.

## Safe minimum set if space is tight

If you must reduce folder size, keep:

- all documentation files
- `src/`
- `configs/`
- the final ResNet18 checkpoint
- `outputs/reports/`
- `outputs/ppt_pack/`
- `outputs/gradcam/resnet18_weighted_standard/`
- `outputs/preprocessing_evidence/`
