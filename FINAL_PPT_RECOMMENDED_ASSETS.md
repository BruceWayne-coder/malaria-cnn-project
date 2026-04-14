# Final PPT Recommended Assets

1. `outputs/ppt_pack/01_problem_and_data/grouped_split_summary.png`
Slide: `3`
Why: Best defensibility figure for leakage prevention.
What to say: Explain grouped splitting and why it makes accuracy believable.

2. `outputs/ppt_pack/02_preprocessing/raw_to_input_to_augmentations.png`
Slide: `4`
Why: Shows the real pipeline from raw image to model-ready and augmented inputs.
What to say: Say that all displayed steps were actually used in the project.

3. `outputs/ppt_pack/03_models/project_pipeline_diagram.png`
Slide: `5`
Why: Gives the audience the end-to-end system view quickly.
What to say: Use this to frame the project before metrics.

4. `outputs/ppt_pack/03_models/model_comparison_table.png`
Slide: `6`
Why: Compact comparison using only actually-run models.
What to say: Point out that ResNet18 clearly beat the baseline.

5. `outputs/ppt_pack/04_results/training_loss_curve.png`
Slide: `7`
Why: Shows the training process was stable.
What to say: Mention that validation did not collapse.

6. `outputs/ppt_pack/04_results/confusion_matrix.png`
Slide: `8`
Why: Best single evaluation figure for the final model.
What to say: Explain that both classes are handled well.

7. `outputs/ppt_pack/04_results/metrics_summary_table.png`
Slide: `8`
Why: Quick metric reference for train/val/test.
What to say: Use for exact numbers and gap discussion.

8. `outputs/ppt_pack/04_results/generalization_gap_plot.png`
Slide: `9`
Why: Direct anti-overfitting figure.
What to say: Show that train, validation, and test stay close.

9. `outputs/ppt_pack/04_results/reproducibility_comparison.png`
Slide: `10`
Why: Supports result stability.
What to say: Mention the confirmatory rerun stayed in the same ballpark.

10. `outputs/ppt_pack/04_results/robustness_comparison.png`
Slide: `10`
Why: Supports generalization under mild corruptions.
What to say: Mention contrast and rotation were the slightly harder perturbations.

11. `outputs/ppt_pack/05_error_analysis/false_negative_gallery.png`
Slide: `11`
Why: Strong limitation/ethics slide asset.
What to say: Discuss clinically important misses honestly.

12. `outputs/ppt_pack/06_explainability/best_true_positive_panel.png`
Slide: `12`
Why: Best Grad-CAM example for explainability.
What to say: Say Grad-CAM is qualitative support, not proof.
