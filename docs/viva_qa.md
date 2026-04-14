# Viva Questions and Short Answers

## 1. What dataset did you use and why?

I used the NIH/NLM malaria `cell_images` dataset with 27,558 cropped RBC images. It is a standard public dataset for parasitized vs uninfected classification and is practical for transfer learning and explainability experiments.

## 2. Why did you not use a simple random train-test split?

A random cell-level split can leak information because many cells come from the same smear image. I used a grouped slide-aware split so related cells do not appear across train, validation, and test sets.

## 3. What was your final best model?

The final champion model was ResNet18 with transfer learning and weighted cross-entropy.

## 4. What real test performance did you achieve?

The final ResNet18 model achieved test accuracy `0.9742`, macro F1 `0.9742`, infected recall `0.9752`, ROC-AUC `0.9964`, and PR-AUC `0.9967`.

## 5. Why is infected recall important here?

Infected recall measures how many malaria-infected cells are correctly identified. In medical screening, missing infected cases is more serious than a small number of false positives.

## 6. Why did you keep ResNet18 as the final model?

It gave the best real combination of accuracy, macro F1, infected recall, and stability on the grouped split. EfficientNetB0 was only smoke-tested and did not beat ResNet18 fairly.

## 7. What was the baseline model and why include it?

The baseline was a small custom CNN. It is important because it provides a fair reference point and shows that transfer learning gave a real improvement.

## 8. How did you handle class imbalance?

The dataset is nearly balanced, but I still implemented class-weighted loss, focal loss support, and weighted sampler support. The best actual setting was weighted cross-entropy with ResNet18.

## 9. What preprocessing did you use?

For training I used resize, flips, small rotation, mild brightness/contrast jitter, mild blur, mild Gaussian noise, tensor conversion, and normalization. For validation and inference I used deterministic resize, tensor conversion, and normalization only. The split files were prepared offline, but the image transforms themselves were applied on the fly when the dataloader loaded each image.

## 10. Why is deterministic inference preprocessing important?

It ensures that evaluation and deployment are consistent and reproducible. The app uses the same validation-time preprocessing as evaluation.

## 11. What is Grad-CAM and why did you use it?

Grad-CAM is an explainability method that highlights image regions influencing the prediction. I used it to show whether the model focuses on meaningful cell regions and to analyze correct and incorrect cases.

## 12. What did Grad-CAM reveal?

In many correct cases, attention concentrated on the central cell region. Some error cases showed diffuse attention or attention leaking into background regions, suggesting ambiguity, noise, or staining artifacts.

## 13. What were common failure cases?

Common failure factors appeared to be stain variation, slight blur, noisy texture, or confusing background patterns near the cell boundary.

## 14. How did you make the project reliable?

I added checkpoint validation, grouped split leakage checks, consistent output folders, model metadata saving, a best-model card, single-image prediction checks, and a smoke test from prediction to Grad-CAM output.

## 15. What deployment component did you build?

I built a Streamlit app that supports image upload, prediction, confidence score, class probabilities, Grad-CAM visualization, and an academic-use disclaimer.

## 16. Can this system be used in hospitals directly?

No. It is an academic decision-support demonstration only and is not a substitute for professional medical diagnosis.
