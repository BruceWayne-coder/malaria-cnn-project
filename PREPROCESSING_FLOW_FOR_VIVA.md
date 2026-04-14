# Preprocessing Flow For Viva

## Short version

The repo uses a mixed pipeline.
Before training, it only prepares the dataset metadata and grouped train/validation/test CSV files.
The actual image preprocessing and augmentation happen when the dataloader reads each image during training or evaluation.

## If asked for the exact sequence

1. `prepare_dataset.py` scans the raw NIH/NLM dataset and writes split CSV files.
2. `MalariaCellDataset` opens the original image file when a sample is requested.
3. During training, `get_train_transforms()` applies resize, random augmentation, tensor conversion, and normalization.
4. During validation, test, and app inference, `get_eval_transforms()` applies only resize, tensor conversion, and normalization.

## What the model actually sees

During training, the model sees a resized and normalized tensor, sometimes with random flips, rotation, color jitter, blur, or Gaussian noise.
During inference, the model sees a resized and normalized tensor without random changes.

## Important wording

Do not say that all images were permanently preprocessed and saved before training.
The correct statement is that split preparation was done offline, while image transforms were applied on the fly in the dataloader.