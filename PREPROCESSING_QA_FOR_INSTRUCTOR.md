# Preprocessing QA For Instructor

## Question

Did we preprocess everything once and then train separately, or did preprocessing happen during training?

## Simple answer

This project used a mixed setup. The dataset split was prepared once and saved as CSV files, but the image transforms themselves were applied when the model loaded each batch. So the raw images stayed unchanged on disk, while preprocessing and augmentation happened on the fly.

## Technical answer

Offline processing in this repository is limited to dataset indexing, slide-group extraction, and train/validation/test CSV generation in `src/data/prepare_dataset.py`. Pixel-level transforms are applied at runtime by `MalariaCellDataset` using `get_train_transforms()` or `get_eval_transforms()` from `src/data/transforms.py`. This means training augmentation is stochastic and in-memory, while validation/test/inference preprocessing is deterministic and reproducible.

## Why this is standard

This approach keeps the original dataset intact, reduces storage overhead, and allows the model to see slightly different realistic variants of the same image during training. It is the usual design for image classification pipelines in PyTorch and TensorFlow projects.