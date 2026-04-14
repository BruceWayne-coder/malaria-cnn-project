# Preprocessing Pipeline Explained

## 1. Offline work before training

The repository does not permanently preprocess every image into a new dataset folder before training.
The offline step is dataset preparation: the code scans the NIH/NLM `cell_images` folders, reads file paths and labels, extracts a slide identifier from the filename, and writes `train.csv`, `val.csv`, and `test.csv`.
This happens in `src/data/prepare_dataset.py`.

Offline outputs include:
- split CSV files in `data/processed/`
- dataset summary and split metadata in `outputs/reports/`

## 2. Online preprocessing during training

During training, images are opened from their original file paths and transformed in memory when each batch is loaded.
This happens in `src/data/dataset.py`, which loads the image, then applies the transform object passed into the dataset.
The training transforms are defined in `src/data/transforms.py`.

Training pipeline used for the final model:
- resize to `224 x 224`
- random horizontal flip
- random vertical flip
- random rotation up to 15 degrees
- mild color jitter
- random mild Gaussian blur
- tensor conversion
- random mild Gaussian noise
- ImageNet normalization

These steps are on-the-fly. They are not saved back to disk for the real training pipeline.

## 3. Validation, test, and single-image inference

Validation, test, and app inference use a simpler deterministic pipeline so evaluation is fair and repeatable.
That pipeline is:
- resize to `224 x 224`
- tensor conversion
- ImageNet normalization

The validation/test transform is also defined in `src/data/transforms.py`.
Single-image prediction uses the same deterministic transform in `src/inference/predictor.py`.

## 4. Deterministic vs random steps

Deterministic steps:
- slide-group split creation after fixing the seed
- resize
- tensor conversion
- normalization
- validation/test/inference preprocessing

Random steps used only during training:
- horizontal flip
- vertical flip
- rotation
- color jitter
- optional Gaussian blur
- optional Gaussian noise

## 5. What is stored permanently and what is not

Stored permanently:
- raw dataset images
- split CSV files
- analysis reports and figures

Generated on the fly during model use:
- training augmentations
- normalized model inputs
- validation/test transformed tensors

## 6. Why this design was used

This is the standard deep-learning pattern for image classification.
It preserves the raw dataset, avoids storing many redundant augmented copies, and gives the model a slightly different but realistic version of each training image at every epoch.