import io
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, UnidentifiedImageError

from src.data.transforms import get_eval_transforms
from src.utils.config import get_config
from src.utils.labels import get_label_to_class
from src.utils.model_io import load_model_from_checkpoint


def _load_image(image_source: str | Path | bytes | io.BytesIO) -> Image.Image:
    try:
        if isinstance(image_source, (str, Path)):
            return Image.open(image_source).convert("RGB")
        if isinstance(image_source, bytes):
            return Image.open(io.BytesIO(image_source)).convert("RGB")
        if isinstance(image_source, io.BytesIO):
            image_source.seek(0)
            return Image.open(image_source).convert("RGB")
        raise ValueError("Unsupported image source type.")
    except (FileNotFoundError, UnidentifiedImageError, OSError) as error:
        raise ValueError(
            "Could not read the image. Please provide a valid PNG/JPG image that is not corrupted."
        ) from error


def preprocess_image(image: Image.Image, image_size: int) -> torch.Tensor:
    transform = get_eval_transforms(image_size=image_size)
    return transform(image).unsqueeze(0)


@torch.no_grad()
def predict_one_image(
    image_source,
    checkpoint_path: str | Path,
    config_path: str | Path,
    return_tensor: bool = False,
):
    project_config = get_config()
    label_to_class = get_label_to_class(project_config)
    model, checkpoint, train_config, device = load_model_from_checkpoint(checkpoint_path, config_path)
    image = _load_image(image_source)
    input_tensor = preprocess_image(image, train_config.image_size).to(device)

    logits = model(input_tensor)
    probabilities = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
    predicted_label = int(np.argmax(probabilities))
    result = {
        "predicted_label": predicted_label,
        "predicted_class": label_to_class[predicted_label],
        "confidence": float(probabilities[predicted_label]),
        "probabilities": {
            label_to_class[0]: float(probabilities[0]),
            label_to_class[1]: float(probabilities[1]),
        },
        "device": str(device),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "experiment_name": train_config.experiment_name,
        "model_name": train_config.model_name,
        "config": asdict(train_config),
    }
    if return_tensor:
        result["image"] = image
        result["input_tensor"] = input_tensor
        result["model"] = model
        result["device_obj"] = device
    return result


def predict_batch_from_csv(
    csv_path: str | Path,
    checkpoint_path: str | Path,
    config_path: str | Path,
    limit: int = 8,
) -> pd.DataFrame:
    dataframe = pd.read_csv(csv_path).head(limit).copy()
    rows = []
    for _, row in dataframe.iterrows():
        prediction = predict_one_image(row["filepath"], checkpoint_path, config_path)
        rows.append(
            {
                "filepath": row["filepath"],
                "filename": row["filename"],
                "true_label": int(row["label"]),
                "true_class": row["class_name"],
                "predicted_class": prediction["predicted_class"],
                "confidence": prediction["confidence"],
                "prob_uninfected": prediction["probabilities"]["Uninfected"],
                "prob_parasitized": prediction["probabilities"]["Parasitized"],
            }
        )
    return pd.DataFrame(rows)
