from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class MalariaCellDataset(Dataset):
    def __init__(self, csv_path: str | Path, transform=None):
        self.dataframe = pd.read_csv(csv_path)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.dataframe)

    def __getitem__(self, index: int):
        row = self.dataframe.iloc[index]
        image = Image.open(row["filepath"]).convert("RGB")
        label = int(row["label"])

        if self.transform is not None:
            image = self.transform(image)

        return {
            "image": image,
            "label": label,
            "filepath": row["filepath"],
            "class_name": row["class_name"],
            "filename": row["filename"],
            "slide_id": row["slide_id"],
        }
