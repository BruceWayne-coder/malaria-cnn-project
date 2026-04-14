import torch
from torchvision import transforms


class AddGaussianNoise:
    def __init__(self, std: float = 0.02):
        self.std = std

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        noise = torch.randn_like(tensor) * self.std
        return torch.clamp(tensor + noise, 0.0, 1.0)


def get_train_transforms(image_size: int = 224, profile: str = "standard"):
    if profile == "light":
        blur_probability = 0.10
        noise_probability = 0.10
        rotation_degrees = 10
        color_jitter = dict(brightness=0.10, contrast=0.10, saturation=0.05, hue=0.01)
    elif profile == "strong":
        blur_probability = 0.25
        noise_probability = 0.25
        rotation_degrees = 18
        color_jitter = dict(brightness=0.20, contrast=0.20, saturation=0.12, hue=0.02)
    else:
        blur_probability = 0.15
        noise_probability = 0.15
        rotation_degrees = 15
        color_jitter = dict(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02)

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=rotation_degrees),
            transforms.ColorJitter(**color_jitter),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=blur_probability),
            transforms.ToTensor(),
            transforms.RandomApply([AddGaussianNoise(std=0.02)], p=noise_probability),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def get_eval_transforms(image_size: int = 224):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
