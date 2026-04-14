import torch


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def suggest_batch_size(model_name: str, device: torch.device) -> int:
    if device.type != "cuda":
        return 16

    memory_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if "efficientnet_b0" in model_name:
        return 64 if memory_gb >= 8 else 32
    if "resnet50" in model_name:
        return 48 if memory_gb >= 8 else 24
    if "resnet18" in model_name:
        return 64 if memory_gb >= 8 else 32
    return 64 if memory_gb >= 8 else 32

