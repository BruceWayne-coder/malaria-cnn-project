from src.utils.config import ProjectConfig


def get_class_to_label(config: ProjectConfig) -> dict[str, int]:
    return {
        config.negative_class_name: 0,
        config.positive_class_name: 1,
    }


def get_label_to_class(config: ProjectConfig) -> dict[int, str]:
    return {
        0: config.negative_class_name,
        1: config.positive_class_name,
    }


def label_to_class_name(label: int, config: ProjectConfig) -> str:
    return get_label_to_class(config)[int(label)]

