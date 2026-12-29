"""Чтение YAML-конфигурации проекта."""

from pathlib import Path
from typing import Any

import yaml


# Задаём обязательные ключи отдельно, чтобы отсутствие параметра давало
# понятную ошибку вместо неочевидного KeyError глубже в цикле обучения.
REQUIRED_CONFIG_KEYS = {
    "model": (
        "num_classes",
        "anchors",
        "max_log_wh",
        "batch_norm_epsilon",
        "batch_norm_momentum",
        "leaky_relu_slope",
    ),
    "loss": ("ignore_threshold",),
    "data": (
        "images",
        "annotations",
        "image_size",
        "letterbox_color",
        "augment",
        "flip_probability",
        "jitter",
        "hue",
        "saturation",
        "exposure",
        "shuffle",
        "drop_last",
    ),
    "training": (
        "device",
        "steps",
        "micro_batch_size",
        "accumulation_steps",
        "workers",
        "optimizer",
        "learning_rate",
        "momentum",
        "weight_decay",
        "burn_in_steps",
        "burn_in_power",
        "lr_milestones",
        "multiscale",
        "log_interval",
        "save_interval",
        "seed",
    ),
    "output": ("checkpoint",),
    "inference": (
        "device",
        "image_size",
        "confidence_threshold",
        "iou_threshold",
        "max_detections",
        "line_width",
    ),
}


def load_config(path: str | Path) -> dict[str, Any]:
    """Загрузить YAML и проверить наличие обязательных параметров."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"корень конфигурации {config_path} должен быть YAML-словарём")

    # Сначала проверяем верхние разделы и их поля, затем вложенный диапазон размеров.
    for section, keys in REQUIRED_CONFIG_KEYS.items():
        section_value = config.get(section)
        if not isinstance(section_value, dict):
            raise ValueError(f"в конфигурации отсутствует раздел '{section}'")
        missing = [key for key in keys if key not in section_value]
        if missing:
            raise ValueError(
                f"в разделе '{section}' отсутствуют параметры: {', '.join(missing)}"
            )

    multiscale = config["training"].get("multiscale")
    if not isinstance(multiscale, dict):
        raise ValueError("в training.multiscale должен быть YAML-словарь")
    missing_multiscale = [
        key for key in ("min_size", "max_size", "step", "interval") if key not in multiscale
    ]
    if missing_multiscale:
        raise ValueError(
            "в training.multiscale отсутствуют параметры: "
            + ", ".join(missing_multiscale)
        )
    return config
