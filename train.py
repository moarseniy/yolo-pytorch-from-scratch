"""Цикл обучения YOLOv3, параметры которого задаются в YAML."""

import argparse
import random
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from yolov3 import YOLOv3, YOLOv3Loss
from yolov3.config import load_config
from yolov3.data import COCODetectionDataset, coco_collate_fn


def learning_rate_at_step(
    step: int,
    base_lr: float,
    burn_in_steps: int,
    burn_in_power: float,
    milestones: list[list[float]],
) -> float:
    """Вычислить скорость обучения по заданным в YAML ступеням."""
    # Сначала плавно разогреваем learning rate, затем применяем все пройденные
    # коэффициенты из lr_milestones.
    if burn_in_steps > 0 and step < burn_in_steps:
        return base_lr * ((step + 1) / burn_in_steps) ** burn_in_power
    multiplier = 1.0
    for milestone, scale in milestones:
        if step >= int(milestone):
            multiplier *= float(scale)
    return base_lr * multiplier


def make_optimizer(
    model: nn.Module,
    learning_rate: float,
    momentum: float,
    weight_decay: float,
    optimizer_name: str,
) -> torch.optim.Optimizer:
    """Создать оптимизатор, указанный в конфигурации."""
    if optimizer_name.lower() != "sgd":
        raise ValueError(f"неподдерживаемый оптимизатор: {optimizer_name}")
    decay_params = []
    no_decay_params = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        # В конфигурации Darknet weight decay применяется к весам свёрток,
        # но не к смещениям и параметрам пакетной нормализации.
        if name.endswith(".bias") or ".bn." in name:
            no_decay_params.append(parameter)
        else:
            decay_params.append(parameter)
    return torch.optim.SGD(
        (
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0},
        ),
        lr=learning_rate,
        momentum=momentum,
    )


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    dataset: COCODetectionDataset,
    config: dict[str, Any],
    step: int,
) -> None:
    """Сохранить веса, состояние оптимизатора, имена классов и конфигурацию."""
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "num_classes": dataset.num_classes,
            "class_names": dataset.class_names,
            "step": step,
            "config": config,
        },
        checkpoint_path,
    )


def train(config_path: str | Path) -> None:
    config = load_config(config_path)
    model_config = config["model"]
    loss_config = config["loss"]
    data_config = config["data"]
    training_config = config["training"]
    output_config = config["output"]
    multiscale_config = training_config["multiscale"]

    min_size = int(multiscale_config["min_size"])
    max_size = int(multiscale_config["max_size"])
    size_step = int(multiscale_config["step"])
    scale_interval = int(multiscale_config["interval"])
    if min_size <= 0 or max_size < min_size or size_step <= 0 or scale_interval <= 0:
        raise ValueError("параметры training.multiscale заданы некорректно")
    if (
        min_size % 32
        or max_size % 32
        or size_step % 32
        or (max_size - min_size) % size_step
    ):
        raise ValueError("границы training.multiscale должны делиться на 32 и образовывать сетку размеров")
    if int(data_config["image_size"]) != max_size:
        raise ValueError("data.image_size должен совпадать с training.multiscale.max_size")

    random.seed(int(training_config["seed"]))
    torch.manual_seed(int(training_config["seed"]))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(training_config["seed"]))

    requested_device = training_config["device"]
    device = torch.device(
        requested_device
        if requested_device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    dataset = COCODetectionDataset(
        image_dir=data_config["images"],
        annotation_file=data_config["annotations"],
        image_size=int(data_config["image_size"]),
        letterbox_color=data_config["letterbox_color"],
        augment=bool(data_config["augment"]),
        flip_probability=float(data_config["flip_probability"]),
        jitter=float(data_config["jitter"]),
        hue=float(data_config["hue"]),
        saturation=float(data_config["saturation"]),
        exposure=float(data_config["exposure"]),
    )
    num_classes = int(model_config["num_classes"])
    if dataset.num_classes != num_classes:
        raise ValueError(
            f"в YAML указано num_classes={num_classes}, "
            f"но в аннотациях найдено {dataset.num_classes} классов"
        )

    loader = DataLoader(
        dataset,
        batch_size=int(training_config["micro_batch_size"]),
        shuffle=bool(data_config["shuffle"]),
        num_workers=int(training_config["workers"]),
        pin_memory=device.type == "cuda",
        drop_last=bool(data_config["drop_last"]),
        collate_fn=coco_collate_fn,
    )
    model = YOLOv3(
        num_classes,
        model_config["anchors"],
        float(model_config["batch_norm_epsilon"]),
        float(model_config["batch_norm_momentum"]),
        float(model_config["leaky_relu_slope"]),
        float(model_config["max_log_wh"]),
    ).to(device)
    criterion = YOLOv3Loss(
        num_classes,
        model_config["anchors"],
        float(loss_config["ignore_threshold"]),
        float(model_config["max_log_wh"]),
    ).to(device)
    optimizer = make_optimizer(
        model,
        float(training_config["learning_rate"]),
        float(training_config["momentum"]),
        float(training_config["weight_decay"]),
        str(training_config["optimizer"]),
    )

    data_iterator = iter(loader)
    input_size = max_size
    completed_steps = 0
    running_loss = 0.0
    steps = int(training_config["steps"])
    accumulation_steps = int(training_config["accumulation_steps"])
    log_interval = int(training_config["log_interval"])
    save_interval = int(training_config["save_interval"])
    sizes = list(range(min_size, max_size + 1, size_step))
    milestones = training_config["lr_milestones"]

    if steps <= 0 or accumulation_steps <= 0 or log_interval <= 0 or save_interval <= 0:
        raise ValueError("число шагов и интервалы обучения должны быть положительными")

    model.train()
    while completed_steps < steps:
        # Размер входа меняется раз в заданное число обновлений, а не на каждом
        # микропакете, чтобы все части одного накопленного градиента совпадали.
        if completed_steps % scale_interval == 0:
            input_size = random.choice(sizes)

        learning_rate = learning_rate_at_step(
            completed_steps,
            float(training_config["learning_rate"]),
            int(training_config["burn_in_steps"]),
            float(training_config["burn_in_power"]),
            milestones,
        )
        for group in optimizer.param_groups:
            group["lr"] = learning_rate

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        # Несколько небольших проходов дают эффективный пакет без хранения всех
        # активаций большого пакета одновременно в памяти видеокарты.
        for _ in range(accumulation_steps):
            try:
                images, targets = next(data_iterator)
            except StopIteration:
                data_iterator = iter(loader)
                images, targets = next(data_iterator)

            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            if images.shape[-2:] != (input_size, input_size):
                # Рамки нормализованы, поэтому после изменения размера пикселей
                # значения targets менять не нужно.
                images = F.interpolate(
                    images,
                    size=(input_size, input_size),
                    mode="bilinear",
                    align_corners=False,
                )

            loss = criterion(model(images), targets)
            (loss / accumulation_steps).backward()
            step_loss += float(loss.detach()) / accumulation_steps

        optimizer.step()
        completed_steps += 1
        running_loss += step_loss
        if completed_steps % log_interval == 0:
            average_loss = running_loss / log_interval
            print(
                f"шаг {completed_steps}/{steps} | размер {input_size} | "
                f"скорость обучения {learning_rate:.6g} | ошибка {average_loss:.4f}"
            )
            running_loss = 0.0
        if completed_steps % save_interval == 0:
            # Сохраняем не только веса, но и оптимизатор, классы и YAML,
            # чтобы результат можно было однозначно использовать в predict.py.
            save_checkpoint(
                output_config["checkpoint"],
                model,
                optimizer,
                dataset,
                config,
                completed_steps,
            )
            print(f"сохранена контрольная точка: {output_config['checkpoint']}")

    if completed_steps % save_interval:
        save_checkpoint(
            output_config["checkpoint"],
            model,
            optimizer,
            dataset,
            config,
            completed_steps,
        )
        print(f"веса сохранены: {output_config['checkpoint']}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Обучение YOLOv3 по YAML-конфигурации")
    parser.add_argument("--config", required=True, help="путь к YAML-конфигурации")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args().config)
