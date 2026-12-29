"""Базовый цикл обучения YOLOv3 на COCO."""

import argparse
import random
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from yolov3 import YOLOv3, YOLOv3Loss
from yolov3.data import COCODetectionDataset, coco_collate_fn


def learning_rate_at_step(
    step: int,
    base_lr: float,
    burn_in: int,
    burn_in_power: float = 4.0,
) -> float:
    """Расписание Darknet: степенной разогрев и ступени 400k/450k."""
    if step < burn_in:
        return base_lr * ((step + 1) / burn_in) ** burn_in_power
    if step < 400_000:
        return base_lr
    if step < 450_000:
        return base_lr * 0.1
    return base_lr * 0.01


def make_optimizer(model: nn.Module, learning_rate: float) -> torch.optim.Optimizer:
    """SGD с импульсом и затуханием весов, как в yolov3.cfg."""
    decay_params = []
    no_decay_params = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.endswith(".bias") or ".bn." in name:
            no_decay_params.append(parameter)
        else:
            decay_params.append(parameter)
    return torch.optim.SGD(
        (
            {"params": decay_params, "weight_decay": 5e-4},
            {"params": no_decay_params, "weight_decay": 0},
        ),
        lr=learning_rate,
        momentum=0.9,
    )


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    dataset: COCODetectionDataset,
    args: argparse.Namespace,
    step: int,
) -> None:
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "num_classes": dataset.num_classes,
            "class_names": dataset.class_names,
            "step": step,
            "args": vars(args),
        },
        checkpoint_path,
    )


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(
        args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    dataset = COCODetectionDataset(
        image_dir=args.images,
        annotation_file=args.annotations,
        image_size=args.max_size,
        augment=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
        collate_fn=coco_collate_fn,
    )

    model = YOLOv3(dataset.num_classes).to(device)
    criterion = YOLOv3Loss(dataset.num_classes).to(device)
    optimizer = make_optimizer(model, args.learning_rate)
    data_iterator = iter(loader)
    input_size = args.max_size
    completed_steps = 0
    running_loss = 0.0

    model.train()
    while completed_steps < args.steps:
        if completed_steps % args.multiscale_interval == 0:
            input_size = random.choice(
                list(range(args.min_size, args.max_size + 1, 32))
            )

        learning_rate = learning_rate_at_step(
            completed_steps,
            args.learning_rate,
            args.burn_in,
            args.burn_in_power,
        )
        for group in optimizer.param_groups:
            group["lr"] = learning_rate

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.accumulate):
            try:
                images, targets = next(data_iterator)
            except StopIteration:
                data_iterator = iter(loader)
                images, targets = next(data_iterator)

            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            if images.shape[-2:] != (input_size, input_size):
                images = F.interpolate(
                    images,
                    size=(input_size, input_size),
                    mode="bilinear",
                    align_corners=False,
                )

            loss = criterion(model(images), targets)
            (loss / args.accumulate).backward()
            step_loss += float(loss.detach()) / args.accumulate

        optimizer.step()
        completed_steps += 1
        running_loss += step_loss
        if completed_steps % args.log_interval == 0:
            average_loss = running_loss / args.log_interval
            print(
                f"шаг {completed_steps}/{args.steps} | "
                f"размер {input_size} | скорость обучения {learning_rate:.6g} | "
                f"ошибка {average_loss:.4f}"
            )
            running_loss = 0.0
        if completed_steps % args.save_interval == 0:
            save_checkpoint(
                args.checkpoint, model, optimizer, dataset, args, completed_steps
            )
            print(f"сохранена контрольная точка: {args.checkpoint}")

    if completed_steps % args.save_interval:
        save_checkpoint(args.checkpoint, model, optimizer, dataset, args, completed_steps)
        print(f"веса сохранены: {args.checkpoint}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Обучение YOLOv3 на COCO")
    parser.add_argument("--images", default="data/coco/train2017", help="папка train2017")
    parser.add_argument(
        "--annotations",
        default="data/coco/annotations/instances_train2017.json",
        help="COCO JSON с аннотациями",
    )
    parser.add_argument("--checkpoint", default="weights/yolov3_coco.pt")
    parser.add_argument("--device", default="auto", help="auto, cpu или cuda")
    parser.add_argument("--steps", type=int, default=500_200)
    parser.add_argument("--batch-size", type=int, default=4, help="размер микропакета")
    parser.add_argument("--accumulate", type=int, default=16, help="число микропакетов на шаг")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--burn-in", type=int, default=1000)
    parser.add_argument("--burn-in-power", type=float, default=4.0)
    parser.add_argument("--min-size", type=int, default=320)
    parser.add_argument("--max-size", type=int, default=608)
    parser.add_argument("--multiscale-interval", type=int, default=10)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--save-interval", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.steps <= 0 or args.batch_size <= 0 or args.accumulate <= 0:
        parser.error("steps, batch-size и accumulate должны быть положительными")
    if args.learning_rate <= 0 or args.burn_in < 0 or args.burn_in_power <= 0:
        parser.error(
            "learning-rate и burn-in-power должны быть положительными, "
            "burn-in — неотрицательным"
        )
    if args.min_size <= 0 or args.min_size % 32 or args.max_size % 32:
        parser.error("min-size и max-size должны делиться на 32")
    if args.min_size > args.max_size:
        parser.error("min-size не может быть больше max-size")
    if args.multiscale_interval <= 0 or args.log_interval <= 0 or args.save_interval <= 0:
        parser.error("интервалы логирования, сохранения и смены масштаба должны быть положительными")
    return args


if __name__ == "__main__":
    train(parse_args())
