#!/usr/bin/env python3
"""
Train a YOLOv8 detector on the merged spectrogram dataset.

The script expects YOLO-ready images and labels located at:
    outputs/merge/images
    outputs/merge/labels

It creates a train/val/test split, writes a dataset YAML file, and launches
training on CUDA when available (falls back to CPU otherwise).
"""

from __future__ import annotations

import argparse
import random
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import torch
import yaml
from ultralytics import YOLO


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class Sample:
    image_path: Path
    label_path: Path
    class_ids: Sequence[int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train YOLOv8 on merged spectrogram data using CUDA when available."
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path("random_combinations_groundtruth"),
        help="Directory containing images/ and labels/ folders.",
    )
    parser.add_argument(
        "--images-dir",
        type=str,
        default="images",
        help="Subdirectory under --base-dir with training images.",
    )
    parser.add_argument(
        "--labels-dir",
        type=str,
        default="labels",
        help="Subdirectory under --base-dir with YOLO label files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/yolo_merge_training"),
        help="Workspace where the prepared dataset and training outputs are written.",
    )
    parser.add_argument(
        "--class-list",
        type=Path,
        default=Path("class_list.txt"),
        help="Text file with one class name per line. Used to name classes in dataset.yaml.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Ultralytics model checkpoint to fine-tune.",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=8, help="Training batch size.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader worker count.")
    parser.add_argument(
        "--train-split",
        type=float,
        default=0.8,
        help="Fraction of samples used for the train split.",
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.1,
        help="Fraction of samples used for the validation split.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for dataset shuffling.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Remove existing dataset workspace if present.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device string (e.g. 'cuda', 'cuda:1', 'cpu'). Auto-detected when omitted.",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Prepare the dataset but skip launching training.",
    )
    return parser.parse_args()


def collect_samples(images_dir: Path, labels_dir: Path) -> List[Sample]:
    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if not labels_dir.exists():
        raise FileNotFoundError(f"Labels directory not found: {labels_dir}")

    samples: List[Sample] = []
    missing_labels: List[str] = []
    skipped_labels: List[str] = []

    for image_path in sorted(images_dir.iterdir()):
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            missing_labels.append(image_path.name)
            continue
        try:
            class_ids = read_label_classes(label_path)
        except ValueError as exc:
            skipped_labels.append(f"{label_path.name} ({exc})")
            continue
        samples.append(Sample(image_path=image_path, label_path=label_path, class_ids=class_ids))

    if missing_labels:
        print(f"Warning: {len(missing_labels)} images have no label file (showing up to 5):")
        for name in missing_labels[:5]:
            print(f"  - {name}")
    if skipped_labels:
        print(f"Warning: {len(skipped_labels)} label files were skipped due to format issues (showing up to 5):")
        for name in skipped_labels[:5]:
            print(f"  - {name}")
    if not samples:
        raise RuntimeError("No valid image/label pairs found.")

    return samples


def read_label_classes(label_path: Path) -> List[int]:
    class_ids: List[int] = []
    with label_path.open("r", encoding="utf-8") as fh:
        for line_num, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                raise ValueError(f"line {line_num} has fewer than 5 values")
            try:
                class_id = int(float(parts[0]))
            except ValueError as exc:
                raise ValueError(f"line {line_num} has invalid class id: {exc}") from exc
            if class_id < 0:
                raise ValueError(f"line {line_num} has negative class id")
            class_ids.append(class_id)
    return class_ids


def split_samples(
    samples: Sequence[Sample],
    train_ratio: float,
    val_ratio: float,
) -> tuple[List[Sample], List[Sample], List[Sample]]:
    total = len(samples)
    if total < 3:
        # Ensure we can form train and test splits even with tiny datasets.
        if total == 1:
            return list(samples), [], []
        return list(samples[:1]), list(samples[1:2]), []

    train_end = max(1, int(total * train_ratio))
    val_end = train_end + int(total * val_ratio)
    if val_end >= total:
        val_end = total - 1
    if val_end <= train_end:
        val_end = min(total - 1, train_end + 1)

    train_split = list(samples[:train_end])
    val_split = list(samples[train_end:val_end])
    test_split = list(samples[val_end:])

    if not val_split and len(test_split) > 1:
        val_split.append(test_split.pop(0))
    if not test_split and len(val_split) > 1:
        test_split.append(val_split.pop())
    if not test_split and len(train_split) > 1:
        test_split.append(train_split.pop())

    return train_split, val_split, test_split


def prepare_workspace(workspace: Path, overwrite: bool) -> Path:
    dataset_dir = workspace / "dataset"
    if dataset_dir.exists():
        if overwrite:
            shutil.rmtree(dataset_dir)
        else:
            raise FileExistsError(
                f"Dataset directory already exists: {dataset_dir}\nUse --overwrite to rebuild it."
            )
    for split in ("train", "val", "test"):
        (dataset_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    return dataset_dir


def copy_split(samples: Iterable[Sample], images_dir: Path, labels_dir: Path) -> None:
    for sample in samples:
        shutil.copy2(sample.image_path, images_dir / sample.image_path.name)
        shutil.copy2(sample.label_path, labels_dir / sample.label_path.name)


def load_class_names(class_list: Path, required_count: int) -> List[str]:
    names: List[str] = []
    if class_list.exists():
        with class_list.open("r", encoding="utf-8") as fh:
            names = [line.strip() for line in fh if line.strip()]
    if len(names) < required_count:
        # Extend with placeholder class names when the list is shorter than required.
        names.extend(f"class_{idx}" for idx in range(len(names), required_count))
    return names[:required_count]


def write_dataset_yaml(dataset_dir: Path, class_names: Sequence[str]) -> Path:
    yaml_path = dataset_dir / "dataset.yaml"
    data = {
        "path": str(dataset_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(class_names),
        "names": list(class_names),
    }
    with yaml_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, sort_keys=False)
    return yaml_path


def summarize_split(name: str, samples: Sequence[Sample]) -> None:
    total_boxes = 0
    class_counter: Counter[int] = Counter()
    for sample in samples:
        class_counter.update(sample.class_ids)
        total_boxes += len(sample.class_ids)
    print(f"{name:<5} | images={len(samples):4d} | boxes={total_boxes:5d} | classes={dict(class_counter)}")


def resolve_device(cli_device: str | None) -> str:
    if cli_device:
        return cli_device
    if torch.cuda.is_available():
        cuda_devices = torch.cuda.device_count()
        if cuda_devices > 1:
            print(f"Using CUDA (auto-detected). {cuda_devices} GPUs available.")
        else:
            print("Using CUDA (auto-detected).")
        return "cuda"
    print("Warning: CUDA not available, falling back to CPU.")
    return "cpu"


def train_model(
    model_name: str,
    dataset_yaml: Path,
    device: str,
    epochs: int,
    batch_size: int,
    imgsz: int,
    workers: int,
    workspace: Path,
) -> None:
    print(f"Loading model weights: {model_name}")
    model = YOLO(model_name)
    print("Starting training with Ultralytics YOLOv8...")
    model.train(
        data=str(dataset_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch_size,
        workers=workers,
        device=device,
        project=str(workspace / "runs"),
        name="merge_training",
        exist_ok=True,
        save_period=5,
    )


def main() -> None:
    args = parse_args()

    if args.train_split <= 0 or args.train_split >= 1:
        raise ValueError("--train-split must be within (0, 1).")
    if args.val_split < 0 or (args.train_split + args.val_split) >= 1:
        raise ValueError("--val-split must be >= 0 and train+val must be < 1.")

    images_dir = args.base_dir / args.images_dir
    labels_dir = args.base_dir / args.labels_dir

    print(f"Collecting samples from {images_dir} and {labels_dir}")
    samples = collect_samples(images_dir, labels_dir)
    print(f"Found {len(samples)} image/label pairs.")

    random.Random(args.seed).shuffle(samples)
    train_samples, val_samples, test_samples = split_samples(samples, args.train_split, args.val_split)

    dataset_dir = prepare_workspace(args.output_dir, args.overwrite)

    print("Copying files into YOLO dataset structure...")
    copy_split(train_samples, dataset_dir / "images" / "train", dataset_dir / "labels" / "train")
    copy_split(val_samples, dataset_dir / "images" / "val", dataset_dir / "labels" / "val")
    copy_split(test_samples, dataset_dir / "images" / "test", dataset_dir / "labels" / "test")

    all_class_ids = {class_id for sample in samples for class_id in sample.class_ids}
    max_class_id = max(all_class_ids, default=-1)
    class_count = max_class_id + 1
    class_names = load_class_names(args.class_list, class_count)

    dataset_yaml = write_dataset_yaml(dataset_dir, class_names)

    print("\nDataset summary:")
    summarize_split("Train", train_samples)
    summarize_split("Val", val_samples)
    summarize_split("Test", test_samples)
    print(f"Dataset YAML written to: {dataset_yaml}")

    if args.skip_train:
        print("Dataset prepared. Skipping training as requested.")
        return

    device = resolve_device(args.device)
    train_model(
        model_name=args.model,
        dataset_yaml=dataset_yaml,
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        imgsz=args.imgsz,
        workers=args.workers,
        workspace=args.output_dir,
    )


if __name__ == "__main__":
    main()
