#!/usr/bin/env python3
"""
Generate a confusion matrix for a trained YOLO model.

This script runs Ultralytics validation on the requested split, restricts the
evaluation to classes actually present in that split's labels, and saves both
normalized and count confusion matrices.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import yaml
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a confusion matrix from a YOLO model and dataset split."
    )
    parser.add_argument("--model", required=True, help="Path to the trained YOLO weights (.pt).")
    parser.add_argument(
        "--data",
        required=True,
        help="Path to dataset YAML describing train/val/test splits (e.g. dataset.yaml).",
    )
    parser.add_argument(
        "--split",
        choices=("train", "val", "test"),
        default="test",
        help="Dataset split to evaluate (default: test).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/confusion_matrix"),
        help="Directory to write confusion matrix images and data.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device to run evaluation on (e.g. 'cuda', 'cuda:0', 'cpu'). Auto if omitted.",
    )
    parser.add_argument(
        "--min-instance-threshold",
        type=int,
        default=1,
        help="Drop classes whose combined gt+pred counts are below this threshold (default: 1).",
    )
    return parser.parse_args()


def load_dataset_config(dataset_yaml: Path) -> Dict:
    with dataset_yaml.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid dataset YAML: {dataset_yaml}")
    return data


def resolve_split_paths(dataset: Dict, dataset_yaml: Path, split: str) -> Tuple[Path, Path]:
    base_path = dataset.get("path")
    if base_path:
        dataset_root = Path(base_path)
    else:
        dataset_root = dataset_yaml.parent

    split_images = dataset.get(split)
    if not split_images:
        raise ValueError(f"Dataset YAML {dataset_yaml} is missing '{split}' entry.")

    images_dir = dataset_root / split_images
    labels_dir = images_dir.parent.parent / "labels" / images_dir.name
    return images_dir, labels_dir


def collect_used_class_ids(label_dir: Path) -> List[int]:
    if not label_dir.exists():
        raise FileNotFoundError(f"Label directory does not exist: {label_dir}")

    used: Set[int] = set()
    for label_file in label_dir.glob("*.txt"):
        with label_file.open("r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                try:
                    class_id = int(float(parts[0]))
                except ValueError:
                    continue
                if class_id >= 0:
                    used.add(class_id)
    return sorted(used)


def filter_classes_by_activity(
    confusion_matrix: np.ndarray,
    class_names: Sequence[str],
    min_threshold: int,
    background_index: int | None = None,
) -> Tuple[np.ndarray, List[str]]:
    if confusion_matrix.size == 0:
        return confusion_matrix, list(class_names)

    keep_indices: List[int] = []
    for idx in range(confusion_matrix.shape[0]):
        if background_index is not None and idx == background_index:
            keep_indices.append(idx)
            continue
        row_sum = confusion_matrix[idx, :].sum()
        col_sum = confusion_matrix[:, idx].sum()
        if (row_sum + col_sum) >= min_threshold:
            keep_indices.append(idx)

    if len(keep_indices) == confusion_matrix.shape[0]:
        return confusion_matrix, list(class_names)

    filtered_matrix = confusion_matrix[np.ix_(keep_indices, keep_indices)]
    filtered_names = [class_names[i] for i in keep_indices]
    return filtered_matrix, filtered_names


def plot_confusion_matrix(
    cm: np.ndarray,
    labels: Sequence[str],
    output_path: Path,
    normalize: bool,
    accuracy: float | None = None,
) -> None:
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            cm_display = np.divide(cm, row_sums, where=row_sums != 0)
        title = "Confusion Matrix (Normalized)"
        fmt = ".2f"
        cmap = "Blues"
    else:
        cm_display = np.asarray(cm, dtype=np.float64)
        title = "Confusion Matrix (Counts)"
        fmt = ".0f"
        cmap = "Purples"

    if accuracy is not None:
        title = f"{title}\nAccuracy: {accuracy:.3f}"

    plt.figure(figsize=(max(6, len(labels) * 0.5), max(5, len(labels) * 0.5)))
    sns.heatmap(
        cm_display,
        annot=True,
        fmt=fmt,
        xticklabels=labels,
        yticklabels=labels,
        cmap=cmap,
        cbar=True,
        square=True,
        linewidths=0.5,
        linecolor="gray",
    )
    plt.title(title)
    plt.ylabel("Ground Truth")
    plt.xlabel("Predicted")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def save_confusion_data(
    cm: np.ndarray,
    class_names: Sequence[str],
    accuracy: float,
    output_path: Path,
) -> None:
    data = {
        "class_names": list(class_names),
        "confusion_matrix": cm.tolist(),
        "total": int(cm.sum()),
        "accuracy": accuracy,
    }
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)


def main() -> None:
    args = parse_args()
    model_path = Path(args.model)
    dataset_yaml = Path(args.data)
    output_dir = args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    if not model_path.exists():
        raise FileNotFoundError(f"Model weights not found: {model_path}")
    if not dataset_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {dataset_yaml}")

    dataset_cfg = load_dataset_config(dataset_yaml)
    dataset_names = dataset_cfg.get("names", [])
    if not dataset_names:
        raise ValueError("Dataset YAML must include class 'names'.")

    _, labels_dir = resolve_split_paths(dataset_cfg, dataset_yaml, args.split)
    used_classes = collect_used_class_ids(labels_dir)
    if not used_classes:
        raise RuntimeError(f"No class labels found in {labels_dir}")

    print(f"Evaluating split '{args.split}' with {len(used_classes)} active classes.")
    active_class_labels = [f"{idx} {dataset_names[idx]}" for idx in used_classes]
    print("Active classes:")
    for label in active_class_labels:
        print(f"  {label}")

    model = YOLO(str(model_path))
    val_kwargs = {
        "data": str(dataset_yaml),
        "split": args.split,
        "classes": used_classes,
        "project": str(output_dir),
        "name": f"ultralytics_{args.split}",
        "exist_ok": True,
    }
    if args.device:
        val_kwargs["device"] = args.device

    results = model.val(**val_kwargs)

    confusion = None
    if hasattr(results, "confusion_matrix") and results.confusion_matrix is not None:
        confusion = results.confusion_matrix.matrix
    elif isinstance(results, list) and results and hasattr(results[0], "confusion_matrix"):
        confusion = results[0].confusion_matrix

    if confusion is None:
        raise RuntimeError("Ultralytics results did not include a confusion matrix.")

    cm_array = np.asarray(confusion, dtype=np.float64)
    if cm_array.ndim != 2:
        raise ValueError("Confusion matrix has unexpected dimensions.")

    num_dataset_classes = len(dataset_names)

    if cm_array.shape[0] == len(used_classes):
        class_labels = [f"{idx} {dataset_names[idx]}" for idx in used_classes]
        background_index = None
    elif cm_array.shape[0] == len(used_classes) + 1:
        class_labels = [f"{idx} {dataset_names[idx]}" for idx in used_classes] + ["bg background"]
        background_index = len(class_labels) - 1
    elif cm_array.shape[0] == num_dataset_classes:
        cm_array = cm_array[np.ix_(used_classes, used_classes)]
        class_labels = [f"{idx} {dataset_names[idx]}" for idx in used_classes]
        background_index = None
    elif cm_array.shape[0] == num_dataset_classes + 1:
        bg_idx = cm_array.shape[0] - 1
        idx_with_bg = used_classes + [bg_idx]
        cm_array = cm_array[np.ix_(idx_with_bg, idx_with_bg)]
        class_labels = [f"{idx} {dataset_names[idx]}" for idx in used_classes] + ["bg background"]
        background_index = len(class_labels) - 1
    else:
        raise ValueError(
            "Confusion matrix dimensions do not match dataset classes or requested subset: "
            f"matrix shape={cm_array.shape}, used_classes={len(used_classes)}, dataset_classes={num_dataset_classes}"
        )

    cm_filtered, filtered_names = filter_classes_by_activity(
        cm_array, class_labels, args.min_instance_threshold, background_index=background_index
    )

    total_entries = cm_filtered.sum()
    accuracy = float(np.trace(cm_filtered) / total_entries) if total_entries > 0 else 0.0

    norm_path = output_dir / f"confusion_matrix_{args.split}_normalized.png"
    count_path = output_dir / f"confusion_matrix_{args.split}_counts.png"
    data_path = output_dir / f"confusion_matrix_{args.split}.json"

    plot_confusion_matrix(cm_filtered, filtered_names, norm_path, normalize=True, accuracy=accuracy)
    plot_confusion_matrix(cm_filtered, filtered_names, count_path, normalize=False, accuracy=accuracy)
    save_confusion_data(cm_filtered, filtered_names, accuracy, data_path)

    print(f"Confusion matrices saved to {output_dir}")
    print(f"  Normalized: {norm_path}")
    print(f"  Counts:     {count_path}")
    print(f"  Data JSON:  {data_path}")


if __name__ == "__main__":
    main()
