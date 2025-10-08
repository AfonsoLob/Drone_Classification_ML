#!/usr/bin/env python3
"""
Model Evaluation Script for YOLO Detection
Evaluates trained YOLO model performance on test data and generates comprehensive metrics.

Usage:
  python evaluate_model.py --model runs/detect/train/weights/best.pt --data dataset.yaml --output evaluation_results/
  python evaluate_model.py --model best.pt --test-images test/images --test-labels test/labels --output results/
"""

import os
import json
import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from ultralytics import YOLO
import cv2

# Avoid Qt conflicts
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ['QT_PLUGIN_PATH'] = ''


def load_class_names(model_or_file) -> List[str]:
    """Load class names from model or class_list.txt"""
    if hasattr(model_or_file, 'names'):
        return list(model_or_file.names.values())
    
    # Try to load from file
    class_file = Path(model_or_file) if isinstance(model_or_file, str) else Path("class_list.txt")
    if class_file.exists():
        with open(class_file, 'r') as f:
            return [line.strip() for line in f if line.strip() and not line.strip().startswith('#')]
    return []


def create_workflow_to_class_mapping() -> Dict[str, str]:
    """Create mapping from workflow config labels to class_list.txt labels"""
    mapping = {
        # DJI Systems
        "OcuSync RC": "OcuSync RC",
        "OcuSync VL": "OcuSync VL", 
        "Light RC": "Light RC",
        "Light VL": "Light VL",
        "SkyLink RC": "SkyLink RC",
        "SkyLink VL": "SkyLink VL",
        "DroneID": "DroneID",
        "DroneID2": "DroneID2",
        
        # Control Systems
        "Spekt DSMX": "Spekt DSMX",
        "Spekt DSMX ?": "Spekt DSMX ?",
        "SJRC RC": "SJRC RC",
        "Yuneec RC": "Yuneec RC",
        "FHSS/FSK2": "FHSS/FSK2",
        "FHSS/FSK2/MAVLink": "FHSS/FSK2/MAVLink",
        "FHSS/???": "FHSS/???",
        "ExpressLRS": "ExpressLRS",
        "Crossfire": "Crossfire",
        
        # Video Systems
        "Analog Video": "Analog Video",
        
        # Other Systems
        "WiFi": "WiFi",
        "WiFi-DSSS": "WiFi-DSSS",
        "WiFi-10MHz": "WiFi-10MHz",
        "WiFi-5MHz": "WiFi-5MHz",
        "WiFi-4MHz": "WiFi-4MHz",
        "WiFi-2MHz": "WiFi-2MHz",
        "WiFi-1MHz": "WiFi-1MHz",
        "Bluetooth": "Bluetooth",
        "Bluetooth LE": "Bluetooth LE",
        "BVQ418 RC": "BVQ418 RC",
        "BVQ418 VL": "BVQ418 VL",
        "???": "???",
        
        # Numeric folder mappings (from dataset structure)
        "11": "WiFi",  # Parrot Anafi
        "12": "WiFi",  # Parrot Anafi
        "16": "OcuSync RC",  # DJI Matrice 350 RC
        "19": "WiFi",  # Dynamic Parrot Anafi
        "3": "OcuSync VL",  # Mavic 2 Enterprise VL
        "4": "OcuSync RC",  # Mavic 2 Enterprise RC
        "5": "FHSS/???",  # Falcon 8+
        "7": "BVQ418 VL",  # BVQ418 VL/RC
    }
    return mapping


def compute_iou(box1, box2):
    """Compute IoU between two boxes in [x1, y1, x2, y2] format"""
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2
    
    # Intersection area
    inter_x1 = max(x1_min, x2_min)
    inter_y1 = max(y1_min, y2_min)
    inter_x2 = min(x1_max, x2_max)
    inter_y2 = min(y1_max, y2_max)
    
    if inter_x2 < inter_x1 or inter_y2 < inter_y1:
        return 0.0
    
    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    
    # Union area
    box1_area = (x1_max - x1_min) * (y1_max - y1_min)
    box2_area = (x2_max - x2_min) * (y2_max - y2_min)
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0.0


def yolo_to_xyxy(yolo_box, img_width, img_height):
    """Convert YOLO normalized format to [x1, y1, x2, y2] pixel coordinates"""
    x_center, y_center, width, height = yolo_box
    x_center *= img_width
    y_center *= img_height
    width *= img_width
    height *= img_height
    
    x1 = x_center - width / 2
    y1 = y_center - height / 2
    x2 = x_center + width / 2
    y2 = y_center + height / 2
    
    return [x1, y1, x2, y2]


def load_ground_truth_labels(label_path: Path, img_width: int, img_height: int) -> List[Dict]:
    """Load ground truth labels from YOLO format .txt file"""
    labels = []
    if not label_path.exists():
        return labels
    
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                class_id = int(parts[0])
                yolo_box = [float(x) for x in parts[1:5]]
                bbox = yolo_to_xyxy(yolo_box, img_width, img_height)
                labels.append({
                    'class_id': class_id,
                    'bbox': bbox
                })
    return labels


def match_predictions_to_ground_truth(predictions: List[Dict], ground_truths: List[Dict], iou_threshold: float = 0.5) -> Tuple[List, List, List]:
    """Match predictions to ground truth boxes and return TP, FP, FN"""
    true_positives = []
    false_positives = []
    false_negatives = []
    
    matched_gt = set()
    
    # Sort predictions by confidence (highest first)
    predictions = sorted(predictions, key=lambda x: x['confidence'], reverse=True)
    
    for pred in predictions:
        best_iou = 0
        best_gt_idx = -1
        
        for gt_idx, gt in enumerate(ground_truths):
            if gt_idx in matched_gt:
                continue
            
            iou = compute_iou(pred['bbox'], gt['bbox'])
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx
        
        if best_iou >= iou_threshold and best_gt_idx != -1:
            gt = ground_truths[best_gt_idx]
            if pred['class_id'] == gt['class_id']:
                # True positive
                true_positives.append({
                    'pred': pred,
                    'gt': gt,
                    'iou': best_iou
                })
                matched_gt.add(best_gt_idx)
            else:
                # Wrong class
                false_positives.append(pred)
        else:
            # No match or low IoU
            false_positives.append(pred)
    
    # Unmatched ground truths are false negatives
    for gt_idx, gt in enumerate(ground_truths):
        if gt_idx not in matched_gt:
            false_negatives.append(gt)
    
    return true_positives, false_positives, false_negatives


def evaluate_on_dataset(model: YOLO, test_images_dir: Path, test_labels_dir: Path, 
                        confidence_threshold: float = 0.25, iou_threshold: float = 0.5) -> Dict:
    """Evaluate model on test dataset"""
    
    print("Starting evaluation...")
    print(f"Test images directory: {test_images_dir}")
    print(f"Test labels directory: {test_labels_dir}")
    print(f"Confidence threshold: {confidence_threshold}")
    print(f"IoU threshold: {iou_threshold}\n")
    
    # Find all test images
    image_extensions = ['.png', '.jpg', '.jpeg']
    image_files = []
    for ext in image_extensions:
        image_files.extend(list(test_images_dir.glob(f"*{ext}")))
    
    if not image_files:
        print(f"Error: No images found in {test_images_dir}")
        return {}
    
    print(f"Found {len(image_files)} test images\n")
    
    # Load class names and create mapping
    class_names = list(model.names.values())
    num_classes = len(class_names)
    workflow_mapping = create_workflow_to_class_mapping()
    
    # Create reverse mapping from class names to IDs
    class_name_to_id = {name: idx for idx, name in enumerate(class_names)}
    
    # Find the maximum class ID in the dataset to handle any out-of-range class IDs
    max_class_id = num_classes - 1  # Default to expected max
    for image_file in image_files:
        label_file = test_labels_dir / f"{image_file.stem}.txt"
        if label_file.exists():
            with open(label_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        class_id = int(parts[0])
                        max_class_id = max(max_class_id, class_id)
    
    # Ensure confusion matrix is large enough for all class IDs found
    matrix_size = max(num_classes, max_class_id + 1) + 1  # +1 for background/undetected
    confusion_matrix = np.zeros((matrix_size, matrix_size), dtype=int)
    
    print(f"Model has {num_classes} classes")
    print(f"Model class names: {class_names}")
    print(f"Found max class ID in dataset: {max_class_id}")
    print(f"Confusion matrix size: {matrix_size}x{matrix_size}")
    if max_class_id >= num_classes:
        print(f"Warning: Found class IDs beyond model's expected range (0-{num_classes-1})")
    print()
    
    per_class_stats = {i: {'tp': 0, 'fp': 0, 'fn': 0, 'total_gt': 0} for i in range(num_classes)}
    
    all_confidences = []
    all_ious = []
    
    start_time = time.time()
    
    # Process each image
    for idx, image_path in enumerate(image_files, 1):
        if idx % 10 == 0:
            print(f"Processing {idx}/{len(image_files)}...")
        
        # Load image
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        
        img_height, img_width = image.shape[:2]
        
        # Load ground truth
        label_path = test_labels_dir / f"{image_path.stem}.txt"
        ground_truths = load_ground_truth_labels(label_path, img_width, img_height)
        
        # Run prediction
        results = model.predict(str(image_path), conf=confidence_threshold, verbose=False)
        
        predictions = []
        if results and len(results) > 0 and hasattr(results[0], 'boxes') and results[0].boxes is not None:
            boxes = results[0].boxes
            for i in range(len(boxes)):
                bbox = boxes.xyxy[i].cpu().numpy().tolist()
                class_id = int(boxes.cls[i].cpu().numpy())
                confidence = float(boxes.conf[i].cpu().numpy())
                
                predictions.append({
                    'class_id': class_id,
                    'bbox': bbox,
                    'confidence': confidence
                })
        
        # Match predictions to ground truth
        tps, fps, fns = match_predictions_to_ground_truth(predictions, ground_truths, iou_threshold)
        
        # Update confusion matrix and per-class stats
        for tp in tps:
            pred_class = tp['pred']['class_id']
            gt_class = tp['gt']['class_id']
            
            # Map class IDs to valid range if needed
            if pred_class >= num_classes:
                pred_class = num_classes - 1  # Map to last valid class
            if gt_class >= num_classes:
                gt_class = num_classes - 1  # Map to last valid class
                
            confusion_matrix[gt_class][pred_class] += 1
            per_class_stats[pred_class]['tp'] += 1
            all_confidences.append(tp['pred']['confidence'])
            all_ious.append(tp['iou'])
        
        for fp in fps:
            pred_class = fp['class_id']
            
            # Map to valid range if needed
            if pred_class >= num_classes:
                pred_class = num_classes - 1
                
            # Background column (last column)
            confusion_matrix[matrix_size - 1][pred_class] += 1
            if pred_class < num_classes:  # Only count if within expected range
                per_class_stats[pred_class]['fp'] += 1
        
        for fn in fns:
            gt_class = fn['class_id']
            
            # Map to valid range if needed
            if gt_class >= num_classes:
                gt_class = num_classes - 1
                
            # Background row (last row) - undetected
            confusion_matrix[gt_class][matrix_size - 1] += 1
            if gt_class < num_classes:  # Only count if within expected range
                per_class_stats[gt_class]['fn'] += 1
        
        # Count total ground truths per class
        for gt in ground_truths:
            gt_class = gt['class_id']
            if gt_class >= num_classes:
                gt_class = num_classes - 1
            if gt_class < num_classes:  # Only count if within expected range
                per_class_stats[gt_class]['total_gt'] += 1
    
    eval_time = time.time() - start_time
    
    # Calculate metrics
    metrics = calculate_metrics(per_class_stats, confusion_matrix, class_names, all_confidences, all_ious)
    metrics['evaluation_time_s'] = eval_time
    metrics['num_test_images'] = len(image_files)
    metrics['images_per_second'] = len(image_files) / eval_time
    
    print(f"\nEvaluation complete in {eval_time:.2f}s")
    return metrics


def calculate_metrics(per_class_stats: Dict, confusion_matrix: np.ndarray, 
                     class_names: List[str], confidences: List[float], ious: List[float]) -> Dict:
    """Calculate comprehensive metrics from statistics"""
    
    num_classes = len(class_names)
    
    # Per-class metrics
    per_class_metrics = {}
    overall_tp = 0
    overall_fp = 0
    overall_fn = 0
    
    for class_id in range(num_classes):
        stats = per_class_stats[class_id]
        tp = stats['tp']
        fp = stats['fp']
        fn = stats['fn']
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        per_class_metrics[class_names[class_id]] = {
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'true_positives': tp,
            'false_positives': fp,
            'false_negatives': fn,
            'total_ground_truth': stats['total_gt']
        }
        
        overall_tp += tp
        overall_fp += fp
        overall_fn += fn
    
    # Overall metrics
    overall_precision = overall_tp / (overall_tp + overall_fp) if (overall_tp + overall_fp) > 0 else 0
    overall_recall = overall_tp / (overall_tp + overall_fn) if (overall_tp + overall_fn) > 0 else 0
    overall_f1 = 2 * (overall_precision * overall_recall) / (overall_precision + overall_recall) if (overall_precision + overall_recall) > 0 else 0
    
    # mAP approximation (average precision across classes)
    precisions = [m['precision'] for m in per_class_metrics.values()]
    mean_precision = np.mean(precisions) if precisions else 0
    
    # Average IoU
    mean_iou = np.mean(ious) if ious else 0
    
    # Average confidence
    mean_confidence = np.mean(confidences) if confidences else 0
    
    return {
        'overall': {
            'precision': overall_precision,
            'recall': overall_recall,
            'f1_score': overall_f1,
            'mAP': mean_precision,
            'mean_iou': mean_iou,
            'mean_confidence': mean_confidence,
            'total_true_positives': int(overall_tp),
            'total_false_positives': int(overall_fp),
            'total_false_negatives': int(overall_fn),
            'total_detections': int(overall_tp + overall_fp),
            'total_ground_truth': int(overall_tp + overall_fn)
        },
        'per_class': per_class_metrics,
        'confusion_matrix': confusion_matrix.tolist()
    }


def plot_confusion_matrix(confusion_matrix: np.ndarray, class_names: List[str], output_path: Path):
    """Plot and save confusion matrix"""
    
    # Create display names for the actual matrix size
    matrix_size = confusion_matrix.shape[0]
    num_classes = len(class_names)
    
    # Only plot the relevant portion of the confusion matrix
    # Use only the first num_classes x num_classes portion
    cm_to_plot = confusion_matrix[:num_classes, :num_classes]
    
    plt.figure(figsize=(max(12, num_classes), max(10, num_classes)))
    
    # Normalize by row (true labels)
    cm_normalized = cm_to_plot.astype('float')
    row_sums = cm_normalized.sum(axis=1)
    row_sums[row_sums == 0] = 1  # Avoid division by zero
    cm_normalized = cm_normalized / row_sums[:, np.newaxis]
    
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Normalized Count'})
    
    plt.title('Confusion Matrix (Normalized by True Label)', fontsize=14, pad=20)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Confusion matrix saved to: {output_path}")


def plot_confusion_matrix_counts(confusion_matrix: np.ndarray, class_names: List[str], output_path: Path):
    """Plot confusion matrix with raw counts"""
    
    # Create display names for the actual matrix size
    matrix_size = confusion_matrix.shape[0]
    num_classes = len(class_names)
    
    # Only plot the relevant portion of the confusion matrix
    # Use only the first num_classes x num_classes portion
    cm_to_plot = confusion_matrix[:num_classes, :num_classes]
    
    plt.figure(figsize=(max(12, num_classes), max(10, num_classes)))
    
    sns.heatmap(cm_to_plot, annot=True, fmt='d', cmap='YlOrRd',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    
    plt.title('Confusion Matrix (Raw Counts)', fontsize=14, pad=20)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Confusion matrix (counts) saved to: {output_path}")


def plot_per_class_metrics(metrics: Dict, output_path: Path):
    """Plot per-class precision, recall, and F1 scores"""
    
    per_class = metrics['per_class']
    class_names = list(per_class.keys())
    
    precisions = [per_class[c]['precision'] for c in class_names]
    recalls = [per_class[c]['recall'] for c in class_names]
    f1_scores = [per_class[c]['f1_score'] for c in class_names]
    
    x = np.arange(len(class_names))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(max(12, len(class_names) * 0.5), 6))
    
    ax.bar(x - width, precisions, width, label='Precision', color='skyblue')
    ax.bar(x, recalls, width, label='Recall', color='lightcoral')
    ax.bar(x + width, f1_scores, width, label='F1 Score', color='lightgreen')
    
    ax.set_xlabel('Class', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Per-Class Performance Metrics', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.legend()
    ax.set_ylim([0, 1.1])
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Per-class metrics plot saved to: {output_path}")


def print_metrics_summary(metrics: Dict):
    """Print comprehensive metrics summary"""
    
    print("\n" + "="*80)
    print("MODEL EVALUATION RESULTS")
    print("="*80)
    
    overall = metrics['overall']
    
    print("\nOverall Metrics:")
    print(f"  Precision: {overall['precision']:.4f}")
    print(f"  Recall: {overall['recall']:.4f}")
    print(f"  F1 Score: {overall['f1_score']:.4f}")
    print(f"  mAP (mean Average Precision): {overall['mAP']:.4f}")
    print(f"  Mean IoU: {overall['mean_iou']:.4f}")
    print(f"  Mean Confidence: {overall['mean_confidence']:.4f}")
    
    print(f"\nDetection Summary:")
    print(f"  True Positives: {overall['total_true_positives']}")
    print(f"  False Positives: {overall['total_false_positives']}")
    print(f"  False Negatives: {overall['total_false_negatives']}")
    print(f"  Total Detections: {overall['total_detections']}")
    print(f"  Total Ground Truth: {overall['total_ground_truth']}")
    
    print(f"\nPerformance:")
    print(f"  Test images: {metrics['num_test_images']}")
    print(f"  Evaluation time: {metrics['evaluation_time_s']:.2f}s")
    print(f"  Speed: {metrics['images_per_second']:.2f} images/s")
    
    print("\nPer-Class Metrics:")
    print(f"{'Class':<30} {'Precision':<12} {'Recall':<12} {'F1':<12} {'GT':<8}")
    print("-" * 80)
    
    for class_name, class_metrics in metrics['per_class'].items():
        print(f"{class_name:<30} {class_metrics['precision']:<12.4f} "
              f"{class_metrics['recall']:<12.4f} {class_metrics['f1_score']:<12.4f} "
              f"{class_metrics['total_ground_truth']:<8}")
    
    print("="*80)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate YOLO model performance on test data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Evaluate with YOLO dataset.yaml
  python evaluate_model.py --model runs/detect/train/weights/best.pt --data dataset.yaml --output evaluation/
  
  # Evaluate with custom test directories
  python evaluate_model.py --model best.pt --test-images test/images --test-labels test/labels --output results/
  
  # With custom confidence threshold
  python evaluate_model.py --model best.pt --data dataset.yaml --output results/ --confidence 0.3
        """
    )
    
    parser.add_argument("--model", required=True, help="Path to trained YOLO model (.pt)")
    parser.add_argument("--data", help="Path to dataset.yaml (contains test path)")
    parser.add_argument("--test-images", help="Path to test images directory (alternative to --data)")
    parser.add_argument("--test-labels", help="Path to test labels directory (required with --test-images)")
    parser.add_argument("--output", required=True, help="Output directory for results")
    parser.add_argument("--confidence", type=float, default=0.25, help="Confidence threshold (default: 0.25)")
    parser.add_argument("--iou-threshold", type=float, default=0.5, help="IoU threshold for matching (default: 0.5)")
    parser.add_argument("--class-list", help="Path to class_list.txt (optional, uses model classes by default)")
    
    args = parser.parse_args()
    
    # Validate inputs
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Error: Model file not found: {args.model}")
        return
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*80)
    print("YOLO MODEL EVALUATION")
    print("="*80)
    print(f"Model: {args.model}")
    print(f"Output directory: {output_dir}")
    
    # Load model
    print("\nLoading model...")
    model = YOLO(str(model_path))
    class_names = list(model.names.values())
    print(f"Model loaded with {len(class_names)} classes")
    print(f"Classes: {', '.join(class_names)}\n")
    
    # Determine test data location
    if args.test_images and args.test_labels:
        test_images_dir = Path(args.test_images)
        test_labels_dir = Path(args.test_labels)
        
        if not test_images_dir.exists():
            print(f"Error: Test images directory not found: {args.test_images}")
            return
        if not test_labels_dir.exists():
            print(f"Error: Test labels directory not found: {args.test_labels}")
            return
    
    elif args.data:
        # Try to parse dataset.yaml
        import yaml
        data_path = Path(args.data)
        if not data_path.exists():
            print(f"Error: Dataset file not found: {args.data}")
            return
        
        with open(data_path, 'r') as f:
            dataset = yaml.safe_load(f)
        
        # Get test path (or val path as fallback)
        test_path = dataset.get('test') or dataset.get('val')
        if not test_path:
            print("Error: No test or val path found in dataset.yaml")
            return
        
        # Handle relative paths
        if not Path(test_path).is_absolute():
            test_base = data_path.parent / test_path
        else:
            test_base = Path(test_path)
        
        # For YOLO format: images are in images/test, labels are in labels/test
        test_images_dir = test_base
        test_labels_dir = data_path.parent / "labels" / test_path.split('/')[-1]  # e.g., labels/test
        
        if not test_images_dir.exists():
            print(f"Error: Test images directory not found: {test_images_dir}")
            return
        if not test_labels_dir.exists():
            print(f"Error: Test labels directory not found: {test_labels_dir}")
            return
    
    else:
        print("Error: Either --data or both --test-images and --test-labels are required")
        return
    
    # Run evaluation
    metrics = evaluate_on_dataset(
        model, 
        test_images_dir, 
        test_labels_dir,
        confidence_threshold=args.confidence,
        iou_threshold=args.iou_threshold
    )
    
    if not metrics:
        print("Evaluation failed")
        return
    
    # Save metrics to JSON
    metrics_file = output_dir / "evaluation_metrics.json"
    with open(metrics_file, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics saved to: {metrics_file}")
    
    # Plot confusion matrix
    confusion_matrix = np.array(metrics['confusion_matrix'])
    plot_confusion_matrix(confusion_matrix, class_names, output_dir / "confusion_matrix_normalized.png")
    plot_confusion_matrix_counts(confusion_matrix, class_names, output_dir / "confusion_matrix_counts.png")
    
    # Plot per-class metrics
    plot_per_class_metrics(metrics, output_dir / "per_class_metrics.png")
    
    # Print summary
    print_metrics_summary(metrics)
    
    print(f"\nAll results saved to: {output_dir}")
    print("\nEvaluation complete!")


if __name__ == "__main__":
    main()

