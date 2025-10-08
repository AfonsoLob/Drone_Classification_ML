#!/usr/bin/env python3
"""
Train YOLOv8 Day 1 - Multi-class (Numeric Folders: 3, 4, 5, 7, 11, 12, 16, 19)
Trains on all distinct signal types from numeric folders
"""

from ultralytics import YOLO
import argparse
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix
import os

def get_training_classes():
    """Get the classes for Day 1 training (all signals from numeric folders)"""
    # Map based on workflow config for numeric folders
    used_classes = {
        0: "WiFi",              # Folders 11, 12, 19 - Parrot Anafi
        1: "OcuSync VL",        # Folders 3, 4 - Mavic 2 Enterprise VL
        2: "OcuSync RC",        # Folders 3, 4, 16 - Mavic 2 Enterprise RC + Matrice 350 RC
        3: "FHSS",              # Folder 5 - Falcon 8+
        4: "BVQ418 VL",         # Folder 7 - BVQ418 VL
        5: "BVQ418 RC",         # Folder 7 - BVQ418 RC
    }
    
    print(f"Training with {len(used_classes)} classes (Day 1 - Numeric folders):")
    for class_id, name in used_classes.items():
        print(f"  {class_id}: {name}")
    
    print("\nFolder mapping:")
    print("  Folders 3, 4: OcuSync VL + OcuSync RC (Mavic 2 Enterprise)")
    print("  Folder 5: FHSS (Falcon 8+)")
    print("  Folder 7: BVQ418 VL + BVQ418 RC")
    print("  Folders 11, 12, 19: WiFi (Parrot Anafi)")
    print("  Folder 16: OcuSync RC (DJI Matrice 350)")
    
    return used_classes


def generate_confusion_matrix(model, dataset_path, class_names, save_path):
    """Generate and save confusion matrix"""
    print(f"\nGenerating confusion matrix...")
    
    # Run validation to get predictions
    results = model.val(data=dataset_path, save_json=True, plots=True)
    
    # Get the confusion matrix from results
    if hasattr(results, 'confusion_matrix') and results.confusion_matrix is not None:
        cm = results.confusion_matrix.matrix
    else:
        print("Warning: Could not extract confusion matrix from validation results")
        return
    
    # Create the confusion matrix plot
    plt.figure(figsize=(14, 12))
    
    # Normalize the confusion matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Create heatmap
    sns.heatmap(cm_normalized, 
                annot=True, 
                fmt='.2f', 
                cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names,
                cbar_kws={'label': 'Normalized Count'})
    
    plt.title('Confusion Matrix - Day 1 Multi-Class Signal Detection', fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Class', fontsize=12)
    plt.ylabel('True Class', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    # Save the confusion matrix
    confusion_matrix_path = os.path.join(save_path, 'confusion_matrix.png')
    plt.savefig(confusion_matrix_path, dpi=300, bbox_inches='tight')
    print(f"Confusion matrix saved to: {confusion_matrix_path}")
    
    # Also save raw confusion matrix data
    cm_data_path = os.path.join(save_path, 'confusion_matrix_data.txt')
    with open(cm_data_path, 'w') as f:
        f.write("Confusion Matrix (Raw Counts):\n")
        f.write("Rows = True Class, Columns = Predicted Class\n\n")
        f.write("Class Names:\n")
        for i, name in enumerate(class_names):
            f.write(f"{i}: {name}\n")
        f.write("\nConfusion Matrix:\n")
        np.savetxt(f, cm, fmt='%d', delimiter='\t')
        
        f.write("\n\nConfusion Matrix (Normalized):\n")
        np.savetxt(f, cm_normalized, fmt='%.3f', delimiter='\t')
    
    print(f"Confusion matrix data saved to: {cm_data_path}")
    
    # Print summary statistics
    print(f"\nConfusion Matrix Summary:")
    print(f"Total predictions: {cm.sum()}")
    print(f"Correct predictions: {np.trace(cm)}")
    print(f"Overall accuracy: {np.trace(cm) / cm.sum():.3f}")
    
    # Per-class accuracy
    print(f"\nPer-class accuracy:")
    for i, class_name in enumerate(class_names):
        if cm[i].sum() > 0:
            accuracy = cm[i, i] / cm[i].sum()
            print(f"  {class_name}: {accuracy:.3f} ({cm[i, i]}/{cm[i].sum()})")
        else:
            print(f"  {class_name}: N/A (no true samples)")
    
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 Day 1 multi-class model on signals from numeric folders")
    parser.add_argument("--base-dir", type=str, default="output_merged_signal_day1", help="Base directory containing dataset.yaml")
    parser.add_argument("--epochs", type=int, default=200, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for training")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size for training")
    parser.add_argument("--device", type=str, default="0", help="Device to use (0 for GPU, cpu for CPU)")
    parser.add_argument("--project", type=str, default="yolo8_rf_detection", help="Project name")
    parser.add_argument("--name", type=str, default="rf_signal_detection_day1_multiclass", help="Experiment name")
    parser.add_argument("--patience", type=int, default=30, help="Early stopping patience")
    parser.add_argument("--save-period", type=int, default=10, help="Save checkpoint every N epochs")
    parser.add_argument("--val", action="store_true", help="Run validation during training")
    parser.add_argument("--plots", action="store_true", help="Generate training plots")
    parser.add_argument("--verbose", action="store_true", help="Verbose output")
    
    args = parser.parse_args()
    
    print("YOLOv8 Training Day 1 - Multi-Class (Numeric Folders: 3, 4, 5, 7, 11, 12, 16, 19)")
    print("=" * 80)
    
    # The classes for Day 1
    used_classes = get_training_classes()
    
    # Load model
    print(f"\nLoading YOLOv8 model...")
    model = YOLO('yolov8n.pt')
    
    # Train with Day 1 dataset
    print(f"\nStarting Day 1 multi-class training...")
    print(f"Dataset: {args.base_dir}/dataset.yaml")
    print(f"Classes: {len(used_classes)}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Image size: {args.imgsz}")
    print(f"Device: {args.device}")
    
    results = model.train(
        data=f'{args.base_dir}/dataset.yaml',
        epochs=args.epochs,
        batch=args.batch_size,
        imgsz=args.imgsz,
        device=args.device,
        project=args.project,
        name=args.name,
        save=True,
        plots=args.plots,
        val=args.val,
        patience=args.patience,
        save_period=args.save_period,
        verbose=args.verbose,
        # Optimized parameters for multi-class RF signal detection
        lr0=0.001,           # Lower initial learning rate for stability
        lrf=0.0001,          # Lower final learning rate
        warmup_epochs=10,    # Longer warmup for stability
        hsv_h=0.01,          # Reduced HSV augmentation
        hsv_s=0.5,           # Reduced HSV augmentation  
        hsv_v=0.3,           # Reduced HSV augmentation
        scale=0.3,           # Reduced scale augmentation
        mixup=0.0,           # Disable mixup
        copy_paste=0.0,      # Disable copy-paste
        close_mosaic=20,     # Close mosaic earlier
        cls=2.5,             # Higher classification loss weight for multi-class
        box=5.0,             # Box regression weight
        dfl=2.0,             # Distribution focal loss weight
    )
    
    print(f"\nDay 1 multi-class training complete!")
    print(f"Results saved to: {args.project}/{args.name}/")
    
    # Test the model
    print(f"\nTesting Day 1 multi-class model...")
    test_results = model.val(data=f'{args.base_dir}/dataset.yaml')
    
    print(f"\nFinal Results:")
    print(f"mAP50: {test_results.box.map50:.4f}")
    print(f"mAP50-95: {test_results.box.map:.4f}")
    
    # Generate confusion matrix
    class_names = list(used_classes.values())
    results_dir = f"{args.project}/{args.name}"
    generate_confusion_matrix(model, f'{args.base_dir}/dataset.yaml', class_names, results_dir)
    
    print(f"\nDay 1 Multi-Class Training Summary:")
    print(f"Trained on: Numeric folders (3, 4, 5, 7, 11, 12, 16, 19)")
    print(f"Classes: {len(used_classes)}")
    for class_id, name in used_classes.items():
        print(f"  - {name}")
    print(f"Model complexity: Multi-class detection")
    print(f"Use case: Comprehensive RF signal classification")
    
    return results

if __name__ == "__main__":
    main()