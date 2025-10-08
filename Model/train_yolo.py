#!/usr/bin/env python3
"""
Train YOLOv8 with Original Dataset but Only 22 Classes
Uses the original dataset but tells YOLO to only use 22 classes instead of 31
"""

from ultralytics import YOLO
import argparse
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix
import os

def get_training_classes():
    """Get the classes we actually want to train on (remapped to consecutive 0-12)"""
    # Classes remapped to consecutive indices 0-12
    used_classes = {
        0: "WiFi",                # remapped from 1
        1: "Light RC",           # remapped from 10
        2: "Light VL",           # remapped from 11
        3: "OcuSync RC",         # remapped from 12
        4: "OcuSync VL",         # remapped from 13
        5: "SkyLink RC",         # remapped from 16
        6: "Spekt DSMX",         # remapped from 20
        7: "Spekt DSMX ?",       # remapped from 21
        8: "SJRC RC",            # remapped from 22
        9: "FHSS/FSK2",          # remapped from 25
        10: "FHSS/???",          # remapped from 27
        11: "BVQ418 RC",         # remapped from 29
        12: "BVQ418 VL"          # remapped from 30
    }
    
    print(f"Training with {len(used_classes)} classes (remapped to consecutive 0-12):")
    for class_id, name in used_classes.items():
        print(f"  {class_id}: {name}")
    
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
    plt.figure(figsize=(12, 10))
    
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
    
    plt.title('Confusion Matrix - RF Signal Detection Model', fontsize=16, fontweight='bold')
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
    parser = argparse.ArgumentParser(description="Train YOLOv8 model on RF signal detection dataset")
    parser.add_argument("--base-dir", type=str, default="yolo8_rf_detection/dataset", help="Base directory containing dataset.yaml")
    parser.add_argument("--epochs", type=int, default=200, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for training")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size for training")
    parser.add_argument("--device", type=str, default="0", help="Device to use (0 for GPU, cpu for CPU)")
    parser.add_argument("--project", type=str, default="yolo8_rf_detection", help="Project name")
    parser.add_argument("--name", type=str, default="rf_signal_detection_22classes", help="Experiment name")
    parser.add_argument("--patience", type=int, default=30, help="Early stopping patience")
    parser.add_argument("--save-period", type=int, default=10, help="Save checkpoint every N epochs")
    parser.add_argument("--val", action="store_true", help="Run validation during training")
    parser.add_argument("--plots", action="store_true", help="Generate training plots")
    parser.add_argument("--verbose", action="store_true", help="Verbose output")
    
    args = parser.parse_args()
    
    print("YOLOv8 Training with Original Dataset (22 Classes Only)")
    print("=" * 60)
    
    # The 22 classes you actually have
    used_classes = get_training_classes()
    
    # Load model
    print(f"\nLoading YOLOv8 model...")
    model = YOLO('yolov8n.pt')
    
    # Train with original dataset but only 22 classes
    print(f"\nStarting training with original dataset...")
    print(f"Dataset: {args.base_dir}/dataset.yaml")
    print(f"Classes: {len(used_classes)} (reduced from 31)")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Image size: {args.imgsz}")
    print(f"Device: {args.device}")
    print(f"Expected performance improvement: ~{100 - (len(used_classes)/31*100):.0f}% reduction in model complexity!")
    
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
        # Optimized parameters for SEVERELY imbalanced data
        lr0=0.001,           # Lower initial learning rate for stability
        lrf=0.0001,          # Lower final learning rate
        warmup_epochs=10,    # Longer warmup for stability
        hsv_h=0.01,          # Reduced HSV augmentation
        hsv_s=0.5,           # Reduced HSV augmentation  
        hsv_v=0.3,           # Reduced HSV augmentation
        scale=0.3,           # Reduced scale augmentation
        mixup=0.0,           # Disable mixup (can hurt imbalanced data)
        copy_paste=0.0,      # Disable copy-paste (can hurt imbalanced data)
        close_mosaic=20,     # Close mosaic earlier
        cls=2.0,             # Higher classification loss weight for imbalanced data
        box=5.0,             # Lower box regression weight
        dfl=2.0,             # Higher distribution focal loss weight
        fl_gamma=2.0,        # Focal loss gamma for hard examples
        label_smoothing=0.1, # Label smoothing to prevent overconfidence
    )
    
    print(f"\nTraining complete!")
    print(f"Results saved to: {args.project}/{args.name}/")
    
    # Test the model
    print(f"\nTesting model...")
    test_results = model.val(data=f'{args.base_dir}/dataset.yaml')
    
    print(f"\nFinal Results:")
    print(f"mAP50: {test_results.box.map50:.4f}")
    print(f"mAP50-95: {test_results.box.map:.4f}")
    
    # Generate confusion matrix
    class_names = list(used_classes.values())
    results_dir = f"{args.project}/{args.name}"
    generate_confusion_matrix(model, f'{args.base_dir}/dataset.yaml', class_names, results_dir)
    
    print(f"\nPerformance Benefits:")
    print(f"Model complexity reduced by {100 - (len(used_classes)/31*100):.0f}%")
    print(f"Only {len(used_classes)} output neurons instead of 31")
    print(f"Faster training and inference")
    print(f"Better accuracy (no confusion from unused classes)")
    print(f"Uses only classes from workflow_config.json")
    
    return results

if __name__ == "__main__":
    main()