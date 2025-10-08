#!/usr/bin/env python3
"""
Train YOLOv8 Detection Model on RF Signal Dataset
Uses mixed spectrogram images and their corresponding YOLO labels with bounding boxes
"""

import os
import shutil
import random
import yaml
from pathlib import Path
from ultralytics import YOLO
import torch
import glob

def collect_images_labels_from_subfolders(base_dir):
    """
    Collect all images and labels from drone subfolders in data_dev_gt
    
    Args:
        base_dir: Base directory containing drone subfolders (e.g., outputs/data_dev_gt)
    
    Returns:
        List of tuples (image_path, label_path, drone_class)
    """
    base_path = Path(base_dir)
    data_pairs = []
    
    # Find all drone folders
    drone_folders = [d for d in base_path.iterdir() if d.is_dir()]
    
    print(f"Found {len(drone_folders)} drone folders:")
    for folder in drone_folders:
        print(f"  - {folder.name}")
    
    for drone_folder in drone_folders:
        drone_class = drone_folder.name
        images_dir = drone_folder / "images"
        labels_dir = drone_folder / "labels"
        
        if not images_dir.exists() or not labels_dir.exists():
            print(f"Warning: Skipping {drone_class} - missing images or labels directory")
            continue
        
        # Get all image files
        image_files = list(images_dir.glob("*.png"))
        
        for img_path in image_files:
            label_path = labels_dir / f"{img_path.stem}.txt"
            if label_path.exists():
                data_pairs.append((img_path, label_path, drone_class))
        
        print(f"  {drone_class}: {len(image_files)} images found")
    
    print(f"\nTotal image-label pairs: {len(data_pairs)}")
    return data_pairs

def create_detection_dataset(base_dir, output_dir, train_split=0.7, val_split=0.15):
    """
    Create YOLOv8 detection dataset from groundtruth generator output
    
    Args:
        base_dir: Base directory containing drone subfolders (e.g., outputs/data_dev_gt)
        output_dir: Output directory for organized dataset
        train_split: Fraction of data to use for training (default: 0.7)
        val_split: Fraction of data to use for validation (default: 0.15)
        # Test split will be 1 - train_split - val_split (default: 0.15)
    """
    
    # Create output directory structure for detection
    train_images_dir = Path(output_dir) / "images" / "train"
    val_images_dir = Path(output_dir) / "images" / "val"
    test_images_dir = Path(output_dir) / "images" / "test"
    
    train_labels_dir = Path(output_dir) / "labels" / "train"
    val_labels_dir = Path(output_dir) / "labels" / "val"
    test_labels_dir = Path(output_dir) / "labels" / "test"
    
    # Create directories
    for dir_path in [train_images_dir, val_images_dir, test_images_dir, 
                    train_labels_dir, val_labels_dir, test_labels_dir]:
        dir_path.mkdir(parents=True, exist_ok=True)
    
    # Collect all images and labels from subfolders
    data_pairs = collect_images_labels_from_subfolders(base_dir)
    
    if not data_pairs:
        print("Error: No image-label pairs found!")
        return [], 0
    
    # Auto-detect classes from folder names
    classes = sorted(set(drone_class for _, _, drone_class in data_pairs))
    print(f"\nAuto-detected {len(classes)} classes: {classes}")
    
    # Create class mapping
    class_to_id = {cls: idx for idx, cls in enumerate(classes)}
    
    # Save class list
    class_list_path = Path("class_list.txt")
    with open(class_list_path, 'w') as f:
        f.write("# Auto-generated class list from data_dev_gt\n")
        for cls in classes:
            f.write(f"{cls}\n")
    print(f"Saved class list to {class_list_path}")
    
    # Get just the image paths for shuffling
    image_files = [img for img, _, _ in data_pairs]
    print(f"Found {len(image_files)} images")
    
    # Shuffle and split data (70-15-15 split)
    random.shuffle(data_pairs)
    train_idx = int(len(data_pairs) * train_split)
    val_idx = int(len(data_pairs) * (train_split + val_split))
    
    train_pairs = data_pairs[:train_idx]
    val_pairs = data_pairs[train_idx:val_idx]
    test_pairs = data_pairs[val_idx:]
    
    print(f"Training images: {len(train_pairs)} ({train_split*100:.0f}%)")
    print(f"Validation images: {len(val_pairs)} ({val_split*100:.0f}%)")
    print(f"Test images: {len(test_pairs)} ({(1-train_split-val_split)*100:.0f}%)")
    
    # Process training files
    for img_path, label_path, drone_class in train_pairs:
        # Copy image and label to training directories
        shutil.copy2(img_path, train_images_dir / img_path.name)
        shutil.copy2(label_path, train_labels_dir / f"{img_path.stem}.txt")
    
    # Process validation files
    for img_path, label_path, drone_class in val_pairs:
        # Copy image and label to validation directories
        shutil.copy2(img_path, val_images_dir / img_path.name)
        shutil.copy2(label_path, val_labels_dir / f"{img_path.stem}.txt")
    
    # Process test files
    for img_path, label_path, drone_class in test_pairs:
        # Copy image and label to test directories
        shutil.copy2(img_path, test_images_dir / img_path.name)
        shutil.copy2(label_path, test_labels_dir / f"{img_path.stem}.txt")
    
    print("\nDataset preparation complete!")
    print(f"Training images: {len(list(train_images_dir.glob('*.png')))}")
    print(f"Training labels: {len(list(train_labels_dir.glob('*.txt')))}")
    print(f"Validation images: {len(list(val_images_dir.glob('*.png')))}")
    print(f"Validation labels: {len(list(val_labels_dir.glob('*.txt')))}")
    print(f"Test images: {len(list(test_images_dir.glob('*.png')))}")
    print(f"Test labels: {len(list(test_labels_dir.glob('*.txt')))}")
    
    return classes, len(classes)

def extract_class_from_label(label_path, classes):
    """
    Extract the most frequent class from YOLO label file
    Maps YOLO class IDs to drone types based on the mixed signal content
    """
    try:
        with open(label_path, 'r') as f:
            lines = f.readlines()
        
        if not lines:
            return None
        
        # Count class occurrences
        class_counts = {}
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 5:  # YOLO format: class_id x y w h
                class_id = int(parts[0])
                class_counts[class_id] = class_counts.get(class_id, 0) + 1
        
        if not class_counts:
            return None
        
        # Map YOLO class IDs to class names from class_list.txt
        # This creates a direct mapping: class_id -> class_name from class_list.txt
        # YOLO class IDs are 0-based, so we map 0->classes[0], 1->classes[1], etc.
        drone_type_mapping = {}
        for i, class_name in enumerate(classes):
            drone_type_mapping[i] = class_name
            
        # Get the most frequent class ID
        most_frequent_class_id = max(class_counts, key=class_counts.get)
        
        # Map to drone type
        if most_frequent_class_id in drone_type_mapping:
            return drone_type_mapping[most_frequent_class_id]
        else:
            # Default to WLtoys for unknown classes
            return "WLtoys4168c7053d0bde66ae70a1c77625ce587b399fe44a9d7e7950d1c09355b1f460f539190c67d244a4a7bf24cd99dbf28c4fe8aa515e0174e1974a30085b04a61f"
        
    except Exception as e:
        print(f"Error processing {label_path}: {e}")
        return None

def create_dataset_yaml(output_dir, classes):
    """Create dataset.yaml for YOLOv8 detection"""
    
    # Create dataset.yaml for detection
    dataset_yaml = {
        'path': str(Path(output_dir).absolute()),
        'train': 'images/train',
        'val': 'images/val', 
        'test': 'images/test',
        'nc': len(classes),  # number of classes
        'names': classes
    }
    
    # Save dataset.yaml
    yaml_path = Path(output_dir) / "dataset.yaml"
    with open(yaml_path, 'w') as f:
        yaml.dump(dataset_yaml, f, default_flow_style=False)
    
    print(f"Created dataset.yaml at {yaml_path}")
    print(f"Classes: {classes}")
    print(f"Number of classes: {len(classes)}")
    
    return str(yaml_path), len(classes)

def train_rf_detection_model(dataset_yaml, epochs=200, batch_size=16, imgsz=640, num_classes=None):
    """
    Train YOLOv8 detection model on RF signal dataset
    """
    
    # Check if CUDA is available
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load YOLOv8 detection model (will download if not found)
    print("Loading YOLOv8n model...")
    model = YOLO('yolov8n.pt')  # nano version for faster training
    
    if not os.path.exists(dataset_yaml):
        print(f"Dataset YAML not found at {dataset_yaml}")
        return False
    
    # Training parameters for detection
    training_args = {
        'data': dataset_yaml,  # Use YAML file for detection
        'epochs': epochs,
        'imgsz': imgsz,
        'batch': batch_size,
        'device': device,
        'workers': 4,
        'project': 'yolo8_rf_detection',
        'name': 'rf_signal_detection',
        'save_period': 10,  # Save checkpoint every 10 epochs
        'patience': 20,     # Early stopping patience
        'lr0': 0.01,        # Initial learning rate
        'lrf': 0.01,        # Final learning rate
        'momentum': 0.937,
        'weight_decay': 0.0005,
        'warmup_epochs': 3,
        'warmup_momentum': 0.8,
        'warmup_bias_lr': 0.1,
        'hsv_h': 0.015,     # HSV augmentation
        'hsv_s': 0.7,
        'hsv_v': 0.4,
        'degrees': 0.0,     # Rotation
        'translate': 0.1,   # Translation
        'scale': 0.5,       # Scale
        'shear': 0.0,       # Shear
        'perspective': 0.0,   # Perspective
        'flipud': 0.0,      # Flip up-down
        'fliplr': 0.5,      # Flip left-right
        'mosaic': 1.0,      # Mosaic augmentation
        'mixup': 0.0,       # Mixup augmentation
        'copy_paste': 0.0,  # Copy-paste augmentation
        'optimizer': 'AdamW',  # Optimizer
        'close_mosaic': 10,  # Disable mosaic for last 10 epochs
    }
    
    print("Starting YOLOv8 detection training...")
    print(f"Dataset: {dataset_yaml}")
    print(f"Epochs: {training_args['epochs']}")
    print(f"Batch size: {training_args['batch']}")
    print(f"Image size: {training_args['imgsz']}")
    
    # Start training
    try:
        results = model.train(**training_args)
        
        print("\n" + "="*50)
        print("TRAINING COMPLETED SUCCESSFULLY!")
        print("="*50)
        
        # Print training results
        if hasattr(results, 'results_dict'):
            print(f"Best mAP50: {results.results_dict.get('metrics/mAP50(B)', 'N/A')}")
            print(f"Best mAP50-95: {results.results_dict.get('metrics/mAP50-95(B)', 'N/A')}")
        
        # Save model info
        model_info = {
            'model_name': 'YOLOv8n',
            'dataset': 'RF Signal Detection',
            'classes': num_classes if num_classes else 'unknown',
            'epochs': training_args['epochs'],
            'batch_size': training_args['batch'],
            'image_size': training_args['imgsz'],
            'device': device
        }
        
        with open('yolo8_rf_detection/model_info.yaml', 'w') as f:
            yaml.dump(model_info, f, default_flow_style=False)
        
        print(f"\nModel saved to: yolo8_rf_detection/rf_signal_detection/")
        print(f"Model info saved to: yolo8_rf_detection/model_info.yaml")
        
        # Generate confusion matrix from training results
        print("\n Generating confusion matrix from training results...")
        generate_training_confusion_matrix(results, num_classes)
        
    except Exception as e:
        print(f"Training failed with error: {e}")
        return False
    
    return True

def generate_training_confusion_matrix(results, num_classes):
    """
    Generate confusion matrix from training results
    """
    try:
        import matplotlib
        matplotlib.use('Agg')  # Use non-interactive backend
        import matplotlib.pyplot as plt
        import seaborn as sns
        from sklearn.metrics import confusion_matrix
        import numpy as np
        
        # Check if confusion matrix data is available in results
        if hasattr(results, 'confusion_matrix') and results.confusion_matrix is not None:
            cm = results.confusion_matrix
            
            # Create figure
            plt.figure(figsize=(12, 10))
            
            # Plot confusion matrix
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       cbar_kws={'label': 'Number of Predictions'})
            
            plt.title('YOLOv8 RF Signal Detection Confusion Matrix', fontsize=16, fontweight='bold')
            plt.xlabel('Predicted Class', fontsize=12)
            plt.ylabel('True Class', fontsize=12)
            
            # Add statistics
            total_samples = np.sum(cm)
            correct_predictions = np.trace(cm)
            accuracy = correct_predictions / total_samples if total_samples > 0 else 0
            
            plt.figtext(0.02, 0.02, f'Total Samples: {total_samples}\nCorrect Predictions: {correct_predictions}\nAccuracy: {accuracy:.3f}', 
                       fontsize=10, bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
            
            # Save confusion matrix
            output_path = 'yolo8_rf_detection/training_confusion_matrix.png'
            plt.tight_layout()
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f" Confusion matrix saved to: {output_path}")
            print(f" Accuracy: {accuracy:.3f}")
            
        else:
            print(" Confusion matrix data not available in training results")
            
    except Exception as e:
        print(f" Error generating confusion matrix: {e}")

def validate_model(model_path=None):
    """
    Validate the trained model
    """
    if model_path is None:
        model_path = "yolo8_rf_detection/rf_signal_detection/weights/best.pt"
    
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        return
    
    print(f"Loading model from {model_path}")
    model = YOLO(model_path)
    
    # Validate on test set
    dataset_yaml = "yolo8_rf_detection/dataset/dataset.yaml"
    results = model.val(data=dataset_yaml)
    
    print("\nValidation Results:")
    print(f"mAP50: {results.box.map50:.3f}")
    print(f"mAP50-95: {results.box.map:.3f}")
    
    return results

def main(base_dir="outputs/data_dev_gt", epochs=100, batch_size=16, imgsz=640):
    """Main function"""
    print("🚁 YOLOv8 RF Signal Detection Training")
    print("=" * 50)
    
    # Set random seed for reproducibility
    random.seed(42)
    
    # Paths - use groundtruth generator output
    output_dir = "yolo8_rf_detection/dataset"
    
    # Check if input directory exists
    if not os.path.exists(base_dir):
        print(f"❌ Base directory not found: {base_dir}")
        print(f"   Please run groudtruth_generator.py first to generate training data")
        return
    
    # Create detection dataset and auto-detect classes
    print("📊 Creating detection dataset...")
    classes, num_classes = create_detection_dataset(base_dir, output_dir)
    
    if not classes:
        print("❌ No classes detected. Cannot proceed with training.")
        return
    
    # Create dataset YAML
    dataset_yaml, num_classes = create_dataset_yaml(output_dir, classes)
    
    # Start training
    print("\n🚀 Starting training...")
    success = train_rf_detection_model(
        dataset_yaml, 
        epochs=epochs,
        batch_size=batch_size,
        imgsz=imgsz,
        num_classes=num_classes
    )
    
    if success:
        print("\n Training completed successfully!")
        print("\nNext steps:")
        print("1. Check the training results in yolo8_rf_detection/rf_signal_detection/")
        print("2. Use the best.pt model for inference")
        print("3. Run validation with: python train_yolo8_rf_classification.py --validate")
    else:
        print("\n Training failed. Please check the error messages above.")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train YOLOv8 RF Signal Detection')
    parser.add_argument('--validate', action='store_true', help='Validate the trained model')
    parser.add_argument('--model-path', type=str, help='Path to model for validation')
    parser.add_argument('--base-dir', type=str, default='outputs/data_dev_gt', 
                        help='Base directory containing drone subfolders (default: outputs/data_dev_gt)')
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size for training')
    parser.add_argument('--imgsz', type=int, default=640, help='Image size for training')
    
    args = parser.parse_args()
    
    if args.validate:
        validate_model(args.model_path)
    else:
        main(
            base_dir=args.base_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            imgsz=args.imgsz
        )
