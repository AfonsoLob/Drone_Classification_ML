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

def get_training_classes():
    """Get the classes we actually want to train on (from workflow config)"""
    # Only the classes that actually exist in our data
    classes = [
        "Light RC",      # Class 0
        "Light VL",      # Class 1  
        "OcuSync RC",    # Class 2
        "OcuSync VL",    # Class 3
        "SkyLink RC",    # Class 4
        "Spekt DSMX",    # Class 5
        "Spekt DSMX ?",  # Class 6
        "SJRC RC",       # Class 7
        "FHSS/FSK2",     # Class 8
        "FHSS/???",      # Class 9
        "BVQ418 RC",     # Class 10
        "BVQ418 VL"      # Class 11
    ]
    
    print(f"Using {len(classes)} training classes:")
    for i, cls in enumerate(classes):
        print(f"  {i}: {cls}")
    
    return classes


def create_folder_to_class_mapping():
    """Create mapping from folder names to class names based on workflow config"""
    import json
    
    # Load workflow config
    config_path = Path("Workflow/workflow_config.json")
    if not config_path.exists():
        print("Warning: workflow_config.json not found, using fallback mapping")
        return {}
    
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    mapping = {}
    
    # Extract mappings from workflow config
    for task in config.get("tasks", []):
        task_name = task.get("name", "")
        paths = task.get("paths", [])
        globs = task.get("globs", [])
        
        # Get the label from the first step
        if task.get("steps"):
            label = task["steps"][0]["args"]["label"]
        else:
            continue
        
        # Map paths to labels
        for path in paths:
            folder_name = path.split('/')[-1]  # Get last part of path
            mapping[folder_name] = label
        
        # Map glob patterns to labels (for drone_test_data)
        for glob_pattern in globs:
            if "Mavic" in glob_pattern:
                mapping["Mavic"] = label
            elif "Potensic" in glob_pattern:
                mapping["Potensic"] = label
            elif "Max" in glob_pattern:
                mapping["Max"] = label
    
    # Add filename pattern mappings for the flat structure
    mapping.update({
        "wltoys": "FHSS/???",
        "Frysky": "FHSS/FSK2", 
        "sjrc": "SJRC RC",
        "DX4e": "Spekt DSMX",
        "inspire2": "Light RC",
        "matrice": "OcuSync RC",
        "NineEagles": "Spekt DSMX ?",
        "aaronia_militarybase_007": "BVQ418 VL",
        "aaronia_militarybase_003": "OcuSync VL", 
        "aaronia_militarybase_004": "OcuSync RC",
        "aaronia_militarybase_005": "FHSS/???",
        "aaronia_militarybase_011": "WiFi",
        "aaronia_militarybase_012": "WiFi",
        "aaronia_militarybase_016": "OcuSync RC",
        "aaronia_militarybase_019": "WiFi",
    })
    
    return mapping


def collect_images_labels_from_flat_structure(base_dir, class_list):
    """
    Collect all images and labels from flat structure (images/ and labels/ folders)
    
    Args:
        base_dir: Base directory containing images/ and labels/ folders (e.g., outputs/data_dev_gt)
        class_list: List of valid class names
    
    Returns:
        List of tuples (image_path, label_path, class_id)
    """
    base_path = Path(base_dir)
    data_pairs = []
    
    # Create mappings
    folder_to_class = create_folder_to_class_mapping()
    class_to_id = {cls: idx for idx, cls in enumerate(class_list)}
    
    images_dir = base_path / "images"
    labels_dir = base_path / "labels"
    
    if not images_dir.exists() or not labels_dir.exists():
        print(f"Error: Missing images/ or labels/ directory in {base_dir}")
        return data_pairs
    
    print(f"Found images directory: {images_dir}")
    print(f"Found labels directory: {labels_dir}")
    
    # Get all image files
    image_files = list(images_dir.glob("*.png"))
    print(f"Found {len(image_files)} image files")
    
    # Process each image
    for img_path in image_files:
        label_path = labels_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            print(f"Warning: No label file for {img_path.name}")
            continue
        
        # Try to determine class from filename or label content
        class_id = determine_class_from_file(img_path, label_path, folder_to_class, class_to_id)
        if class_id is not None:
            data_pairs.append((img_path, label_path, class_id))
    
    print(f"\nTotal image-label pairs: {len(data_pairs)}")
    return data_pairs

def determine_class_from_file(img_path, label_path, folder_to_class, class_to_id, skip_wifi=True):
    """
    Determine the class ID for a file based on filename or label content
    """
    # First, try to extract folder info from filename
    filename = img_path.stem
    
    # Look for patterns in filename that might indicate the source folder
    # Sort by length (longer patterns first) to prioritize more specific matches
    sorted_patterns = sorted(folder_to_class.items(), key=lambda x: len(x[0]), reverse=True)
    
    for folder_name, class_name in sorted_patterns:
        # Handle different filename patterns
        if (folder_name.lower() in filename.lower() or 
            folder_name.lower().replace("_", "") in filename.lower().replace("_", "") or
            folder_name.lower().replace("__", "_") in filename.lower().replace("__", "_")):
            
            # Special handling for VL suffix
            if folder_name.lower() == "inspire2" and "_vl" in filename.lower():
                class_name = "Light VL"
            elif folder_name.lower() == "matrice" and "_vl" in filename.lower():
                class_name = "OcuSync VL"
            
            if class_name in class_to_id:
                # Skip WiFi if requested
                if skip_wifi and class_name == "WiFi":
                    return None
                return class_to_id[class_name]
    
    # If no folder pattern found, try to read the label file to get class info
    try:
        with open(label_path, 'r') as f:
            lines = f.readlines()
        
        if lines:
            # Get the first class ID from the label file
            parts = lines[0].strip().split()
            if len(parts) >= 5:
                class_id = int(parts[0])
                # Skip WiFi (class ID 1) if requested
                if skip_wifi and class_id == 1:
                    return None
                # Check if this class ID is valid
                if class_id < len(class_to_id):
                    return class_id
    except Exception as e:
        print(f"Error reading {label_path}: {e}")
    
    # Default fallback - try to map based on common patterns
    if "dji" in filename.lower() or "matrice" in filename.lower():
        if "OcuSync RC" in class_to_id:
            return class_to_id["OcuSync RC"]
    elif "inspire" in filename.lower():
        if "Light RC" in class_to_id:
            return class_to_id["Light RC"]
    elif "wifi" in filename.lower() or "parrot" in filename.lower():
        if not skip_wifi and "WiFi" in class_to_id:
            return class_to_id["WiFi"]
    
    print(f"Warning: Could not determine class for {img_path.name}")
    return None

def create_detection_dataset(base_dir, output_dir, class_list, train_split=0.7, val_split=0.15):
    """
    Create YOLOv8 detection dataset from groundtruth generator output
    
    Args:
        base_dir: Base directory containing drone subfolders (e.g., outputs/data_dev_gt)
        output_dir: Output directory for organized dataset
        class_list: List of class names to use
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
    
    # Collect all images and labels from flat structure
    data_pairs = collect_images_labels_from_flat_structure(base_dir, class_list)
    
    if not data_pairs:
        print("Error: No image-label pairs found!")
        return [], 0
    
    print(f"\nUsing {len(class_list)} predefined classes: {class_list}")
    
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
    for img_path, label_path, class_id in train_pairs:
        # Copy image and label to training directories
        shutil.copy2(img_path, train_images_dir / img_path.name)
        shutil.copy2(label_path, train_labels_dir / f"{img_path.stem}.txt")
    
    # Process validation files
    for img_path, label_path, class_id in val_pairs:
        # Copy image and label to validation directories
        shutil.copy2(img_path, val_images_dir / img_path.name)
        shutil.copy2(label_path, val_labels_dir / f"{img_path.stem}.txt")
    
    # Process test files
    for img_path, label_path, class_id in test_pairs:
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
    
    return class_list, len(class_list)

def fix_and_validate_label_files(data_pairs, class_list, fix_labels=True, skip_wifi=True):
    """
    Fix and validate that all label files have valid class IDs
    """
    print("\nValidating and fixing label files...")
    if skip_wifi:
        print("Skipping WiFi annotations (class ID 1)")
    
    max_class_id = len(class_list) - 1
    invalid_files = []
    fixed_files = []
    wifi_removed_count = 0
    
    # Create old to new class ID mapping based on folder names
    folder_to_class = create_folder_to_class_mapping()
    class_to_id = {cls: idx for idx, cls in enumerate(class_list)}
    
    for img_path, label_path, expected_class_id in data_pairs:
        try:
            with open(label_path, 'r') as f:
                lines = f.readlines()
            
            file_needs_fixing = False
            new_lines = []
            
            for line_num, line in enumerate(lines, 1):
                parts = line.strip().split()
                if len(parts) >= 5:  # YOLO format: class_id x y w h
                    old_class_id = int(parts[0])
                    
                    # Skip WiFi annotations if requested
                    if skip_wifi and old_class_id == 1:
                        wifi_removed_count += 1
                        continue  # Skip this line entirely
                    
                    # Check if class ID is valid
                    if old_class_id > max_class_id:
                        if fix_labels:
                            # Try to map to correct class ID based on filename pattern
                            filename = label_path.stem
                            correct_class_name = None
                            
                            # Look for patterns in filename - prioritize more specific patterns first
                            # Sort by length (longer patterns first) to prioritize more specific matches
                            sorted_patterns = sorted(folder_to_class.items(), key=lambda x: len(x[0]), reverse=True)
                            
                            for folder_name, class_name in sorted_patterns:
                                # Handle different filename patterns
                                if (folder_name.lower() in filename.lower() or 
                                    folder_name.lower().replace("_", "") in filename.lower().replace("_", "") or
                                    folder_name.lower().replace("__", "_") in filename.lower().replace("__", "_")):
                                    
                                    # Special handling for VL suffix
                                    if folder_name.lower() == "inspire2" and "_vl" in filename.lower():
                                        class_name = "Light VL"
                                    elif folder_name.lower() == "matrice" and "_vl" in filename.lower():
                                        class_name = "OcuSync VL"
                                    
                                    correct_class_name = class_name
                                    break
                            
                            if correct_class_name and correct_class_name in class_to_id:
                                new_class_id = class_to_id[correct_class_name]
                                parts[0] = str(new_class_id)
                                file_needs_fixing = True
                                print(f"  Fixed {label_path}: class_id {old_class_id} -> {new_class_id} ({correct_class_name})")
                            else:
                                invalid_files.append((label_path, line_num, old_class_id, f"Could not map filename: {filename}"))
                        else:
                            invalid_files.append((label_path, line_num, old_class_id, max_class_id))
                
                new_lines.append(' '.join(parts) + '\n')
            
            # Write fixed file if needed
            if file_needs_fixing and fix_labels:
                with open(label_path, 'w') as f:
                    f.writelines(new_lines)
                fixed_files.append(label_path)
        
        except Exception as e:
            print(f"Error reading {label_path}: {e}")
            invalid_files.append((label_path, 0, "ERROR", str(e)))
    
    if fixed_files:
        print(f"\n✓ Fixed {len(fixed_files)} label files")
    
    if skip_wifi and wifi_removed_count > 0:
        print(f"✓ Removed {wifi_removed_count} WiFi annotations")
    
    if invalid_files:
        print(f"\nFound {len(invalid_files)} files that still have issues:")
        for file_path, line_num, found_id, issue in invalid_files[:10]:  # Show first 10
            print(f"  {file_path}:{line_num} - {found_id} ({issue})")
        if len(invalid_files) > 10:
            print(f"  ... and {len(invalid_files) - 10} more")
        print("\nPlease fix these label files manually before training.")
        return False
    else:
        print("✓ All label files have valid class IDs")
        return True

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
    
    # Training parameters for detection with class balancing
    training_args = {
        'data': dataset_yaml,  # Use YAML file for detection
        'epochs': epochs,
        'imgsz': imgsz,
        'batch': batch_size,
        'device': device,
        'workers': 4,
        'project': 'yolo8_rf_detection',
        'name': 'rf_signal_detection_balanced',
        'save_period': 10,  # Save checkpoint every 10 epochs
        'patience': 30,     # Increased patience for balanced training
        'lr0': 0.005,       # Lower initial learning rate for stability
        'lrf': 0.001,       # Lower final learning rate
        'momentum': 0.937,
        'weight_decay': 0.0005,
        'warmup_epochs': 5,  # Longer warmup
        'warmup_momentum': 0.8,
        'warmup_bias_lr': 0.1,
        'hsv_h': 0.02,      # Increased HSV augmentation
        'hsv_s': 0.8,
        'hsv_v': 0.5,
        'degrees': 0.0,     # Rotation
        'translate': 0.1,   # Translation
        'scale': 0.6,       # Increased scale augmentation
        'shear': 0.0,       # Shear
        'perspective': 0.0,   # Perspective
        'flipud': 0.0,      # Flip up-down
        'fliplr': 0.5,      # Flip left-right
        'mosaic': 1.0,      # Mosaic augmentation
        'mixup': 0.1,       # Add mixup for better generalization
        'copy_paste': 0.1,  # Add copy-paste augmentation
        'optimizer': 'AdamW',  # Optimizer
        'close_mosaic': 15,  # Disable mosaic for last 15 epochs
        'cls': 0.5,         # Class loss weight (helps with imbalanced data)
        'box': 7.5,         # Box loss weight
        'dfl': 1.5,         # DFL loss weight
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

def main(base_dir="outputs/data_dev_gt", epochs=200, batch_size=8, imgsz=640):
    """Main function"""
    print("🚁 YOLOv8 RF Signal Detection Training")
    print("=" * 50)
    
    # Set random seed for reproducibility
    random.seed(42)
    
    # Paths - use groundtruth generator output
    output_dir = "yolo8_rf_detection/dataset"
    
    # Check if input directory exists
    if not os.path.exists(base_dir):
        print(f"Base directory not found: {base_dir}")
        print(f"   Please run groudtruth_generator.py first to generate training data")
        return
    
    # Get training classes (hardcoded from workflow config)
    print("Loading training classes...")
    class_list = get_training_classes()
    
    # Create detection dataset using predefined classes
    print("Creating detection dataset...")
    classes, num_classes = create_detection_dataset(base_dir, output_dir, class_list)
    
    if not classes:
        print("No classes detected. Cannot proceed with training.")
        return
    
    # Fix and validate label files
    data_pairs = collect_images_labels_from_flat_structure(base_dir, class_list)
    if not fix_and_validate_label_files(data_pairs, class_list, fix_labels=True):
        print(" Label validation failed. Please fix the issues above.")
        return
    
    # Create dataset YAML
    dataset_yaml, num_classes = create_dataset_yaml(output_dir, classes)
    
    # Start training
    print("\n Starting training...")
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
    parser.add_argument('--epochs', type=int, default=200, help='Number of training epochs')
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
