#!/usr/bin/env python3
"""
YOLO Label Testing Tool
Draws bounding boxes from YOLO label files on corresponding images
"""

import os
import cv2
import numpy as np
from pathlib import Path
import argparse
import random

def load_class_names(class_file="class_list.txt"):
    """Load class names from file"""
    if not os.path.exists(class_file):
        print(f"Warning: Class file {class_file} not found. Using default class names.")
        return [f"Class_{i}" for i in range(31)]
    
    classes = []
    with open(class_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                classes.append(line)
    
    return classes

def yolo_to_xyxy(yolo_box, img_width, img_height):
    """Convert YOLO normalized format to [x1, y1, x2, y2] pixel coordinates"""
    x_center, y_center, width, height = yolo_box
    
    # Convert from normalized to pixel coordinates
    x_center *= img_width
    y_center *= img_height
    width *= img_width
    height *= img_height
    
    # Convert to corner coordinates
    x1 = int(x_center - width / 2)
    y1 = int(y_center - height / 2)
    x2 = int(x_center + width / 2)
    y2 = int(y_center + height / 2)
    
    return x1, y1, x2, y2

def draw_bounding_boxes(image_path, label_path, class_names, output_path=None, show_labels=True):
    """
    Draw bounding boxes from YOLO label file on image
    
    Args:
        image_path: Path to image file
        label_path: Path to YOLO label file
        class_names: List of class names
        output_path: Path to save output image (optional)
        show_labels: Whether to show class labels on boxes
    """
    
    # Load image
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Error: Could not load image {image_path}")
        return None
    
    img_height, img_width = image.shape[:2]
    
    # Load label file
    if not os.path.exists(label_path):
        print(f"Warning: Label file {label_path} not found")
        return image
    
    # Generate random colors for each class
    colors = {}
    for i in range(len(class_names)):
        colors[i] = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
    
    # Read and draw bounding boxes
    with open(label_path, 'r') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            
            try:
                parts = line.split()
                if len(parts) < 5:
                    print(f"Warning: Invalid line {line_num} in {label_path}: {line}")
                    continue
                
                class_id = int(parts[0])
                yolo_box = [float(x) for x in parts[1:5]]
                
                # Convert to pixel coordinates
                x1, y1, x2, y2 = yolo_to_xyxy(yolo_box, img_width, img_height)
                
                # Ensure coordinates are within image bounds
                x1 = max(0, min(x1, img_width - 1))
                y1 = max(0, min(y1, img_height - 1))
                x2 = max(0, min(x2, img_width - 1))
                y2 = max(0, min(y2, img_height - 1))
                
                # Get class name and color
                if class_id < len(class_names):
                    class_name = class_names[class_id]
                else:
                    class_name = f"Unknown_Class_{class_id}"
                
                color = colors.get(class_id, (255, 255, 255))
                
                # Draw bounding box
                cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
                
                # Draw class label
                if show_labels:
                    label_text = f"{class_name} ({class_id})"
                    label_size = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                    
                    # Draw label background
                    cv2.rectangle(image, (x1, y1 - label_size[1] - 10), 
                                (x1 + label_size[0], y1), color, -1)
                    
                    # Draw label text
                    cv2.putText(image, label_text, (x1, y1 - 5), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                
                print(f"  Box {line_num}: {class_name} at ({x1},{y1})-({x2},{y2})")
                
            except (ValueError, IndexError) as e:
                print(f"Error parsing line {line_num} in {label_path}: {line} - {e}")
                continue
    
    # Save or display result
    if output_path:
        cv2.imwrite(str(output_path), image)
        print(f"Output saved to: {output_path}")
    
    return image

def test_single_file(image_path, label_path, class_names, output_dir=None):
    """Test a single image-label pair"""
    
    print(f"\nTesting: {os.path.basename(image_path)}")
    print(f"Image: {image_path}")
    print(f"Label: {label_path}")
    
    # Create output path if output directory is specified
    output_path = None
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"{Path(image_path).stem}_labeled.png")
    
    # Draw bounding boxes
    result_image = draw_bounding_boxes(image_path, label_path, class_names, output_path)
    
    if result_image is not None:
        print(f"Successfully processed {os.path.basename(image_path)}")
        return True
    else:
        print(f"Failed to process {os.path.basename(image_path)}")
        return False

def test_directory(images_dir, labels_dir, class_names, output_dir=None, max_files=None):
    """Test all image-label pairs in directories"""
    
    images_path = Path(images_dir)
    labels_path = Path(labels_dir)
    
    if not images_path.exists():
        print(f"Error: Images directory not found: {images_dir}")
        return
    
    if not labels_path.exists():
        print(f"Error: Labels directory not found: {labels_dir}")
        return
    
    # Find all image files
    image_extensions = ['.png', '.jpg', '.jpeg']
    image_files = []
    for ext in image_extensions:
        image_files.extend(list(images_path.glob(f"*{ext}")))
    
    if not image_files:
        print(f"No images found in {images_dir}")
        return
    
    print(f"Found {len(image_files)} images")
    
    # Limit number of files if specified
    if max_files and max_files < len(image_files):
        image_files = random.sample(image_files, max_files)
        print(f"Testing {max_files} random files")
    
    successful = 0
    failed = 0
    
    for image_file in image_files:
        label_file = labels_path / f"{image_file.stem}.txt"
        
        if test_single_file(str(image_file), str(label_file), class_names, output_dir):
            successful += 1
        else:
            failed += 1
    
    print(f"\nSummary:")
    print(f"  Successful: {successful}")
    print(f"  Failed: {failed}")
    print(f"  Total: {successful + failed}")

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Test YOLO labels by drawing bounding boxes")
    parser.add_argument("--image", help="Path to single image file")
    parser.add_argument("--label", help="Path to single label file")
    parser.add_argument("--images-dir", help="Directory containing images")
    parser.add_argument("--labels-dir", help="Directory containing labels")
    parser.add_argument("--output-dir", help="Output directory for labeled images")
    parser.add_argument("--class-file", default="class_list.txt", help="Path to class names file")
    parser.add_argument("--max-files", type=int, help="Maximum number of files to test (for directory mode)")
    parser.add_argument("--no-labels", action="store_true", help="Don't show class labels on boxes")
    
    args = parser.parse_args()
    
    print("🔍 YOLO Label Testing Tool")
    print("=" * 50)
    
    # Load class names
    class_names = load_class_names(args.class_file)
    print(f"Loaded {len(class_names)} class names")
    
    # Test single file
    if args.image and args.label:
        if not os.path.exists(args.image):
            print(f"Error: Image file not found: {args.image}")
            return
        
        if not os.path.exists(args.label):
            print(f"Error: Label file not found: {args.label}")
            return
        
        test_single_file(args.image, args.label, class_names, args.output_dir)
    
    # Test directory
    elif args.images_dir and args.labels_dir:
        test_directory(args.images_dir, args.labels_dir, class_names, 
                      args.output_dir, args.max_files)
    
    else:
        print("Error: Either provide --image and --label, or --images-dir and --labels-dir")
        print("\nExamples:")
        print("  # Test single file:")
        print("  python test_yolo.py --image image.png --label image.txt")
        print("  # Test directory:")
        print("  python test_yolo.py --images-dir images/ --labels-dir labels/")
        print("  # Test with output:")
        print("  python test_yolo.py --images-dir images/ --labels-dir labels/ --output-dir results/")

if __name__ == "__main__":
    main()
