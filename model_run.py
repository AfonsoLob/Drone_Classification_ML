import argparse
from pathlib import Path
from ultralytics import YOLO
from PIL import Image
import os 
import time 
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Tuple


@dataclass
class BoundingBox:
    """Data class for a single bounding box prediction"""
    x1: float
    y1: float
    x2: float
    y2: float
    class_id: int
    class_name: str
    confidence: float
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return asdict(self)
    
    def get_center(self) -> Tuple[float, float]:
        """Get center point of the box"""
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)
    
    def get_area(self) -> float:
        """Get area of the bounding box"""
        return (self.x2 - self.x1) * (self.y2 - self.y1)
    
    def get_width_height(self) -> Tuple[float, float]:
        """Get width and height of the box"""
        return (self.x2 - self.x1, self.y2 - self.y1)


@dataclass
class PredictionResult:
    """Data class for prediction results of a single image"""
    image_id:str
    image_name: str
    image_size: Tuple[int, int]  # (width, height)
    bounding_boxes: List[BoundingBox]
    inference_time_ms: float
    total_detections: int
    detections_by_class: Dict[str, int]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "image_id":self.img_id,
            "image_name": self.image_name,
            "image_size": self.image_size,
            "bounding_boxes": [box.to_dict() for box in self.bounding_boxes],
            "inference_time_ms": self.inference_time_ms,
            "total_detections": self.total_detections,
            "detections_by_class": self.detections_by_class
        }

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='run the model over a list of images or a folder',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("model_path", help=".pt path of the trained model") 
    parser.add_argument("image", help="Image or a folder with a list of images") 
    parser.add_argument(
        "--show",
        help="show the images with labels",
        default=False
    )
    parser.add_argument(
        "--conf",
        help="confidence threshold for detections",
        type=float,
        default=0.25
    )
    parser.set_defaults()
    
    return parser.parse_args()


def run_model(model_path, images, show=False, conf_threshold=0.25):
    """
    Run YOLO model on a list of images
    
    Args:
        model_path: Path to the YOLO model (.pt file)
        images: List of PIL Images or image paths
        show: Whether to display results
        conf_threshold: Confidence threshold for detections
    
    Returns:
        List[PredictionResult]: List of prediction results with bounding boxes and metadata
    """
    model = YOLO(model_path)
    class_names = model.names
    
    all_results = []
    
    for img in images:
        start_time = time.time()
        
        # Run inference
        results = model.predict(img, conf=conf_threshold, verbose=False)
        
        inference_time = (time.time() - start_time) * 1000  # Convert to milliseconds
        
        # Get image name and size
        if hasattr(img, 'filename'):
            image_name = os.path.basename(img.filename) if img.filename else "unknown"
        else:
            image_name = "unknown"
        
        image_size = img.size if hasattr(img, 'size') else (0, 0)  # (width, height)
        
        bounding_boxes = []
        detections_by_class = {}
        
        if results and len(results) > 0:
            result = results[0]
            
            if hasattr(result, 'boxes') and result.boxes is not None:
                boxes = result.boxes
                for j in range(len(boxes)):
                    # Get box coordinates (already in pixel format)
                    box = boxes.xyxy[j].cpu().numpy()  # [x1, y1, x2, y2]
                    class_id = int(boxes.cls[j].cpu().numpy())
                    confidence = float(boxes.conf[j].cpu().numpy())
                    class_name = class_names[class_id]
                    
                    # Create BoundingBox object
                    bbox = BoundingBox(
                        x1=float(box[0]),
                        y1=float(box[1]),
                        x2=float(box[2]),
                        y2=float(box[3]),
                        class_id=class_id,
                        class_name=class_name,
                        confidence=confidence
                    )
                    
                    bounding_boxes.append(bbox)
                    
                    # Count detections by class
                    if class_name not in detections_by_class:
                        detections_by_class[class_name] = 0
                    detections_by_class[class_name] += 1
        
        # Create prediction result
        pred_result = PredictionResult(
            image_id=None,
            image_name=image_name,
            image_size=image_size,
            bounding_boxes=bounding_boxes,
            inference_time_ms=round(inference_time, 2),
            total_detections=len(bounding_boxes),
            detections_by_class=detections_by_class
        )
        
        all_results.append(pred_result)
        
        # Print results
        print(f"\n{'='*60}")
        print(f"Image: {image_name}")
        print(f"Size: {image_size[0]}x{image_size[1]}")
        print(f"Inference time: {inference_time:.2f}ms")
        print(f"Total detections: {len(bounding_boxes)}")
        if not detections_by_class:
            print("No detections found")
        if show and results:
            results[0].show()

    return all_results


def loadImages(image):
    """Load images from a file or directory"""
    images = []
    print(f"Loading images from: {image}")
    
    if os.path.isdir(image):
        # Load all images from folder
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        for img_name in sorted(os.listdir(image)):
            if Path(img_name).suffix.lower() in image_extensions:
                img_path = os.path.join(image, img_name)
                try:
                    img = Image.open(img_path)
                    images.append(img)
                    print(f"  Loaded: {img_name}")
                except Exception as e:
                    print(f"  Error loading {img_name}: {e}")
    elif os.path.isfile(image):
        # Load single image
        try:
            img = Image.open(image)
            images.append(img)
            print(f"  Loaded: {os.path.basename(image)}")
        except Exception as e:
            print(f"  Error loading {image}: {e}")
    else:
        print(f"Error: {image} is not a valid file or directory")
    
    print(f"Total images loaded: {len(images)}\n")
    return images


if __name__ == "__main__":
    args = parse_arguments()
    model_path = args.model_path 
    show = args.show
    conf_threshold = args.conf
    
    images = loadImages(args.image)
    
    if not images:
        print("No images to process!")
        exit(1)
    
    results = run_model(model_path, images, show, conf_threshold)
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"SUMMARY")
    print(f"{'='*60}")
    print(f"Total images processed: {len(results)}")
    total_detections = sum(r.total_detections for r in results)
    print(f"Total detections: {total_detections}")
    avg_inference_time = sum(r.inference_time_ms for r in results) / len(results)
    print(f"Average inference time: {avg_inference_time:.2f}ms")