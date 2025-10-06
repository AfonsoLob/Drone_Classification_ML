import argparse
from pathlib import Path
from ultralytics import YOLO
from PIL import Image
import os 
import time 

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
        help="show the images with labels"
        default=False
    )
    parser.set_defaults()
    
    return parser.parse_args()


def run_model(model_path,images:list[Image],show=False):
    print(model_path) 
    print(images) 
    model= YOLO(model_path)
    class_names = model.names
    img_boxes={}
    for img in images:
        hash(img_boxes),
        img_boxes[img_boxes]=None
        results= model.predict(img,conf=.25,verbose=False)
        if results and len(results) > 0:
            result = results[0]
            
            # Get predictions
            pred_boxes = []
            pred_labels = []
            pred_confidences = []
             
            if hasattr(result, 'boxes') and result.boxes is not None:
                boxes = result.boxes
                for j in range(len(boxes)):
                    # Get box coordinates (already in pixel format)
                    box = boxes.xyxy[j].cpu().numpy()  # [x1, y1, x2, y2]
                    class_id = int(boxes.cls[j].cpu().numpy())
                    confidence = float(boxes.conf[j].cpu().numpy())
                    
                    pred_boxes.append(box.tolist())
                    pred_labels.append(f"{class_names[class_id]} ({confidence:.2f})")
                    pred_confidences.append(confidence)

            
            print(f"Image {img.filename}:\n ") 
            print(f"Results:\n ")
            for i,(l ,c) in enumerate(zip(pred_confidences,pred_labels)):
                print(f"Box-{i+1}: Label{l}, Confidence:{c}")

def loadImages(image):
    images=[]
    print(image)
    if os.path.isdir(image):
        # runs of the folder and checks for images
        for img_name in os.listdir(image):
            image=Image.open(os.path.join(image,img_name)) 
            images.append(image)
    return images

if __name__ == "__main__":
    args = parse_arguments()
    model_path = args.model_path 
    show=args.show
    returned_images=loadImages(args.image)
    images= returned_images
    run_model(model_path,images,show)
