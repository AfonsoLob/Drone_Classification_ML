#!/usr/bin/env python3
"""
YOLO Prediction Script
Predicts on single file or folder and outputs:
- Labeled spectrograms with bounding boxes
- YOLO format labels (.txt)
- SigMF metadata (.sigmf-meta)
"""

import os
import json
import time
import argparse
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import cv2
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image, ImageDraw, ImageFont
import scipy.signal as sps

# Set environment variables to avoid Qt conflicts
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ['QT_PLUGIN_PATH'] = ''

def yolo_bbox_to_normalized(bbox, img_width, img_height):
    """Convert pixel coordinates to YOLO normalized format"""
    x1, y1, x2, y2 = bbox
    
    x_center = (x1 + x2) / 2.0
    y_center = (y1 + y2) / 2.0
    width = x2 - x1
    height = y2 - y1
    
    # Normalize to 0-1 range
    x_center_norm = x_center / img_width
    y_center_norm = y_center / img_height
    width_norm = width / img_width
    height_norm = height / img_height
    
    return [x_center_norm, y_center_norm, width_norm, height_norm]

def create_sigmf_metadata(
    detections,
    image_name,
    sample_rate=100000000,
    center_freq=2440000000,
    freq_margin_hz: int = 100000,
    image_width_px: int | None = None,
    image_duration_s: float = 1.0,
    base_global: dict | None = None,
    base_captures: list | None = None,
    generator: str = "yolo_detection",
    model_path: str | None = None,
    confidence_threshold: float | None = None,
):
    """Create SigMF metadata with annotations matching required schema.

    When predicting directly on images (no calibrated frequency axis),
    freq edges are centered around core:frequency with ±freq_margin_hz.
    """
    # Build global by preserving provided fields when available
    if base_global is None:
        global_meta = {
            "core:datatype": "ci16_le",
            "core:sample_rate": float(sample_rate),
            "core:version": "1.2.5",
            "core:author": "YOLO Prediction Pipeline",
            "core:license": "https://creativecommons.org/licenses/by-nc/4.0/",
            "core:hw": "USRP X310",
            "core:num_channels": 1,
            "core:extensions": [
                {"name": "spar", "optional": True, "version": "0.3.0"}
            ],
        }
    else:
        # Copy base global, override sample_rate if provided
        global_meta = dict(base_global)
        global_meta["core:sample_rate"] = float(sample_rate)

    # Captures: use provided captures, else create one with center_freq
    if base_captures is None or len(base_captures) == 0:
        captures_meta = [
            {
                "core:sample_start": 0,
                "core:frequency": float(center_freq),
                "core:datetime": "2025-01-13T00:00:00Z",
            }
        ]
    else:
        captures_meta = base_captures

    # Add/append algorithm trace
    algo_entry = {
        "datetime": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "name": generator,
        "params": {
            "model": model_path or "unknown",
            "confidence_threshold": confidence_threshold if confidence_threshold is not None else None,
            "freq_margin_hz": int(freq_margin_hz),
            "image_duration_s": float(image_duration_s)
        },
        "related_fields": [
            "core:sample_start",
            "core:sample_count",
            "core:freq_lower_edge",
            "core:freq_upper_edge",
            "core:label"
        ],
        "version": "1.0"
    }

    # Ensure 'spar:algorithms' exists and append
    existing_algos = list(global_meta.get("spar:algorithms", []))
    existing_algos.append(algo_entry)
    global_meta["spar:algorithms"] = existing_algos

    sigmf_metadata = {"global": global_meta, "captures": captures_meta, "annotations": []}

    # Add annotations
    for detection in detections:
        x1, y1, x2, y2 = detection['bbox']
        # Map x pixels to samples using image duration if provided
        if image_width_px and image_width_px > 0:
            total_samples = int(round(sample_rate * image_duration_s))
            x1_norm = max(0.0, min(1.0, x1 / image_width_px))
            x2_norm = max(0.0, min(1.0, x2 / image_width_px))
            x_left = min(x1_norm, x2_norm)
            x_right = max(x1_norm, x2_norm)
            sample_start = int(round(x_left * total_samples))
            sample_count = max(1, int(round((x_right - x_left) * total_samples)))
        else:
            # Fallback: pixel-based (not recommended); keep previous behavior
            sample_start = int(x1)
            sample_count = int(max(1, x2 - x1))
        freq_lower_edge = float(center_freq - freq_margin_hz)
        freq_upper_edge = float(center_freq + freq_margin_hz)
        sigmf_metadata["annotations"].append(
            {
                "core:freq_lower_edge": freq_lower_edge,
                "core:freq_upper_edge": freq_upper_edge,
                "core:generator": generator,
                "core:label": detection['class_name'],
                "core:sample_count": sample_count,
                "core:sample_start": sample_start,
            }
        )

    return sigmf_metadata

def save_yolo_labels(detections, output_path):
    """Save detections as YOLO format labels"""
    with open(output_path, 'w') as f:
        for detection in detections:
            class_id = detection['class_id']
            bbox_norm = detection['normalized_bbox']
            
            # YOLO format: class_id x_center y_center width height
            line = f"{class_id} {bbox_norm['x_center']:.6f} {bbox_norm['y_center']:.6f} {bbox_norm['width']:.6f} {bbox_norm['height']:.6f}\n"
            f.write(line)

def draw_predictions_on_image(image_path, detections, class_names, output_path):
    """Draw bounding boxes and labels on image"""
    
    # Load image
    image = cv2.imread(str(image_path))
    if image is None:
        return False
    
    # Convert BGR to RGB for matplotlib
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    img_height, img_width = image_rgb.shape[:2]
    
    # Create figure
    fig, ax = plt.subplots(figsize=(15, 8))
    ax.imshow(image_rgb)
    
    # Colors for different classes
    colors = ['red', 'blue', 'green', 'yellow', 'orange', 'purple', 'cyan', 'magenta', 'brown']
    
    # Draw each detection
    for i, detection in enumerate(detections):
        bbox = detection['bbox']
        class_name = detection['class_name']
        confidence = detection['confidence']
        class_id = detection['class_id']
        
        x1, y1, x2, y2 = bbox
        
        # Choose color based on class
        color = colors[class_id % len(colors)]
        
        # Draw rectangle
        rect = patches.Rectangle((x1, y1), x2-x1, y2-y1, 
                               linewidth=2, edgecolor=color, facecolor='none')
        ax.add_patch(rect)
        
        # Add label with confidence
        label_text = f"{class_name} ({confidence:.2f})"
        ax.text(x1, y1-5, label_text, fontsize=10, color=color,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    
    ax.set_title(f"YOLO Predictions - {len(detections)} detections")
    ax.axis('off')
    
    # Save image
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return True
def _infer_image_meta_from_neighbor(image_path: Path,
                                    fallback_sample_rate: float,
                                    fallback_center_freq: float,
                                    fallback_duration_s: float):
    """Try to infer sample_rate, center_freq, and duration from a neighboring .sigmf-meta file.

    Strategy:
    - same-stem .sigmf-meta (e.g., image.png -> image.sigmf-meta)
    - if not found: leave fallbacks
    """
    sr = float(fallback_sample_rate)
    cf = float(fallback_center_freq)
    dur = float(fallback_duration_s)

    candidate = image_path.with_suffix('.sigmf-meta')
    if candidate.exists():
        try:
            meta = _read_sigmf_meta(candidate)
            g = meta.get('global', {})
            captures = meta.get('captures', [])
            sr = float(g.get('core:sample_rate', sr))
            sc = float(g.get('core:sample_count', 0))
            if sc > 0 and sr > 0:
                dur = sc / sr
            if captures:
                cf = float(captures[0].get('core:frequency', cf))
        except Exception:
            pass
    return sr, cf, dur


def predict_single_image(model, image_path, confidence_threshold=0.25):
    """Predict on a single image and return detections"""
    
    # Load image to get dimensions
    image = cv2.imread(str(image_path))
    if image is None:
        return None
    
    img_height, img_width = image.shape[:2]
    
    # Run YOLO prediction
    results = model.predict(str(image_path), conf=confidence_threshold, verbose=False)
    
    detections = []
    
    if results and len(results) > 0:
        result = results[0]
        
        if hasattr(result, 'boxes') and result.boxes is not None:
            boxes = result.boxes
            
            for i in range(len(boxes)):
                # Get detection info
                bbox = boxes.xyxy[i].cpu().numpy()  # [x1, y1, x2, y2]
                class_id = int(boxes.cls[i].cpu().numpy())
                confidence = float(boxes.conf[i].cpu().numpy())
                class_name = model.names[class_id]
                
                # Convert to normalized coordinates
                bbox_norm = yolo_bbox_to_normalized(bbox, img_width, img_height)
                
                # Create detection dict
                detection = {
                    'class_id': class_id,
                    'class_name': class_name,
                    'confidence': confidence,
                    'bbox': bbox.tolist(),
                    'normalized_bbox': {
                        'x_center': bbox_norm[0],
                        'y_center': bbox_norm[1],
                        'width': bbox_norm[2],
                        'height': bbox_norm[3]
                    }
                }
                
                detections.append(detection)
    
    return {
        'image_path': str(image_path),
        'image_name': Path(image_path).name,
        'image_size': (img_width, img_height),
        'detections': detections,
        'num_detections': len(detections)
    }

def predict_file(model_path, input_path, output_dir, confidence_threshold=0.25, 
                sample_rate=100000000, center_freq=2440000000,
                freq_margin_hz: int = 100000, image_duration_s: float = 1.0,
                generator: str = "yolo_detection"):
    """Predict on a single file"""
    
    print(f"Predicting on file: {input_path}")
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Load model
    model = YOLO(model_path)
    
    # Process image
    result = predict_single_image(model, input_path, confidence_threshold)
    
    if result is None:
        print(f"Error: Could not process {input_path}")
        return False
    
    detections = result['detections']
    image_name = result['image_name']
    base_name = Path(input_path).stem
    
    print(f"Found {len(detections)} detections")
    
    # Save labeled spectrogram
    labeled_image_path = output_path / f"{base_name}_labeled.png"
    if draw_predictions_on_image(input_path, detections, model.names, labeled_image_path):
        print(f"Saved labeled image: {labeled_image_path.name}")
    
    # Save YOLO labels
    if detections:
        yolo_label_path = output_path / f"{base_name}.txt"
        save_yolo_labels(detections, yolo_label_path)
        print(f"Saved YOLO labels: {yolo_label_path.name}")
    
    # Save SigMF metadata
    if detections:
        img_w, img_h = result['image_size']
        # Auto-infer duration and center frequency from neighboring .sigmf-meta when available
        sr_auto, cf_auto, dur_auto = _infer_image_meta_from_neighbor(
            Path(input_path), sample_rate, center_freq, image_duration_s
        )
        sigmf_metadata = create_sigmf_metadata(
            detections,
            image_name,
            sr_auto,
            cf_auto,
            freq_margin_hz=freq_margin_hz,
            image_width_px=img_w,
            image_duration_s=dur_auto,
            generator=generator,
            model_path=str(model_path),
            confidence_threshold=confidence_threshold,
        )
        sigmf_path = output_path / f"{base_name}.sigmf-meta"
        with open(sigmf_path, 'w') as f:
            json.dump(sigmf_metadata, f, indent=2)
        print(f"Saved SigMF metadata: {sigmf_path.name}")
    
    # Print detection details
    for i, detection in enumerate(detections):
        print(f"  {i+1}. {detection['class_name']}: {detection['confidence']:.3f}")
    
    return True

def predict_folder(model_path, input_folder, output_dir, confidence_threshold=0.25,
                  sample_rate=100000000, center_freq=2440000000,
                  freq_margin_hz: int = 100000, image_duration_s: float = 1.0,
                  generator: str = "yolo_detection"):
    """Predict on a folder of images"""
    
    print(f"Predicting on folder: {input_folder}")
    
    # Create output directories
    output_path = Path(output_dir)
    labeled_dir = output_path / "labeled_images"
    yolo_labels_dir = output_path / "yolo_labels"
    sigmf_metadata_dir = output_path / "sigmf_metadata"
    
    for dir_path in [labeled_dir, yolo_labels_dir, sigmf_metadata_dir]:
        dir_path.mkdir(parents=True, exist_ok=True)
    
    # Load model
    print("Loading model...")
    model = YOLO(model_path)
    print("Model loaded successfully")
    
    # Find all images
    input_path = Path(input_folder)
    image_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff'}
    image_files = []
    for ext in image_extensions:
        image_files.extend(input_path.glob(f"*{ext}"))
        image_files.extend(input_path.glob(f"*{ext.upper()}"))
    
    if not image_files:
        print(f"No images found in {input_folder}")
        return False
    
    print(f"Found {len(image_files)} images to process")
    
    # Process each image
    total_start_time = time.time()
    stats = {
        'total_images': len(image_files),
        'processed_images': 0,
        'total_detections': 0,
        'images_with_detections': 0,
        'processing_times': []
    }
    
    for i, image_path in enumerate(image_files, 1):
        print(f"\n{i}/{len(image_files)} Processing: {image_path.name}")
        
        image_start_time = time.time()
        
        # Process image
        result = predict_single_image(model, image_path, confidence_threshold)
        
        if result is None:
            print(f"  Error: Could not process image")
            continue
        
        processing_time = time.time() - image_start_time
        stats['processing_times'].append(processing_time)
        stats['processed_images'] += 1
        
        detections = result['detections']
        num_detections = result['num_detections']
        stats['total_detections'] += num_detections
        
        if num_detections > 0:
            stats['images_with_detections'] += 1
            print(f"  Found {num_detections} detections")
            
            # Save labeled image
            labeled_image_path = labeled_dir / f"{image_path.stem}_labeled.png"
            if draw_predictions_on_image(image_path, detections, model.names, labeled_image_path):
                print(f"  Saved labeled image: {labeled_image_path.name}")
            
            # Save YOLO labels
            yolo_label_path = yolo_labels_dir / f"{image_path.stem}.txt"
            save_yolo_labels(detections, yolo_label_path)
            print(f"  Saved YOLO labels: {yolo_label_path.name}")
            
            # Save SigMF metadata
            img_w, img_h = result['image_size']
            # Auto-infer duration and center frequency from neighboring .sigmf-meta when available
            sr_auto, cf_auto, dur_auto = _infer_image_meta_from_neighbor(
                image_path, sample_rate, center_freq, image_duration_s
            )
            sigmf_metadata = create_sigmf_metadata(
                detections,
                image_path.name,
                sr_auto,
                cf_auto,
                freq_margin_hz=freq_margin_hz,
                image_width_px=img_w,
                image_duration_s=dur_auto,
                generator=generator,
                model_path=str(model_path),
                confidence_threshold=confidence_threshold,
            )
            sigmf_path = sigmf_metadata_dir / f"{image_path.stem}.sigmf-meta"
            with open(sigmf_path, 'w') as f:
                json.dump(sigmf_metadata, f, indent=2)
            print(f"  Saved SigMF metadata: {sigmf_path.name}")
            
            # Show detection details
            for j, detection in enumerate(detections):
                print(f"    {j+1}. {detection['class_name']}: {detection['confidence']:.3f}")
        else:
            print(f"  No detections found")
        
        print(f"  Processing time: {processing_time:.3f}s")
    
    # Calculate and display statistics
    total_time = time.time() - total_start_time
    avg_processing_time = np.mean(stats['processing_times'])
    avg_detections_per_image = stats['total_detections'] / max(stats['processed_images'], 1)
    
    print(f"\n" + "="*60)
    print(f"PREDICTION STATISTICS")
    print(f"="*60)
    print(f"Total images processed: {stats['processed_images']}")
    print(f"Images with detections: {stats['images_with_detections']}")
    print(f"Total detections: {stats['total_detections']}")
    print(f"Average detections per image: {avg_detections_per_image:.2f}")
    print(f"Detection rate: {stats['images_with_detections']/stats['processed_images']*100:.1f}%")
    print(f"Total processing time: {total_time:.2f}s")
    print(f"Average time per image: {avg_processing_time:.3f}s")
    print(f"Images per second: {stats['processed_images']/total_time:.2f}")
    
    # Save statistics
    stats_path = output_path / "prediction_stats.json"
    with open(stats_path, 'w') as f:
        json.dump({
            'stats': stats,
            'total_time': total_time,
            'avg_processing_time': avg_processing_time,
            'avg_detections_per_image': avg_detections_per_image,
            'model_path': str(model_path),
            'input_folder': str(input_folder),
            'confidence_threshold': confidence_threshold,
            'sample_rate': sample_rate,
            'center_frequency': center_freq
        }, f, indent=2)
    
    print(f"\nOutput directories:")
    print(f"  Labeled images: {labeled_dir}")
    print(f"  YOLO labels: {yolo_labels_dir}")
    print(f"  SigMF metadata: {sigmf_metadata_dir}")
    print(f"  Statistics: {stats_path}")
    
    return True

def _read_sigmf_meta(meta_path: Path):
    with open(meta_path, 'r') as f:
        return json.load(f)

def _read_sigmf_data(data_path: Path, datatype: str):
    # Support common datatypes
    dt = datatype.lower()
    if dt == 'cf32_le' or dt == 'cf32':
        return np.fromfile(str(data_path), dtype=np.complex64)
    if dt == 'ci16_le' or dt == 'ci16':
        raw = np.fromfile(str(data_path), dtype=np.int16)
        if raw.size % 2 != 0:
            raw = raw[:-1]
        iq = raw.reshape(-1, 2)
        # Normalize to [-1, 1]
        return (iq[:, 0].astype(np.float32) + 1j * iq[:, 1].astype(np.float32)) / 32768.0
    # Fallback attempt
    return np.fromfile(str(data_path), dtype=np.complex64)

def _generate_spectrogram(samples: np.ndarray, sample_rate: float,
                          nperseg: int = 1024, noverlap: int = 512,
                          cmap: str = 'viridis',
                          out_png: Path | None = None):
    # Use scipy.signal.spectrogram
    f, t, Sxx = sps.spectrogram(samples, fs=sample_rate, nperseg=nperseg, noverlap=noverlap, mode='magnitude')
    Sxx_db = 10.0 * np.log10(Sxx + 1e-12)

    # Render to image in memory and optionally save
    fig, ax = plt.subplots(figsize=(12, 6))
    # origin='upper' so y=0 is top; matches typical image coords used by detection models
    im = ax.imshow(Sxx_db, aspect='auto', origin='upper', cmap=cmap)
    ax.axis('off')
    fig.tight_layout(pad=0)

    # Save image to disk if requested
    if out_png is not None:
        fig.savefig(out_png, dpi=150, bbox_inches='tight', pad_inches=0)
    # Get image size after rendering
    fig.canvas.draw()
    h_px = int(fig.bbox.bounds[3])
    w_px = int(fig.bbox.bounds[2])
    plt.close(fig)

    return {
        'frequencies_hz': f,   # length F
        'times_s': t,          # length T
        'image_height_px': h_px,
        'image_width_px': w_px
    }

def _map_bbox_to_sigmf_edges(bbox, img_h: int, img_w: int, f: np.ndarray, t: np.ndarray, sample_rate: float):
    # bbox = [x1, y1, x2, y2] in pixels; image origin is top-left
    x1, y1, x2, y2 = bbox
    # Clamp
    x1 = max(0, min(img_w - 1, x1)); x2 = max(0, min(img_w - 1, x2))
    y1 = max(0, min(img_h - 1, y1)); y2 = max(0, min(img_h - 1, y2))

    # Map y pixels (top=0) to frequency indices (Sxx has origin='upper')
    def y_to_f_hz(y):
        idx = (y / max(img_h - 1, 1)) * (len(f) - 1)
        return float(f[int(round(idx))])

    # Map x pixels to time indices
    def x_to_time_s(x):
        idx = (x / max(img_w - 1, 1)) * (len(t) - 1)
        return float(t[int(round(idx))])

    f_lower = y_to_f_hz(min(y1, y2))
    f_upper = y_to_f_hz(max(y1, y2))

    t_start = x_to_time_s(min(x1, x2))
    t_end = x_to_time_s(max(x1, x2))

    # Convert time to samples (approximate mapping to original stream)
    sample_start = int(round(t_start * sample_rate))
    sample_count = max(1, int(round((t_end - t_start) * sample_rate)))

    return sample_start, sample_count, f_lower, f_upper

def predict_from_signal(model_path: str,
                        data_file: str,
                        meta_file: str,
                        output_dir: str,
                        confidence_threshold: float = 0.25,
                        nperseg: int = 1024,
                        noverlap: int = 512):
    """Read raw SigMF signal, generate spectrogram, run YOLO, and write predictions to .sigmf-meta."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    meta = _read_sigmf_meta(Path(meta_file))
    g = meta.get('global', {})
    captures = meta.get('captures', [])
    datatype = g.get('core:datatype', 'cf32_le')
    sample_rate = float(g.get('core:sample_rate', 100000000.0))
    center_freq = float(captures[0].get('core:frequency', 2440000000.0)) if captures else 2440000000.0

    samples = _read_sigmf_data(Path(data_file), datatype)
    if samples.size == 0:
        print('Error: Empty signal file')
        return False

    # Generate spectrogram image for detection
    spectrogram_png = output_path / f"{Path(data_file).stem}_spectrogram.png"
    spec_info = _generate_spectrogram(samples, sample_rate, nperseg=nperseg, noverlap=noverlap, out_png=spectrogram_png)

    # Run prediction on generated spectrogram
    model = YOLO(model_path)
    pred = predict_single_image(model, str(spectrogram_png), confidence_threshold)
    if pred is None:
        print('Error: Prediction failed')
        return False

    detections = pred['detections']

    # Map detection bboxes to SigMF fields using spectrogram axes
    img_h = spec_info['image_height_px']
    img_w = spec_info['image_width_px']
    f = spec_info['frequencies_hz']
    t = spec_info['times_s']

    sigmf_annotations = []
    for d in detections:
        sample_start, sample_count, f_lower, f_upper = _map_bbox_to_sigmf_edges(
            d['bbox'], img_h, img_w, f, t, sample_rate
        )
        sigmf_annotations.append({
            "core:freq_lower_edge": f_lower,
            "core:freq_upper_edge": f_upper,
            "core:generator": "yolo_detection",
            "core:label": d['class_name'],
            "core:sample_count": sample_count,
            "core:sample_start": sample_start
        })

    # Build output metadata mirroring input where possible and append algorithm trace
    out_global = dict(g)
    out_global["core:author"] = g.get("core:author", "YOLO Prediction Pipeline")
    out_global["core:sample_rate"] = sample_rate
    algo_entry = {
        "datetime": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "name": "yolo_detection",
        "params": {
            "model": str(model_path),
            "confidence_threshold": float(confidence_threshold),
            "nperseg": int(nperseg),
            "noverlap": int(noverlap)
        },
        "related_fields": [
            "core:sample_start",
            "core:sample_count",
            "core:freq_lower_edge",
            "core:freq_upper_edge",
            "core:label"
        ],
        "version": "1.0"
    }
    existing_algos = list(out_global.get("spar:algorithms", []))
    existing_algos.append(algo_entry)
    out_global["spar:algorithms"] = existing_algos

    out_meta = {
        "global": out_global,
        "captures": captures if captures else [
            {"core:datetime": "2025-01-13T00:00:00Z", "core:frequency": center_freq, "core:sample_start": 0}
        ],
        "annotations": sigmf_annotations
    }

    out_path = output_path / f"{Path(data_file).stem}.sigmf-meta"
    with open(out_path, 'w') as fmeta:
        json.dump(out_meta, fmeta, indent=2)

    # Also save labeled spectrogram for visualization
    labeled_png = output_path / f"{Path(data_file).stem}_labeled.png"
    draw_predictions_on_image(str(spectrogram_png), detections, model.names, labeled_png)

    print(f"Saved: {out_path}")
    print(f"Saved: {labeled_png}")
    return True

def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="YOLO Prediction Script - Predict on files/folders and output labeled spectrograms, YOLO labels, and SigMF metadata",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Predict on single file
  python predict.py --model best.pt --input image.png --output results/
  
  # Predict on folder
  python predict.py --model best.pt --input images/ --output results/
  
  # With custom confidence threshold
  python predict.py --model best.pt --input images/ --output results/ --confidence 0.1
  
  # With custom RF parameters
  python predict.py --model best.pt --input images/ --output results/ --sample-rate 200000000 --center-freq 2450000000
        """
    )
    
    parser.add_argument("--model", required=True, help="Path to YOLO model (.pt file)")
    parser.add_argument("--input", required=True, help="Input file or folder")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--confidence", type=float, default=0.25, help="Confidence threshold (default: 0.25)")
    parser.add_argument("--sample-rate", type=int, default=100000000, help="Sample rate for SigMF metadata (default: 100MHz)")
    parser.add_argument("--center-freq", type=int, default=2440000000, help="Center frequency for SigMF metadata (default: 2.44GHz)")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output")
    parser.add_argument("--freq-margin-hz", type=int, default=100000, help="±Hz margin for image-based freq edges")
    parser.add_argument("--image-duration-s", type=float, default=1.0, help="Assumed duration (s) represented by an image width for sample mapping")
    parser.add_argument("--generator", type=str, default="yolo_detection", help="Name used in core:generator and spar:algorithms")
    parser.add_argument("--ref-meta", type=str, default=None, help="Optional .sigmf-meta to infer duration and center frequency for image-based predictions")
    
    args = parser.parse_args()
    
    # Validate inputs
    model_path = Path(args.model)
    input_path = Path(args.input)
    
    if not model_path.exists():
        print(f"Error: Model file not found: {args.model}")
        return
    
    if not input_path.exists():
        print(f"Error: Input path not found: {args.input}")
        return
    
    print("YOLO Prediction Script")
    print("=" * 50)
    print(f"Model: {args.model}")
    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print(f"Confidence: {args.confidence}")
    print(f"Sample rate: {args.sample_rate} Hz")
    print(f"Center frequency: {args.center_freq} Hz")
    print()
    
    # Optionally infer duration/center-freq from reference SigMF metadata for image-based predictions
    if args.ref_meta:
        try:
            ref_meta = _read_sigmf_meta(Path(args.ref_meta))
            g = ref_meta.get('global', {})
            c = ref_meta.get('captures', [])
            sr = float(g.get('core:sample_rate', args.sample_rate))
            sc = float(g.get('core:sample_count', 0))
            cf = float(c[0].get('core:frequency', args.center_freq)) if c else args.center_freq
            # Only override duration if user didn't set a custom one
            if 'image_duration_s' in args and args.image_duration_s is not None and args.image_duration_s > 0:
                inferred_duration = args.image_duration_s
            else:
                inferred_duration = (sc / sr) if sc > 0 else args.image_duration_s
            args.sample_rate = int(sr)
            args.center_freq = int(cf)
            args.image_duration_s = float(inferred_duration)
        except Exception:
            pass

    # Determine if input is file or folder
    if input_path.is_file():
        # Single file
        success = predict_file(
            model_path=str(args.model),
            input_path=str(args.input),
            output_dir=str(args.output),
            confidence_threshold=args.confidence,
            sample_rate=args.sample_rate,
            center_freq=args.center_freq,
            freq_margin_hz=args.freq_margin_hz,
            image_duration_s=args.image_duration_s,
            generator=args.generator
        )
    else:
        # Folder
        success = predict_folder(
            model_path=str(args.model),
            input_folder=str(args.input),
            output_dir=str(args.output),
            confidence_threshold=args.confidence,
            sample_rate=args.sample_rate,
            center_freq=args.center_freq,
            freq_margin_hz=args.freq_margin_hz,
            image_duration_s=args.image_duration_s,
            generator=args.generator
        )
    
    if success:
        print(f"\nSuccess! Results saved to: {args.output}")
    else:
        print(f"\nError: Processing failed")

if __name__ == "__main__":
    main()
