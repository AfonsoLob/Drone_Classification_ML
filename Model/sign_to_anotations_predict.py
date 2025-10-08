#!/usr/bin/env python3
"""Signal-based YOLO detection with automatic folder scanning and comprehensive metrics.

Usage examples:
  # Process all files in a folder (most common usage)
  python sign_to_anotations_predict.py \
    --model best.pt \
    --input-folder data_dev/Drone_RF_Dataset_Basak/DJI_Inspire_2_RC \
    --output predictions/
  
  # Process first 5 files in a folder
  python sign_to_anotations_predict.py \
    --model best.pt \
    --input-folder mixed_signals/ \
    --output predictions/ \
    --max-files 5
  
  # Process with custom confidence and memory limit
  python sign_to_anotations_predict.py \
    --model best.pt \
    --input-folder data_dev/RF_Control_Video_Signal_Recordings_Vuorenmaa \
    --output predictions/ \
    --confidence 0.3 \
    --max-samples 10000000
  
  # Process single file pair (alternative mode)
  python sign_to_anotations_predict.py \
    --model best.pt \
    --signal-data path/to/file.sigmf-data \
    --signal-meta path/to/file.sigmf-meta \
    --output predictions/
"""

import os
import json
import time
import argparse
import shutil
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
from ultralytics import YOLO
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import scipy.signal as sps
import cv2

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False
    print("Warning: psutil not available, CPU/memory metrics will be disabled")

# Avoid Qt plugin conflicts
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ['QT_PLUGIN_PATH'] = ''


def _read_sigmf_meta(meta_path: Path):
    with open(meta_path, 'r') as f:
        return json.load(f)


def _read_sigmf_data(data_path: Path, datatype: str, max_samples: int = None):
    dt = datatype.lower()
    
    # Read with optional sample limit to prevent OOM
    count = max_samples if max_samples else -1
    
    if dt in ('cf32_le', 'cf32'):
        data = np.fromfile(str(data_path), dtype=np.complex64, count=count)
    elif dt in ('ci16_le', 'ci16'):
        raw_count = count * 2 if count > 0 else -1
        raw = np.fromfile(str(data_path), dtype=np.int16, count=raw_count)
        if raw.size % 2 != 0:
            raw = raw[:-1]
        iq = raw.reshape(-1, 2)
        data = (iq[:, 0].astype(np.float32) + 1j * iq[:, 1].astype(np.float32)) / 32768.0
    else:
        data = np.fromfile(str(data_path), dtype=np.complex64, count=count)
    
    return data


def _generate_spectrogram(samples: np.ndarray, sample_rate: float,
                          nperseg: int = 1024, noverlap: int = 512,
                          out_png: Path | None = None):
    # Use return_onesided=False for complex IQ data (RF signals)
    f, t, Sxx = sps.spectrogram(samples, fs=sample_rate, nperseg=nperseg, noverlap=noverlap, 
                                 mode='magnitude', return_onesided=False)
    Sxx_db = 10.0 * np.log10(Sxx + 1e-12)

    fig, ax = plt.subplots(figsize=(12, 6))
    im = ax.imshow(Sxx_db, aspect='auto', origin='upper', cmap='viridis')
    ax.axis('off')
    fig.tight_layout(pad=0)

    if out_png is not None:
        fig.savefig(out_png, dpi=150, bbox_inches='tight', pad_inches=0)
    fig.canvas.draw()
    h_px = int(fig.bbox.bounds[3])
    w_px = int(fig.bbox.bounds[2])
    plt.close(fig)

    return {
        'frequencies_hz': f,
        'times_s': t,
        'image_height_px': h_px,
        'image_width_px': w_px
    }


def _map_bbox_to_sigmf_edges(bbox, img_h: int, img_w: int, f: np.ndarray, t: np.ndarray, sample_rate: float):
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(img_w - 1, x1)); x2 = max(0, min(img_w - 1, x2))
    y1 = max(0, min(img_h - 1, y1)); y2 = max(0, min(img_h - 1, y2))

    def y_to_f_hz(y):
        idx = (y / max(img_h - 1, 1)) * (len(f) - 1)
        return float(f[int(round(idx))])

    def x_to_time_s(x):
        idx = (x / max(img_w - 1, 1)) * (len(t) - 1)
        return float(t[int(round(idx))])

    f_lower = y_to_f_hz(min(y1, y2))
    f_upper = y_to_f_hz(max(y1, y2))

    t_start = x_to_time_s(min(x1, x2))
    t_end = x_to_time_s(max(x1, x2))

    sample_start = int(round(t_start * sample_rate))
    sample_count = max(1, int(round((t_end - t_start) * sample_rate)))

    return sample_start, sample_count, f_lower, f_upper


def _predict_image(model: YOLO, image_path: Path, conf: float):
    image = cv2.imread(str(image_path))
    if image is None:
        return []
    results = model.predict(str(image_path), conf=conf, verbose=False)
    detections = []
    if results and len(results) > 0 and hasattr(results[0], 'boxes') and results[0].boxes is not None:
        boxes = results[0].boxes
        for i in range(len(boxes)):
            bbox = boxes.xyxy[i].cpu().numpy()
            class_id = int(boxes.cls[i].cpu().numpy())
            confidence = float(boxes.conf[i].cpu().numpy())
            class_name = model.names[class_id]
            detections.append({
                'class_id': class_id,
                'class_name': class_name,
                'confidence': confidence,
                'bbox': bbox.tolist(),
            })
    return detections


def find_sigmf_pairs(folder: Path) -> List[Tuple[Path, Path]]:
    """Scan folder for .sigmf-data and .sigmf-meta pairs.
    
    Returns list of (data_path, meta_path) tuples.
    """
    pairs = []
    data_files = list(folder.glob("*.sigmf-data"))
    
    for data_file in data_files:
        # Look for corresponding .sigmf-meta
        meta_file = data_file.with_suffix('.sigmf-meta')
        if meta_file.exists():
            pairs.append((data_file, meta_file))
        else:
            print(f"Warning: No .sigmf-meta found for {data_file.name}")
    
    return pairs


def get_system_metrics() -> Dict:
    """Get current CPU and memory usage."""
    if not PSUTIL_AVAILABLE:
        return {}
    
    process = psutil.Process()
    return {
        'cpu_percent': process.cpu_percent(interval=0.1),
        'memory_mb': process.memory_info().rss / 1024 / 1024,
        'system_cpu_percent': psutil.cpu_percent(interval=0.1),
        'system_memory_percent': psutil.virtual_memory().percent
    }


def process_single_file(
    model: YOLO,
    data_path: Path,
    meta_path: Path,
    output_dir: Path,
    confidence: float,
    nperseg: int,
    noverlap: int,
    max_samples: int = None
) -> Dict:
    """Process a single SigMF file pair and return metrics."""
    
    metrics = {
        'file_name': data_path.stem,
        'success': False,
        'num_detections': 0,
        'detections': []
    }
    
    overall_start = time.time()
    start_metrics = get_system_metrics()
    
    try:
        # Check file size before loading
        file_size_mb = data_path.stat().st_size / 1024 / 1024
        metrics['file_size_mb'] = file_size_mb
        
        if file_size_mb > 500:
            print(f"  Warning: Large file ({file_size_mb:.1f} MB), may use significant memory")
        
        # 1. Load metadata
        load_start = time.time()
        meta = _read_sigmf_meta(meta_path)
        g = meta.get('global', {})
        captures = meta.get('captures', [])
        datatype = g.get('core:datatype', 'cf32_le')
        sample_rate = float(g.get('core:sample_rate', 100000000.0))
        center_freq = float(captures[0].get('core:frequency', 2440000000.0)) if captures else 2440000000.0
        metrics['load_meta_time'] = time.time() - load_start

        # 2. Load signal data (with optional sample limit)
        load_data_start = time.time()
        samples = _read_sigmf_data(data_path, datatype, max_samples=max_samples)
        if samples.size == 0:
            print(f"  Empty signal file: {data_path.name}")
            return metrics
        metrics['load_data_time'] = time.time() - load_data_start
        metrics['num_samples'] = len(samples)
        metrics['signal_duration_s'] = len(samples) / sample_rate
        
        if max_samples and len(samples) == max_samples:
            print(f"  Limiting to first {max_samples} samples ({len(samples)/sample_rate:.2f}s)")
        
        # 3. Generate spectrogram
        spectrogram_start = time.time()
        spectrogram_png = output_dir / f"{data_path.stem}_spectrogram.png"
        spec_info = _generate_spectrogram(samples, sample_rate, nperseg=nperseg, noverlap=noverlap, out_png=spectrogram_png)
        metrics['spectrogram_time'] = time.time() - spectrogram_start
        metrics['spectrogram_size'] = (spec_info['image_width_px'], spec_info['image_height_px'])
        
        # 4. Run YOLO prediction
        prediction_start = time.time()
        detections = _predict_image(model, spectrogram_png, confidence)
        metrics['prediction_time'] = time.time() - prediction_start
        metrics['num_detections'] = len(detections)
        
        # 5. Create annotations
        annotation_start = time.time()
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
            metrics['detections'].append({
                'class': d['class_name'],
                'confidence': d['confidence']
            })

        # Update metadata
        updated_meta = dict(meta)
        out_global = updated_meta.get('global', {})
        out_global["core:author"] = out_global.get("core:author", "YOLO Prediction Pipeline")
        algo_entry = {
            "datetime": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "name": "yolo_detection",
            "params": {
                "model": "yolo_model",
                "confidence_threshold": float(confidence),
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
        updated_meta['global'] = out_global
        updated_meta['annotations'] = sigmf_annotations
        metrics['annotation_creation_time'] = time.time() - annotation_start
        
        # 6. Save files
        save_start = time.time()
        
        # Copy original data file
        out_data_path = output_dir / data_path.name
        shutil.copy2(data_path, out_data_path)
        
        # Save updated metadata
        out_meta_path = output_dir / meta_path.name
        with open(out_meta_path, 'w') as fmeta:
            json.dump(updated_meta, fmeta, indent=2)

        # Create and save labeled PNG
        image = cv2.imread(str(spectrogram_png))
        if image is not None:
            for d in detections:
                x1, y1, x2, y2 = map(int, d['bbox'])
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)
                label = f"{d['class_name']} {d['confidence']:.2f}"
                cv2.putText(image, label, (x1, max(0, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1, cv2.LINE_AA)
            labeled_png = output_dir / f"{data_path.stem}_labeled.png"
            cv2.imwrite(str(labeled_png), image)

        metrics['save_time'] = time.time() - save_start
        metrics['labeled_png_time'] = metrics['save_time']
        
        # Clean up intermediate spectrogram
        if spectrogram_png.exists():
            spectrogram_png.unlink()
        
        # Clean up large arrays from memory
        del samples
        if 'image' in locals():
            del image
        
        metrics['success'] = True
        
    except Exception as e:
        metrics['error'] = str(e)
        print(f"  Error processing {data_path.name}: {e}")
        # Clean up on error
        if 'samples' in locals():
            del samples
    
    # Overall metrics
    metrics['total_time'] = time.time() - overall_start
    end_metrics = get_system_metrics()
    
    if start_metrics and end_metrics:
        metrics['cpu_percent'] = end_metrics.get('cpu_percent', 0)
        metrics['memory_mb'] = end_metrics.get('memory_mb', 0)
        metrics['system_cpu_percent'] = end_metrics.get('system_cpu_percent', 0)
        metrics['system_memory_percent'] = end_metrics.get('system_memory_percent', 0)
    
    return metrics


def print_metrics_summary(all_metrics: List[Dict]):
    """Print summary of processing metrics."""
    successful = [m for m in all_metrics if m.get('success', False)]
    failed = [m for m in all_metrics if not m.get('success', False)]
    
    print("\n" + "="*80)
    print("PROCESSING METRICS SUMMARY")
    print("="*80)
    
    print(f"\nOverall Statistics:")
    print(f"  Total files processed: {len(all_metrics)}")
    print(f"  Successful: {len(successful)}")
    print(f"  Failed: {len(failed)}")
    
    if successful:
        total_detections = sum(m['num_detections'] for m in successful)
        avg_detections = total_detections / len(successful)
        total_time = sum(m['total_time'] for m in successful)
        avg_time = total_time / len(successful)
        
        print(f"\nDetection Statistics:")
        print(f"  Total detections: {total_detections}")
        print(f"  Average detections per file: {avg_detections:.2f}")
        print(f"  Files with detections: {sum(1 for m in successful if m['num_detections'] > 0)}")
        
        print(f"\nTiming Breakdown (averages):")
        print(f"  Load metadata: {np.mean([m['load_meta_time'] for m in successful]):.3f}s")
        print(f"  Load signal data: {np.mean([m['load_data_time'] for m in successful]):.3f}s")
        print(f"  Generate spectrogram: {np.mean([m['spectrogram_time'] for m in successful]):.3f}s")
        print(f"  Model prediction: {np.mean([m['prediction_time'] for m in successful]):.3f}s")
        print(f"  Create annotations: {np.mean([m['annotation_creation_time'] for m in successful]):.3f}s")
        print(f"  Save outputs: {np.mean([m['save_time'] for m in successful]):.3f}s")
        print(f"  Total per file: {avg_time:.3f}s")
        print(f"  Throughput: {len(successful)/total_time:.2f} files/second")
        
        if PSUTIL_AVAILABLE and 'cpu_percent' in successful[0]:
            print(f"\nSystem Resources (averages):")
            print(f"  Process CPU: {np.mean([m.get('cpu_percent', 0) for m in successful]):.1f}%")
            print(f"  Process Memory: {np.mean([m.get('memory_mb', 0) for m in successful]):.1f} MB")
            print(f"  System CPU: {np.mean([m.get('system_cpu_percent', 0) for m in successful]):.1f}%")
            print(f"  System Memory: {np.mean([m.get('system_memory_percent', 0) for m in successful]):.1f}%")
        
        # Detection class breakdown
        class_counts = {}
        for m in successful:
            for det in m.get('detections', []):
                class_name = det['class']
                class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        if class_counts:
            print(f"\nDetected Classes:")
            for class_name, count in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
                print(f"  {class_name}: {count}")
    
    if failed:
        print(f"\nFailed Files:")
        for m in failed:
            print(f"  {m['file_name']}: {m.get('error', 'Unknown error')}")
    
    print("="*80)


def main():
    parser = argparse.ArgumentParser(
        description="Automated YOLO prediction on SigMF signals with comprehensive metrics",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process all files in a folder (most common usage)
  python sign_to_anotations_predict.py --model best.pt --input-folder data_dev/Drone_RF_Dataset_Basak/DJI_Inspire_2_RC --output predictions/
  
  # Process first 5 files in folder
  python sign_to_anotations_predict.py --model best.pt --input-folder mixed_signals/ --output predictions/ --max-files 5
  
  # Process with custom confidence and memory limit
  python sign_to_anotations_predict.py --model best.pt --input-folder data_dev/RF_Control_Video_Signal_Recordings_Vuorenmaa --output predictions/ --confidence 0.3 --max-samples 10000000
  
  # Process single file pair (alternative mode)
  python sign_to_anotations_predict.py --model best.pt --signal-data file.sigmf-data --signal-meta file.sigmf-meta --output predictions/
        """
    )
    parser.add_argument("--model", required=True, help="Path to YOLO model (.pt)")
    parser.add_argument("--input-folder", help="Folder to scan for .sigmf-data/.sigmf-meta pairs (default mode)")
    parser.add_argument("--signal-data", help="Path to single .sigmf-data file (alternative to --input-folder)")
    parser.add_argument("--signal-meta", help="Path to single .sigmf-meta file (required with --signal-data)")
    parser.add_argument("--output", required=True, help="Output directory (creates 'model_annotations' subfolder)")
    parser.add_argument("--confidence", type=float, default=0.25, help="Confidence threshold (default: 0.25)")
    parser.add_argument("--nperseg", type=int, default=1024, help="Spectrogram nperseg (default: 1024)")
    parser.add_argument("--noverlap", type=int, default=512, help="Spectrogram noverlap (default: 512)")
    parser.add_argument("--max-samples", type=int, default=None, help="Maximum samples to process per file (prevents OOM, e.g., 10000000 for 10M samples)")
    parser.add_argument("--max-files", type=int, default=None, help="Maximum number of files to process from folder (default: all files)")
    args = parser.parse_args()
    
    # Validate inputs
    if not args.input_folder and not (args.signal_data and args.signal_meta):
        parser.error("Either --input-folder or both --signal-data and --signal-meta are required")
    
    if args.signal_data and not args.signal_meta:
        parser.error("--signal-meta is required when using --signal-data")
    
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Error: Model file not found: {args.model}")
        return
    
    # Create output directory
    base_output = Path(args.output)
    output_dir = base_output / "model_annotations"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*80)
    print("YOLO SIGNAL PREDICTION - AUTOMATED PROCESSING")
    print("="*80)
    print(f"Model: {args.model}")
    print(f"Output: {output_dir}")
    print(f"Confidence threshold: {args.confidence}")
    if args.max_samples:
        print(f"Max samples per file: {args.max_samples:,} (limits memory usage)")
    if args.max_files:
        print(f"Max files to process: {args.max_files}")
    if not PSUTIL_AVAILABLE:
        print("Warning: psutil not available - CPU/memory metrics disabled")
    print()
    
    # Load model once
    print("Loading YOLO model...")
    load_model_start = time.time()
    model = YOLO(str(model_path))
    print(f"Model loaded in {time.time() - load_model_start:.2f}s\n")
    
    # Find files to process
    file_pairs = []
    if args.input_folder:
        folder = Path(args.input_folder)
        if not folder.exists():
            print(f"Error: Input folder not found: {args.input_folder}")
            return
        print(f"Scanning folder: {folder}")
        file_pairs = find_sigmf_pairs(folder)
        total_found = len(file_pairs)
        
        # Apply max-files limit if specified
        if args.max_files and args.max_files < len(file_pairs):
            file_pairs = file_pairs[:args.max_files]
            print(f"Found {total_found} SigMF file pairs (limiting to first {args.max_files})\n")
        else:
            print(f"Found {len(file_pairs)} SigMF file pairs\n")
    else:
        data_path = Path(args.signal_data)
        meta_path = Path(args.signal_meta)
        if not data_path.exists() or not meta_path.exists():
            print(f"Error: Signal files not found")
            return
        file_pairs = [(data_path, meta_path)]
        print(f"Processing single file: {data_path.name}\n")
    
    if not file_pairs:
        print("No files to process")
        return
    
    # Process all files
    all_metrics = []
    for i, (data_path, meta_path) in enumerate(file_pairs, 1):
        print(f"[{i}/{len(file_pairs)}] Processing: {data_path.name}")
        metrics = process_single_file(
            model, data_path, meta_path, output_dir,
            args.confidence, args.nperseg, args.noverlap,
            max_samples=args.max_samples
        )
        all_metrics.append(metrics)
        
        if metrics['success']:
            print(f"  Success: {metrics['num_detections']} detections in {metrics['total_time']:.2f}s")
        else:
            print(f"  Failed")
    
    # Save detailed metrics to JSON
    metrics_file = output_dir / "processing_metrics.json"
    with open(metrics_file, 'w') as f:
        json.dump({
            'summary': {
                'total_files': len(all_metrics),
                'successful': sum(1 for m in all_metrics if m['success']),
                'failed': sum(1 for m in all_metrics if not m['success']),
                'total_detections': sum(m['num_detections'] for m in all_metrics if m['success'])
            },
            'detailed_metrics': all_metrics,
            'parameters': {
                'model': str(args.model),
                'confidence': args.confidence,
                'nperseg': args.nperseg,
                'noverlap': args.noverlap,
                'max_samples': args.max_samples,
                'max_files': args.max_files
            }
        }, f, indent=2)
    
    # Print summary
    print_metrics_summary(all_metrics)
    print(f"\nOutput directory: {output_dir}")
    print(f" Metrics saved to: {metrics_file}")
    print(f"\n Processing complete!")


if __name__ == "__main__":
    main()


