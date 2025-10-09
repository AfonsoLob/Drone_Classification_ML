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
  
  # Process very large files in 0.5s chunks to control memory usage
  python sign_to_anotations_predict.py \
    --model best.pt \
    --input-folder data_dev/Drone_RF_Dataset_Basak/DJI_Inspire_2_RC \
    --output predictions/ \
    --chunk-duration 0.5
  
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

DEFAULT_AUTO_CHUNK_SAMPLES = 5_000_000  # fallback chunk size when auto-chunking large files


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


def _bytes_per_sample(datatype: str) -> int:
    """Return the byte width of a single complex sample for the given datatype."""
    dt = datatype.lower()
    if dt in ('cf32_le', 'cf32'):
        return np.dtype(np.complex64).itemsize
    if dt in ('ci16_le', 'ci16'):
        return np.dtype(np.int16).itemsize * 2
    return np.dtype(np.complex64).itemsize


def _iterate_signal_chunks(
    data_path: Path,
    datatype: str,
    chunk_samples: int | None,
    max_samples: int | None
):
    """Yield (sample_offset, samples, load_time) tuples, chunking large files on demand."""
    dt = datatype.lower()
    if chunk_samples is None:
        load_start = time.time()
        samples = _read_sigmf_data(data_path, datatype, max_samples=max_samples)
        load_time = time.time() - load_start
        yield 0, samples, load_time
        return

    total_samples_read = 0
    bytes_per_sample = _bytes_per_sample(datatype)

    with open(data_path, 'rb') as f:
        while True:
            if max_samples is not None:
                remaining = max_samples - total_samples_read
                if remaining <= 0:
                    break
                requested_samples = min(chunk_samples, remaining)
            else:
                requested_samples = chunk_samples

            if requested_samples <= 0:
                break

            read_start = time.time()
            bytes_to_read = requested_samples * bytes_per_sample
            raw = f.read(bytes_to_read)
            load_time = time.time() - read_start

            if not raw:
                break

            if dt in ('cf32_le', 'cf32'):
                arr = np.frombuffer(raw, dtype=np.complex64)
                samples = np.array(arr, copy=True)
            elif dt in ('ci16_le', 'ci16'):
                raw_i16 = np.frombuffer(raw, dtype=np.int16)
                usable = (raw_i16.size // 2) * 2
                if usable == 0:
                    break
                raw_i16 = raw_i16[:usable]
                iq = raw_i16.reshape(-1, 2).astype(np.float32)
                samples = (iq[:, 0] + 1j * iq[:, 1]) / 32768.0
            else:
                arr = np.frombuffer(raw, dtype=np.complex64)
                samples = np.array(arr, copy=True)

            if samples.size == 0:
                break

            actual_samples = int(samples.size)
            yield total_samples_read, samples, load_time
            total_samples_read += actual_samples

            if max_samples is not None and total_samples_read >= max_samples:
                break

    return


def _generate_spectrogram(
    samples: np.ndarray,
    sample_rate: float,
    center_frequency: float,
    nperseg: int = 1024,
    noverlap: int = 0,
    out_png: Path | None = None
) -> Dict[str, np.ndarray | float | int | Tuple[float, float, float, float]]:
    """Generate spectrogram image mirroring the ground truth plots."""
    duration_s = len(samples) / sample_rate if sample_rate else 0.0

    fig, ax = plt.subplots(ncols=1, nrows=1)
    _, freqs_hz, time_bins, im = ax.specgram(
        samples,
        NFFT=nperseg,
        Fs=sample_rate,
        Fc=center_frequency,
        noverlap=noverlap,
        xextent=(0.0, max(0.0, duration_s)),
        cmap="viridis",
    )
    ax.set_xlim(0, duration_s)
    ax.set_axis_off()
    fig.subplots_adjust(0, 0, 1, 1)

    if out_png is not None:
        fig.savefig(out_png, dpi=150)

    fig.canvas.draw()
    height_px, width_px = fig.canvas.get_width_height()
    extent = (0.0, float(max(0.0, duration_s)),
              float(center_frequency - sample_rate / 2.0),
              float(center_frequency + sample_rate / 2.0))
    plt.close(fig)

    return {
        'freq_bins_hz': freqs_hz,
        'time_bins_s': time_bins,
        'extent': extent,  # (xmin, xmax, ymin, ymax) in seconds/Hz
        'image_height_px': int(height_px),
        'image_width_px': int(width_px),
        'duration_s': duration_s
    }


def _box_to_sigmf_annotation(
    bbox,
    img_h: int,
    img_w: int,
    num_rows: int,
    num_cols: int,
    chunk_samples: int,
    sample_rate: float,
    center_frequency: float
) -> Tuple[int, int, float, float]:
    """
    Invert the ground-truth annotation_to_box calculations using the same discrete grid.
    """
    x1, y1, x2, y2 = bbox
    width_px = max(img_w, 1)
    height_px = max(img_h, 1)

    # Normalized box coordinates in [0, 1]
    x_center_norm = ((x1 + x2) / 2.0) / width_px
    y_center_norm = ((y1 + y2) / 2.0) / height_px
    width_norm = max((x2 - x1) / width_px, 1e-6)
    height_norm = max((y2 - y1) / height_px, 1e-6)

    num_cols = max(num_cols, 1)
    num_rows = max(num_rows, 1)

    # Map directly to sample domain using normalized x (no column quantization)
    seg_len = int(max(1, chunk_samples))
    local_start = np.clip(x_center_norm - width_norm / 2.0, 0.0, 1.0) * seg_len
    local_end = np.clip(x_center_norm + width_norm / 2.0, 0.0, 1.0) * seg_len
    sample_start = int(np.floor(local_start))
    sample_end = int(np.ceil(local_end))
    sample_end = max(sample_end, sample_start + 1)
    sample_end = min(sample_end, seg_len)
    sample_count = max(1, sample_end - sample_start)

    # Recover spectrogram row indices
    row_center = y_center_norm * num_rows
    row_half = height_norm * num_rows / 2.0
    row_top = np.clip(row_center - row_half, 0.0, float(num_rows))
    row_bottom = np.clip(row_center + row_half, 0.0, float(num_rows))

    # Convert rows back to frequency edges (mirror of ground truth)
    freq_top = center_frequency + sample_rate / 2.0
    freq_bottom = center_frequency - sample_rate / 2.0
    freq_span = freq_top - freq_bottom

    f_upper = freq_top - (row_top / num_rows) * freq_span
    f_lower = freq_top - (row_bottom / num_rows) * freq_span

    f_upper = float(np.clip(f_upper, freq_bottom, freq_top))
    f_lower = float(np.clip(f_lower, freq_bottom, freq_top))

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
    max_samples: int = None,
    chunk_samples: int | None = None,
    chunk_duration: float | None = None,
    auto_chunk_mb: float | None = 512.0
) -> Dict:
    """Process a single SigMF file pair and return metrics."""
    
    metrics = {
        'file_name': data_path.stem,
        'success': False,
        'num_detections': 0,
        'detections': []
    }

    # Initialize aggregate timing counters for later accumulation
    metrics['load_data_time'] = 0.0
    metrics['spectrogram_time'] = 0.0
    metrics['prediction_time'] = 0.0
    metrics['annotation_creation_time'] = 0.0
    metrics['save_time'] = 0.0
    metrics['labeled_png_time'] = 0.0
    metrics['num_samples'] = 0
    metrics['signal_duration_s'] = 0.0
    metrics['chunks_processed'] = 0
    metrics['chunk_samples'] = None
    metrics['chunk_duration_s'] = None
    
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
        center_freq = float(captures[0].get('core:frequency', g.get('core:frequency', 0.0))) if captures else float(g.get('core:frequency', 0.0))
        metrics['load_meta_time'] = time.time() - load_start
        bytes_per_sample = _bytes_per_sample(datatype)
        estimated_total_samples = 0
        if bytes_per_sample > 0:
            estimated_total_samples = int(data_path.stat().st_size // bytes_per_sample)
        metrics['estimated_total_samples'] = estimated_total_samples

        # Determine chunking strategy
        def _normalize_chunk(value: int | None) -> int | None:
            if value is None:
                return None
            if value <= 0:
                return None
            return max(nperseg, int(value))

        explicit_chunk = _normalize_chunk(chunk_samples)
        duration_chunk = _normalize_chunk(int(chunk_duration * sample_rate)) if chunk_duration else None

        final_chunk = None
        chunk_reason = None
        if explicit_chunk:
            final_chunk = explicit_chunk
            chunk_reason = "chunk-samples"
        elif duration_chunk:
            final_chunk = duration_chunk
            chunk_reason = "chunk-duration"
        elif auto_chunk_mb and auto_chunk_mb > 0 and file_size_mb >= auto_chunk_mb:
            auto_candidate = _normalize_chunk(
                min(DEFAULT_AUTO_CHUNK_SAMPLES, estimated_total_samples) if estimated_total_samples else DEFAULT_AUTO_CHUNK_SAMPLES
            )
            if auto_candidate and (estimated_total_samples == 0 or auto_candidate < estimated_total_samples):
                final_chunk = auto_candidate
                chunk_reason = f"auto>{auto_chunk_mb}MB"

        if final_chunk and estimated_total_samples and final_chunk >= estimated_total_samples:
            # Chunk size matches the file, so skip chunking to avoid redundant copies
            final_chunk = None
            chunk_reason = None

        if final_chunk:
            metrics['chunk_samples'] = final_chunk
            metrics['chunk_duration_s'] = final_chunk / sample_rate if sample_rate else None
            approx_seconds = metrics['chunk_duration_s'] or 0.0
            print(f"  Chunked processing: {final_chunk:,} samples (~{approx_seconds:.3f}s) per chunk [{chunk_reason}]")

        sigmf_annotations = []

        # Iterate over chunks (single chunk when final_chunk is None)
        for chunk_idx, (chunk_offset, chunk_samples_arr, load_time) in enumerate(
            _iterate_signal_chunks(data_path, datatype, final_chunk, max_samples),
            start=1
        ):
            metrics['chunks_processed'] = chunk_idx
            metrics['load_data_time'] += load_time

            if chunk_samples_arr.size == 0:
                continue

            chunk_len_samples = int(chunk_samples_arr.shape[0])
            chunk_label_base = data_path.stem
            chunk_label = chunk_label_base if final_chunk is None else f"{chunk_label_base}_chunk{chunk_idx:04d}"

            # Generate spectrogram for current chunk
            spectrogram_png = output_dir / f"{chunk_label}_spectrogram.png"
            spectrogram_start = time.time()
            spec_info = _generate_spectrogram(
                chunk_samples_arr,
                sample_rate,
                center_freq,
                nperseg=nperseg,
                noverlap=noverlap,
                out_png=spectrogram_png
            )
            metrics['spectrogram_time'] += time.time() - spectrogram_start
            metrics['spectrogram_size'] = (spec_info['image_width_px'], spec_info['image_height_px'])

            # Run YOLO prediction on chunk spectrogram
            prediction_start = time.time()
            detections = _predict_image(model, spectrogram_png, confidence)
            metrics['prediction_time'] += time.time() - prediction_start
            metrics['num_detections'] += len(detections)

            # Map detections back to signal domain
            annotation_start = time.time()
            # Use actual saved image dimensions for pixel→normalized mapping
            tmp_img = cv2.imread(str(spectrogram_png))
            if tmp_img is not None:
                img_h, img_w = tmp_img.shape[:2]
            else:
                img_h = spec_info['image_height_px']
                img_w = spec_info['image_width_px']
            num_rows = len(spec_info['freq_bins_hz'])
            num_cols = len(spec_info['time_bins_s'])

            for d in detections:
                sample_start, sample_count, f_lower, f_upper = _box_to_sigmf_annotation(
                    d['bbox'], img_h, img_w, num_rows, num_cols, chunk_len_samples, sample_rate, center_freq
                )
                # Offset to global sample indices
                global_start = sample_start + chunk_offset
                # Clamp to file length to avoid tail overflow warnings
                total_samples_file = metrics.get('estimated_total_samples') or estimated_total_samples
                if total_samples_file:
                    global_end = min(global_start + sample_count, int(total_samples_file))
                    global_start = min(global_start, int(total_samples_file) - 1)
                    sample_count = max(1, global_end - global_start)
                sample_start = global_start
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
            metrics['annotation_creation_time'] += time.time() - annotation_start

            # Save labeled spectrogram for chunk
            save_start = time.time()
            image = cv2.imread(str(spectrogram_png))
            if image is not None:
                for d in detections:
                    x1, y1, x2, y2 = map(int, d['bbox'])
                    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    label = f"{d['class_name']} {d['confidence']:.2f}"
                    cv2.putText(image, label, (x1, max(0, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1, cv2.LINE_AA)
                labeled_png = output_dir / f"{chunk_label}_labeled.png"
                cv2.imwrite(str(labeled_png), image)
            metrics['save_time'] += time.time() - save_start

            # Remove intermediate spectrogram to conserve disk space
            if spectrogram_png.exists():
                spectrogram_png.unlink()

            # Update counters and release large arrays promptly
            metrics['num_samples'] = max(metrics['num_samples'], chunk_offset + chunk_samples_arr.shape[0])
            del chunk_samples_arr
            image = None

        if metrics['num_samples'] == 0:
            print(f"  Empty signal file: {data_path.name}")
            return metrics

        metrics['signal_duration_s'] = metrics['num_samples'] / sample_rate if sample_rate else 0.0
        metrics['labeled_png_time'] = metrics['save_time']

        if max_samples and metrics['num_samples'] >= max_samples:
            print(f"  Limiting to first {max_samples} samples ({metrics['signal_duration_s']:.2f}s)")
        
        # Update metadata with accumulated annotations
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

        # Save data copy and updated metadata
        save_start = time.time()
        out_data_path = output_dir / data_path.name
        shutil.copy2(data_path, out_data_path)

        out_meta_path = output_dir / meta_path.name
        with open(out_meta_path, 'w') as fmeta:
            json.dump(updated_meta, fmeta, indent=2)

        metrics['save_time'] += time.time() - save_start
        metrics['labeled_png_time'] = metrics['save_time']

        metrics['success'] = True
        
    except Exception as e:
        metrics['error'] = str(e)
        print(f"  Error processing {data_path.name}: {e}")
    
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
    parser.add_argument("--noverlap", type=int, default=0, help="Spectrogram noverlap (default: 0, matches ground truth)")
    parser.add_argument("--max-samples", type=int, default=None, help="Maximum samples to process per file (prevents OOM, e.g., 10000000 for 10M samples)")
    parser.add_argument("--chunk-samples", type=int, default=None, help="Process data in chunks of this many samples (limits memory usage)")
    parser.add_argument("--chunk-duration", type=float, default=None, help="Process data in chunks of this duration in seconds (takes precedence over --chunk-samples)")
    parser.add_argument("--auto-chunk-mb", type=float, default=512.0, help="Auto-enable chunking when file exceeds this size in MB (set to 0 to disable)")
    parser.add_argument("--max-files", type=int, default=None, help="Maximum number of files to process from folder (default: all files)")
    args = parser.parse_args()
    
    # Validate inputs
    if not args.input_folder and not (args.signal_data and args.signal_meta):
        parser.error("Either --input-folder or both --signal-data and --signal-meta are required")
    
    if args.signal_data and not args.signal_meta:
        parser.error("--signal-meta is required when using --signal-data")

    if args.noverlap >= args.nperseg:
        parser.error("--noverlap must be smaller than --nperseg")
    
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
    print(f"Spectrogram window: NFFT={args.nperseg}, noverlap={args.noverlap}")
    if args.max_samples:
        print(f"Max samples per file: {args.max_samples:,} (limits memory usage)")
    if args.chunk_duration:
        print(f"Chunk duration: {args.chunk_duration:.3f}s per spectrogram window")
    elif args.chunk_samples:
        print(f"Chunk size: {args.chunk_samples:,} samples per spectrogram window")
    if args.auto_chunk_mb and args.auto_chunk_mb > 0:
        print(f"Auto chunk threshold: {args.auto_chunk_mb:.0f} MB (default chunk ≈ {DEFAULT_AUTO_CHUNK_SAMPLES:,} samples when triggered)")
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
            max_samples=args.max_samples,
            chunk_samples=args.chunk_samples,
            chunk_duration=args.chunk_duration,
            auto_chunk_mb=args.auto_chunk_mb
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
                'chunk_samples': args.chunk_samples,
                'chunk_duration': args.chunk_duration,
                'auto_chunk_mb': args.auto_chunk_mb,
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
