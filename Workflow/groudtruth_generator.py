# Generates the YOLO labels and the Spectrogram and also the Overlay if needed

import argparse
import time
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import sigmf
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from sigmf import SigMFFile
from scipy import fft
from scipy.signal import convolve2d


def load_class_map(classes: Optional[Iterable[str]], class_file: Optional[Path]) -> Dict[str, int]:
    names: List[str] = []
    if class_file is not None:
        for line in class_file.read_text(encoding="utf-8").splitlines():
            label = line.strip()
            if label and not label.startswith("#"):
                names.append(label)
    if classes:
        names.extend([name for name in classes if name not in names])
    if not names:
        raise ValueError("No class names supplied. Use --classes or --class-file.")
    if len(names) != len(set(names)):
        raise ValueError("Duplicate class names detected in class list.")
    return {label: idx for idx, label in enumerate(names)}


def compute_spectrogram_matrix(
    samples: np.ndarray,
    fs: float,
    rbw: float,
    navg: int,
    avg_kernel: Tuple[int, int],
    dynamic_range: float,
) -> np.ndarray:
    fft_size = int(fs // rbw)
    if fft_size <= 0:
        raise ValueError("FFT size computed from rbw is non-positive")
    if len(samples) < fft_size:
        raise ValueError("Sample block shorter than FFT size")

    stp_size = max(1, fft_size // 2)
    num_rows = int((len(samples) - fft_size) // stp_size + 1)
    if num_rows <= 0:
        raise ValueError("Not enough data to compute spectrogram")

    spec = np.zeros((num_rows, fft_size), dtype=np.float32)
    win = np.hanning(fft_size).astype(np.complex64)
    win /= np.sqrt((np.abs(win) ** 2).sum())

    for idx in range(num_rows):
        start = idx * stp_size
        segment = samples[start : start + fft_size]
        if len(segment) < fft_size:
            break
        spec_line = np.abs(fft.fftshift(fft.fft(win * segment)))
        spec[idx, :] = spec_line

    spec *= 1 / np.sqrt(fs)
    spec[spec <= 0] = np.finfo(float).eps
    spec = 20 * np.log10(spec)

    values, edges = np.histogram(spec.reshape(-1), 300)
    noise_idx = np.argmax(values)
    noise_level = (edges[noise_idx] + edges[noise_idx + 1]) / 2

    spec = np.maximum(spec, noise_level)
    spec -= noise_level

    if navg > 0:
        kernel = np.ones(avg_kernel, dtype=np.float32) / np.prod(avg_kernel)
        for _ in range(navg):
            spec = convolve2d(spec, kernel, mode="same", boundary="symm")

    if dynamic_range is not None:
        spec = np.clip(spec, 0, dynamic_range)
        divisor = dynamic_range if dynamic_range > 0 else 1.0
    else:
        divisor = np.max(spec) if np.max(spec) > 0 else 1.0

    spec /= divisor
    spec = spec.T  # freq x time
    spec = np.flip(spec, axis=0)  # highest frequency at top
    return spec


def save_spectrogram_plot(
    samples: np.ndarray,
    fs: float,
    cf: float,
    duration_s: float,
    rectangles: List[Dict[str, float]],
    output_path: Path,
    show_labels: bool,
    show_axis: bool = True
) -> None:
    fig, ax = plt.subplots(ncols=1, nrows=1)
    _, _, _, im = ax.specgram(
        samples,
        NFFT=1024,
        Fs=fs,
        Fc=cf,
        noverlap=0,
        cmap="viridis",
    )
    ax.set_xlim(0, duration_s)
    if show_axis:
        ax.set_ylabel("frequency [Hz]", color='black')
        ax.set_xlabel("time [s]", color='black')
    else:
        ax.set_axis_off()

    for rect in rectangles:
        start = rect.get("start_time", 0.0)
        duration = rect.get("duration", 0.0)
        flo = rect.get("flo", cf - fs / 2)
        fhi = rect.get("fhi", cf + fs / 2)
        label = rect.get("label", "")
        patch = Rectangle(
            (start, flo),
            duration,
            fhi - flo,
            linewidth=1.2,
            edgecolor="red",
            facecolor="none",
        )
        ax.add_patch(patch)
        if show_labels and label:
            ax.text(
                start,
                fhi + 0.04 * fs,  # move label a bit up (2% of fs)
                s=label,
                color="white",
                verticalalignment="top",
                horizontalalignment="left",
                fontsize=8,  # make the label smaller
                bbox={"color": "red", "pad": 0},
            )

    if show_axis:
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Power (dB)', color='black')
        cbar.ax.tick_params(colors='black')
        ax.tick_params(axis='x', colors='black')
        ax.tick_params(axis='y', colors='black')
        fig.tight_layout()
    else:
        fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def iterate_segments(total_samples: int, fs: float, window_s: float, step_s: float) -> List[Tuple[int, int]]:
    if window_s <= 0:
        return [(0, total_samples)]
    window_n = int(round(window_s * fs))
    if window_n <= 0 or window_n >= total_samples:
        return [(0, total_samples)]
    step_n = int(round(step_s * fs)) if step_s > 0 else window_n
    if step_n <= 0:
        step_n = window_n
    stops: List[Tuple[int, int]] = []
    last_start = total_samples - window_n
    for start in range(0, last_start + 1, step_n):
        stops.append((start, window_n))
    return stops


def clip_scalar(value: float, low: float, high: float) -> float:
    return float(min(max(value, low), high))


def annotation_to_box(
    annotation: dict,
    class_map: Dict[str, int],
    seg_start: int,
    seg_len: int,
    num_rows: int,
    num_cols: int,
    fs: float,
    cf: float,
) -> Optional[Tuple[int, float, float, float, float, Tuple[int, int, int, int], Dict[str, float]]]:
    """
    Convert SigMF annotation to YOLO bounding box format.
    
    CONVERSION EXPLAINED:
    ====================
    
    1. TIME DOMAIN (Samples → Pixels → Normalized):
       - SigMF stores: sample_start, sample_count (in samples)
       - Segment has: seg_start, seg_len (in samples)
       - Spectrogram has: num_cols (pixels in time dimension)
       
       Step 1a: Find overlap between annotation and current segment
         overlap_start = max(annotation_start, segment_start)
         overlap_end = min(annotation_end, segment_end)
       
       Step 1b: Convert sample indices to pixel columns
         col_start = (overlap_start - seg_start) / seg_len * num_cols
         col_end = (overlap_end - seg_start) / seg_len * num_cols
         
       Step 1c: Normalize to YOLO format [0, 1]
         x_center = (col_start + col_end) / 2 / num_cols
         width = (col_end - col_start) / num_cols
    
    2. FREQUENCY DOMAIN (Hz → Pixels → Normalized):
       - SigMF stores: freq_lower_edge, freq_upper_edge (in Hz)
       - Signal has: center_freq (cf), sample_rate (fs)
       - Spectrogram has: num_rows (pixels in frequency dimension)
       
       Step 2a: Define frequency bounds of spectrogram
         freq_top = cf + fs/2     (highest frequency, top of image)
         freq_bottom = cf - fs/2  (lowest frequency, bottom of image)
       
       Step 2b: Convert frequency (Hz) to pixel rows
         Note: Image origin (0,0) is top-left, so high freq → low row number
         row_top = (freq_top - freq_upper) / fs * num_rows
         row_bottom = (freq_top - freq_lower) / fs * num_rows
       
       Step 2c: Normalize to YOLO format [0, 1]
         y_center = (row_top + row_bottom) / 2 / num_rows
         height = (row_bottom - row_top) / num_rows
    
    3. YOLO OUTPUT FORMAT:
       class_id x_center y_center width height
       where all coordinates are normalized to [0, 1]
       
    Example:
    --------
    Input: Annotation at samples 5000-6000, frequency 2.4-2.45 GHz
           Segment: 0-10000 samples, cf=2.42 GHz, fs=100 MHz
           Spectrogram: 512 rows x 1024 cols
    
    Time conversion:
      col_start = (5000 - 0) / 10000 * 1024 = 512 pixels
      col_end = (6000 - 0) / 10000 * 1024 = 614.4 pixels
      x_center = (512 + 614.4) / 2 / 1024 = 0.5498
      width = (614.4 - 512) / 1024 = 0.1000
    
    Frequency conversion:
      freq_top = 2.42e9 + 50e6 = 2.47 GHz
      row_top = (2.47e9 - 2.45e9) / 100e6 * 512 = 102.4 pixels
      row_bottom = (2.47e9 - 2.4e9) / 100e6 * 512 = 358.4 pixels
      y_center = (102.4 + 358.4) / 2 / 512 = 0.4500
      height = (358.4 - 102.4) / 512 = 0.5000
    
    Final YOLO line: "0 0.5498 0.4500 0.1000 0.5000"
    """
    
    # Validate class label
    label = annotation.get(SigMFFile.LABEL_KEY, "")
    if label not in class_map:
        return None
    if SigMFFile.FLO_KEY not in annotation or SigMFFile.FHI_KEY not in annotation:
        return None

    # === TIME DOMAIN CONVERSION (Samples → Normalized YOLO x-coordinates) ===
    
    # Get annotation time bounds in samples
    ann_start = annotation.get(SigMFFile.START_INDEX_KEY, 0)
    ann_len = annotation.get(SigMFFile.LENGTH_INDEX_KEY)
    if ann_len is None:
        return None
    ann_end = ann_start + ann_len

    # Find overlap between annotation and current segment
    seg_end = seg_start + seg_len
    ov_start = max(seg_start, ann_start)  # Latest start
    ov_end = min(seg_end, ann_end)        # Earliest end
    if ov_end <= ov_start:
        return None  # No overlap

    # Convert sample indices to pixel columns (time axis)
    # Maps [0, seg_len] samples → [0, num_cols] pixels
    col_start = (ov_start - seg_start) / seg_len * num_cols
    col_end = (ov_end - seg_start) / seg_len * num_cols

    # === FREQUENCY DOMAIN CONVERSION (Hz → Normalized YOLO y-coordinates) ===
    
    # Define frequency bounds of spectrogram (in Hz)
    freq_top = cf + fs / 2      # Nyquist upper limit
    freq_bottom = cf - fs / 2   # Nyquist lower limit

    # Get annotation frequency bounds in Hz
    flo = float(annotation[SigMFFile.FLO_KEY])  # Lower frequency edge
    fhi = float(annotation[SigMFFile.FHI_KEY])  # Upper frequency edge
    if fhi <= flo:
        return None
    
    # Clip to spectrogram frequency range
    flo = clip_scalar(flo, freq_bottom, freq_top)
    fhi = clip_scalar(fhi, freq_bottom, freq_top)
    if fhi <= flo:
        return None

    # Convert frequency (Hz) to pixel rows (frequency axis)
    # Note: Image origin is top-left, so high frequency → low row number
    # Maps [freq_bottom, freq_top] Hz → [num_rows, 0] pixels (inverted)
    row_top = (freq_top - fhi) / fs * num_rows     # High freq (small row number)
    row_bottom = (freq_top - flo) / fs * num_rows  # Low freq (large row number)

    # Clip to image bounds
    col_start = clip_scalar(col_start, 0.0, float(num_cols))
    col_end = clip_scalar(col_end, 0.0, float(num_cols))
    row_top = clip_scalar(row_top, 0.0, float(num_rows))
    row_bottom = clip_scalar(row_bottom, 0.0, float(num_rows))

    # Validate box has non-zero area
    if col_end <= col_start or row_bottom <= row_top:
        return None

    # === NORMALIZE TO YOLO FORMAT [0, 1] ===
    
    # YOLO uses center point + width/height, all normalized to [0, 1]
    x_center = ((col_start + col_end) / 2) / num_cols  # Center X in [0, 1]
    y_center = ((row_top + row_bottom) / 2) / num_rows # Center Y in [0, 1]
    width = (col_end - col_start) / num_cols           # Width in [0, 1]
    height = (row_bottom - row_top) / num_rows         # Height in [0, 1]

    # Get class ID from mapping
    class_id = class_map[label]
    
    # Store pixel coordinates for visualization
    box_pixels = (
        int(np.floor(col_start)),
        int(np.floor(row_top)),
        int(np.ceil(col_end)),
        int(np.ceil(row_bottom)),
    )
    
    # Store rectangle info for overlay plotting
    rect_info = {
        "start_time": (ov_start - seg_start) / fs,  # Start time in seconds
        "duration": (ov_end - ov_start) / fs,       # Duration in seconds
        "flo": flo,                                  # Lower frequency in Hz
        "fhi": fhi,                                  # Upper frequency in Hz
        "label": label,                              # Class label string
    }
    
    return class_id, x_center, y_center, width, height, box_pixels, rect_info


def process_file(
    meta_path: Path,
    class_map: Dict[str, int],
    output_dir: Path,
    window_s: float,
    step_s: float,
    rbw: float,
    navg: int,
    avg_kernel: Tuple[int, int],
    dynamic_range: float,
    n_images: int,
    generate_overlay: bool = True,
) -> Dict[str, float]:
    """Process a single SigMF file and return timing metrics."""
    file_start_time = time.time()
    
    # Get file sizes
    meta_file_size = os.path.getsize(meta_path) if meta_path.exists() else 0
    data_file = meta_path.with_suffix('.sigmf-data')
    data_file_size = os.path.getsize(data_file) if data_file.exists() else 0
    total_file_size = meta_file_size + data_file_size
    
    # Load SigMF file
    load_start = time.time()
    sig = sigmf.sigmffile.fromfile(str(meta_path), skip_checksum=True)
    fs = float(sig.get_global_field(SigMFFile.SAMPLE_RATE_KEY))
    cf = float(sig.get_capture_info(0).get(SigMFFile.FREQUENCY_KEY, 0.0))
    total_samples = int(sig.sample_count)
    annotations = sig._metadata.get(SigMFFile.ANNOTATION_KEY, [])
    load_time = time.time() - load_start
    
    # Calculate duration
    total_duration_s = total_samples / fs

    # Create output directories
    images_dir = output_dir / "images"
    labels_dir = output_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    if generate_overlay:
        overlays_dir = output_dir / "overlays"
        overlays_dir.mkdir(parents=True, exist_ok=True)

    segments = iterate_segments(total_samples, fs, window_s, step_s)
    if not segments:
        segments = [(0, total_samples)]

    # Timing metrics
    total_spectrogram_time = 0.0
    total_annotation_time = 0.0
    total_image_plot_time = 0.0
    total_overlay_plot_time = 0.0
    num_spectrograms = 0
    num_annotations_processed = 0
    num_annotations_converted = 0

    for idx, (start, length) in enumerate(segments):
        # Read samples
        if (n_images != 0 and n_images == idx):
            break
        samples = sig.read_samples(start, length)
        if len(samples) < length:
            continue
        
        # Compute spectrogram
        spec_start = time.time()
        spec = compute_spectrogram_matrix(samples, fs, rbw, navg, avg_kernel, dynamic_range)
        spec_time = time.time() - spec_start
        total_spectrogram_time += spec_time
        num_spectrograms += 1
        
        num_rows, num_cols = spec.shape

        # Process annotations to YOLO format
        # TIMING: This measures the full conversion from SigMF to YOLO format
        annotation_start = time.time()
        entries: List[str] = []
        rectangles_plot: List[Dict[str, Any]] = []
        
        for annotation in annotations:
            num_annotations_processed += 1
            
            # Convert single annotation: SigMF → YOLO bounding box
            # This includes:
            #   1. Sample index → pixel column conversion (time domain)
            #   2. Frequency (Hz) → pixel row conversion (frequency domain)
            #   3. Pixel coordinates → normalized [0,1] YOLO format
            res = annotation_to_box(annotation, class_map, start, length, num_rows, num_cols, fs, cf)
            
            if res is None:
                continue  # Annotation outside current segment or invalid
            
            num_annotations_converted += 1
            class_id, x_center, y_center, width, height, pixels, rect_info = res
            
            # Create YOLO format line: "class_id x_center y_center width height"
            entries.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
            rect_info["class_id"] = class_id
            rectangles_plot.append(rect_info)
        
        annotation_time = time.time() - annotation_start
        total_annotation_time += annotation_time

        # Generate output files
        tag = "_" + str(meta_path.parent).strip().split("_")[-1]
        if tag != "_RC" and tag != "_VL": tag = ""
        stem = f"{meta_path.stem + tag}_{idx}"
        label_path = labels_dir / f"{stem}.txt"
        image_path = images_dir / f"{stem}.png"

        # Save image plot (no labels)
        segment_duration = length / fs
        image_plot_start = time.time()
        save_spectrogram_plot(samples, fs, cf, segment_duration, [], image_path, show_labels=False, show_axis=False)
        image_plot_time = time.time() - image_plot_start
        total_image_plot_time += image_plot_time
        
        # Save overlay plot (with labels) - optional
        if generate_overlay:
            overlay_path = overlays_dir / f"{stem}.png"
            overlay_plot_start = time.time()
            save_spectrogram_plot(samples, fs, cf, segment_duration, rectangles_plot, overlay_path, show_labels=True, show_axis=True)
            overlay_plot_time = time.time() - overlay_plot_start
            total_overlay_plot_time += overlay_plot_time

        # Save YOLO labels
        label_path.write_text("\n".join(entries), encoding="utf-8")

    total_file_time = time.time() - file_start_time
    
    # Calculate processing rate
    processing_rate_mb_s = (total_file_size / (1024*1024)) / total_file_time if total_file_time > 0 else 0
    
    # Return timing metrics
    return {
        "file_name": meta_path.name,
        "total_file_time": total_file_time,
        "load_time": load_time,
        "total_spectrogram_time": total_spectrogram_time,
        "avg_spectrogram_time": total_spectrogram_time / max(num_spectrograms, 1),
        "total_annotation_time": total_annotation_time,
        "avg_annotation_time": total_annotation_time / max(num_spectrograms, 1),
        "avg_annotation_conversion_time": total_annotation_time / max(num_annotations_converted, 1),
        "total_image_plot_time": total_image_plot_time,
        "avg_image_plot_time": total_image_plot_time / max(num_spectrograms, 1),
        "total_overlay_plot_time": total_overlay_plot_time,
        "avg_overlay_plot_time": total_overlay_plot_time / max(num_spectrograms, 1),
        "num_spectrograms": num_spectrograms,
        "num_annotations": len(annotations),
        "num_annotations_processed": num_annotations_processed,
        "num_annotations_converted": num_annotations_converted,
        "annotation_conversion_rate": num_annotations_converted / max(num_annotations_processed, 1),
        "total_samples": total_samples,
        "total_duration_s": total_duration_s,
        "meta_file_size_mb": meta_file_size / (1024*1024),
        "data_file_size_mb": data_file_size / (1024*1024),
        "total_file_size_mb": total_file_size / (1024*1024),
        "processing_rate_mb_s": processing_rate_mb_s
    }


def parse_avg_kernel(value: str) -> Tuple[int, int]:
    parts = value.split(",")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("avg kernel must be two integers separated by comma")
    try:
        t, f = (max(1, int(p)) for p in parts)
    except ValueError as ex:
        raise argparse.ArgumentTypeError("avg kernel values must be integers") from ex
    return (t, f)


def main():
    parser = argparse.ArgumentParser(description="Create YOLO training assets from SigMF annotations")
    parser.add_argument("inputs", nargs="*", help="SigMF .sigmf-meta files or directories")
    parser.add_argument("--output", type=Path, default="outputs/data_dev_gt", help="Output directory root")
    parser.add_argument("--class-file", type=Path, default="class_list.txt", help="File listing class names (one per line)")
    parser.add_argument("--classes", nargs="*", help="Class names listed directly on the command line")
    parser.add_argument("--window", type=float, default=0.1, help="Window length in seconds per spectrogram (max 0.1s)")
    parser.add_argument("--step", type=float, default=0.0, help="Advance step in seconds between windows")
    parser.add_argument("--rbw", type=float, default=1e5, help="Resolution bandwidth in Hz")
    parser.add_argument("--navg", type=int, default=2, help="Number of averaging passes")
    parser.add_argument("--avg-kernel", type=parse_avg_kernel, default=(1, 3), help="Averaging kernel size time,freq")
    parser.add_argument("--dynamic-range", type=float, default=60.0, help="Dynamic range in dB")
    parser.add_argument("--n_images", type=int, default=10, help="Maximum number of images to generate (0=all)")
    parser.add_argument("--no-overlay", action="store_true", help="Skip generating overlay images (faster processing)")
    
    # Batch processing options
    parser.add_argument("--all-drones", action="store_true", help="Process all drone folders from base directory")
    parser.add_argument("--drone-folders", nargs="*", help="Specific drone folders to process")
    parser.add_argument("--base-dir", type=Path, default="data_dev/Drone_RF_Dataset_Basak", 
                        help="Base directory for drone folders (used with --all-drones or --drone-folders)")
    parser.add_argument("--auto-detect-classes", action="store_true", 
                        help="Auto-detect classes from annotations (useful for batch processing)")
    
    args = parser.parse_args()
    
    # Define all available drone folders
    ALL_DRONE_FOLDERS = [
        "DJI_Inspire_2_RC", "DJI_Inspire_2_VL", 
        "DJI_Matrice_300_RC", "DJI_Matrice_300_VL",
        "NineEagles", "Q205", "SJRC_F11_Pro",
        "Spektrum_DX4e", "TaranisQX7_FrSky", "WLtoys",
        "3", "4", "5", "7", "11", "12", "16", "19"
    ]
    
    # Determine input paths
    input_paths = []
    
    if args.all_drones:
        # Process all drone folders
        print(f"Processing all drone folders from: {args.base_dir}")
        for folder_name in ALL_DRONE_FOLDERS:
            folder_path = args.base_dir / folder_name
            if folder_path.exists():
                input_paths.append((folder_name, folder_path))
            else:
                print(f"Folder not found: {folder_path}")
    
    elif args.drone_folders:
        # Process specific drone folders
        print(f"Processing specified drone folders from: {args.base_dir}")
        for folder_name in args.drone_folders:
            folder_path = args.base_dir / folder_name
            if folder_path.exists():
                input_paths.append((folder_name, folder_path))
            else:
                print(f"Folder not found: {folder_path}")
    
    else:
        # Traditional mode: use provided inputs
        if not args.inputs:
            parser.error("Either provide input paths or use --all-drones/--drone-folders")
        input_paths = [(None, Path(p)) for p in args.inputs]
    
    # Auto-detect classes function
    def auto_detect_classes_from_folder(folder_path):
        """Extract unique class labels from annotations in a folder"""
        classes = set()
        meta_files = list(folder_path.rglob("*.sigmf-meta"))[:5]  # Check first 5 files
        
        for meta_file in meta_files:
            try:
                import json
                with open(meta_file, 'r') as f:
                    meta = json.load(f)
                    annotations = meta.get('annotations', [])
                    for ann in annotations:
                        label = ann.get('core:label', '')
                        if label:
                            classes.add(label)
            except Exception:
                continue
        
        return sorted(list(classes))

    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)

    # Timing metrics collection
    all_metrics = []
    total_start_time = time.time()
    
    # Process each input (folder or file)
    for folder_name, path in input_paths:
        # Determine output directory
        if folder_name:
            # Batch mode: create subfolder for each drone type
            current_out_root = out_root / folder_name
            print(f"\n{'='*70}")
            print(f"Processing: {folder_name}")
            print(f"{'='*70}")
        else:
            # Traditional mode
            current_out_root = out_root
        
        current_out_root.mkdir(parents=True, exist_ok=True)
        
        # Auto-detect classes if requested
        if args.auto_detect_classes and path.is_dir():
            detected_classes = auto_detect_classes_from_folder(path)
            if detected_classes:
                print(f"Auto-detected classes: {', '.join(detected_classes)}")
                class_map = {label: idx for idx, label in enumerate(detected_classes)}
            else:
                print(f"No classes detected, using provided class map")
                class_map = load_class_map(args.classes, args.class_file)
        else:
            class_map = load_class_map(args.classes, args.class_file)
        
        # Get meta files from current path
        if path.is_dir():
            meta_files = list(path.rglob("*.sigmf-meta"))
        else:
            meta_files = [path]
        
        for meta_path in meta_files:
            print(f"Processing {meta_path}")
            file_start = time.time()
            
            metrics = process_file(
                meta_path,
                class_map,
                current_out_root,
                args.window,
                args.step,
                args.rbw,
                args.navg,
                args.avg_kernel,
                args.dynamic_range,
                args.n_images,
                generate_overlay=not args.no_overlay
            )
            
            file_end = time.time()
            metrics["actual_file_time"] = file_end - file_start
            all_metrics.append(metrics)
            
            print(f"  Completed in {metrics['actual_file_time']:.2f}s")
            print(f"  - File size: {metrics['total_file_size_mb']:.2f} MB (meta: {metrics['meta_file_size_mb']:.3f} MB, data: {metrics['data_file_size_mb']:.2f} MB)")
            print(f"  - Duration: {metrics['total_duration_s']:.2f}s ({metrics['total_samples']:,} samples)")
            print(f"  - Processing rate: {metrics['processing_rate_mb_s']:.2f} MB/s")
            print(f"  - Spectrograms: {metrics['num_spectrograms']} in {metrics['total_spectrogram_time']:.2f}s (avg: {metrics['avg_spectrogram_time']:.4f}s each)")
            print(f"  - Annotations: {metrics['num_annotations_converted']}/{metrics['num_annotations_processed']} converted "
                  f"({metrics['annotation_conversion_rate']*100:.1f}%) in {metrics['total_annotation_time']:.4f}s "
                  f"(avg: {metrics['avg_annotation_conversion_time']:.6f}s per conversion)")
            print(f"  - Image plotting: {metrics['total_image_plot_time']:.2f}s (avg: {metrics['avg_image_plot_time']:.4f}s each)")
            if not args.no_overlay:
                print(f"  - Overlay plotting: {metrics['total_overlay_plot_time']:.2f}s (avg: {metrics['avg_overlay_plot_time']:.4f}s each)")

    total_time = time.time() - total_start_time
    
    # Calculate overall metrics
    total_files = len(all_metrics)
    total_spectrograms = sum(m['num_spectrograms'] for m in all_metrics)
    total_annotations = sum(m['num_annotations'] for m in all_metrics)
    total_annotations_processed = sum(m['num_annotations_processed'] for m in all_metrics)
    total_annotations_converted = sum(m['num_annotations_converted'] for m in all_metrics)
    total_file_size_mb = sum(m['total_file_size_mb'] for m in all_metrics)
    total_samples_processed = sum(m['total_samples'] for m in all_metrics)
    total_duration_processed_s = sum(m['total_duration_s'] for m in all_metrics)
    
    avg_file_time = sum(m['total_file_time'] for m in all_metrics) / max(total_files, 1)
    avg_spectrogram_time = sum(m['total_spectrogram_time'] for m in all_metrics) / max(total_spectrograms, 1)
    avg_annotation_time = sum(m['total_annotation_time'] for m in all_metrics) / max(total_spectrograms, 1)
    avg_annotation_conversion_time = sum(m['total_annotation_time'] for m in all_metrics) / max(total_annotations_converted, 1)
    avg_image_plot_time = sum(m['total_image_plot_time'] for m in all_metrics) / max(total_spectrograms, 1)
    avg_overlay_plot_time = sum(m['total_overlay_plot_time'] for m in all_metrics) / max(total_spectrograms, 1)
    overall_processing_rate_mb_s = total_file_size_mb / total_time if total_time > 0 else 0
    overall_conversion_rate = total_annotations_converted / max(total_annotations_processed, 1)
    
    # Save metrics to file
    metrics_file = out_root / "metrics.txt"
    with open(metrics_file, 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("SigMF GROUNDTRUTH DATASET PROCESSING METRICS\n")
        f.write("=" * 70 + "\n\n")
        
        f.write("=== OVERALL SUMMARY ===\n")
        f.write(f"Total processing time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)\n")
        f.write(f"Total files processed: {total_files}\n")
        f.write(f"Total spectrograms generated: {total_spectrograms}\n")
        f.write(f"Total annotations in files: {total_annotations}\n")
        f.write(f"Total annotations processed: {total_annotations_processed}\n")
        f.write(f"Total annotations converted to YOLO: {total_annotations_converted}\n")
        f.write(f"Annotation conversion rate: {overall_conversion_rate*100:.1f}%\n")
        f.write(f"Overlay generation: {'Disabled (--no-overlay)' if args.no_overlay else 'Enabled'}\n\n")
        
        f.write("=== DATA VOLUME ===\n")
        f.write(f"Total file size processed: {total_file_size_mb:.2f} MB ({total_file_size_mb/1024:.2f} GB)\n")
        f.write(f"Total samples processed: {total_samples_processed:,}\n")
        f.write(f"Total signal duration: {total_duration_processed_s:.2f} seconds ({total_duration_processed_s/60:.2f} minutes)\n")
        f.write(f"Average file size: {total_file_size_mb/max(total_files,1):.2f} MB\n\n")
        
        f.write("=== PROCESSING RATES ===\n")
        f.write(f"Overall processing rate: {overall_processing_rate_mb_s:.2f} MB/s\n")
        f.write(f"Spectrograms per second: {total_spectrograms/total_time:.2f}\n")
        f.write(f"Files per minute: {total_files/(total_time/60):.2f}\n")
        f.write(f"Signal time processed per real time: {total_duration_processed_s/total_time:.2f}x\n\n")
        
        f.write("=== TIME AVERAGES ===\n")
        f.write(f"Average time per file: {avg_file_time:.2f} seconds\n")
        f.write(f"Average time per spectrogram: {avg_spectrogram_time:.4f} seconds\n")
        f.write(f"Average annotation batch time (per segment): {avg_annotation_time:.4f} seconds\n")
        f.write(f"Average annotation conversion time (per annotation): {avg_annotation_conversion_time:.6f} seconds\n")
        f.write(f"  → This is the time to convert one SigMF annotation to YOLO format\n")
        f.write(f"  → Includes: sample→pixel, Hz→pixel, and normalization calculations\n")
        f.write(f"Average image plot time: {avg_image_plot_time:.4f} seconds\n")
        if not args.no_overlay:
            f.write(f"Average overlay plot time: {avg_overlay_plot_time:.4f} seconds\n")
        f.write("\n")
        
        f.write("=== TIME BREAKDOWN (Total) ===\n")
        total_load = sum(m['load_time'] for m in all_metrics)
        total_spec = sum(m['total_spectrogram_time'] for m in all_metrics)
        total_ann = sum(m['total_annotation_time'] for m in all_metrics)
        total_img_plot = sum(m['total_image_plot_time'] for m in all_metrics)
        total_ovr_plot = sum(m['total_overlay_plot_time'] for m in all_metrics)
        
        f.write(f"Loading files: {total_load:.2f}s ({total_load/total_time*100:.1f}%)\n")
        f.write(f"Computing spectrograms: {total_spec:.2f}s ({total_spec/total_time*100:.1f}%)\n")
        f.write(f"Processing annotations: {total_ann:.2f}s ({total_ann/total_time*100:.1f}%)\n")
        f.write(f"Generating image plots: {total_img_plot:.2f}s ({total_img_plot/total_time*100:.1f}%)\n")
        if not args.no_overlay:
            f.write(f"Generating overlay plots: {total_ovr_plot:.2f}s ({total_ovr_plot/total_time*100:.1f}%)\n")
        f.write("\n")
        
        f.write("=== PER-FILE DETAILS ===\n")
        for i, metrics in enumerate(all_metrics, 1):
            f.write(f"\n{'─' * 70}\n")
            f.write(f"File {i}: {metrics['file_name']}\n")
            f.write(f"{'─' * 70}\n")
            f.write(f"  File size: {metrics['total_file_size_mb']:.2f} MB ")
            f.write(f"(meta: {metrics['meta_file_size_mb']:.3f} MB, data: {metrics['data_file_size_mb']:.2f} MB)\n")
            f.write(f"  Signal duration: {metrics['total_duration_s']:.2f}s ({metrics['total_samples']:,} samples)\n")
            f.write(f"  Processing rate: {metrics['processing_rate_mb_s']:.2f} MB/s\n")
            f.write(f"  Total processing time: {metrics['total_file_time']:.2f}s\n")
            f.write(f"  Load time: {metrics['load_time']:.2f}s\n")
            f.write(f"  Spectrograms generated: {metrics['num_spectrograms']}\n")
            f.write(f"    - Computation time: {metrics['total_spectrogram_time']:.2f}s (avg: {metrics['avg_spectrogram_time']:.4f}s each)\n")
            f.write(f"  Annotations:\n")
            f.write(f"    - Total in file: {metrics['num_annotations']}\n")
            f.write(f"    - Processed: {metrics['num_annotations_processed']}\n")
            f.write(f"    - Converted to YOLO: {metrics['num_annotations_converted']}\n")
            f.write(f"    - Conversion rate: {metrics['annotation_conversion_rate']*100:.1f}%\n")
            f.write(f"    - Total conversion time: {metrics['total_annotation_time']:.4f}s\n")
            f.write(f"    - Time per annotation: {metrics['avg_annotation_conversion_time']:.6f}s\n")
            f.write(f"  Image plotting: {metrics['total_image_plot_time']:.2f}s (avg: {metrics['avg_image_plot_time']:.4f}s each)\n")
            if not args.no_overlay:
                f.write(f"  Overlay plotting: {metrics['total_overlay_plot_time']:.2f}s (avg: {metrics['avg_overlay_plot_time']:.4f}s each)\n")
    
    # Print comprehensive summary
    print(f"\n{'='*70}")
    print("PROCESSING COMPLETE")
    print(f"{'='*70}")
    
    print(f"\n=== OVERALL SUMMARY ===")
    print(f"Total time: {total_time:.2f}s ({total_time/60:.2f} minutes)")
    print(f"Files processed: {total_files}")
    print(f"Spectrograms generated: {total_spectrograms}")
    print(f"Annotations in files: {total_annotations}")
    print(f"Annotations processed: {total_annotations_processed}")
    print(f"Annotations converted to YOLO: {total_annotations_converted} ({overall_conversion_rate*100:.1f}%)")
    print(f"Overlay generation: {'Disabled (--no-overlay)' if args.no_overlay else 'Enabled'}")
    
    print(f"\n=== DATA VOLUME ===")
    print(f"Total file size: {total_file_size_mb:.2f} MB ({total_file_size_mb/1024:.2f} GB)")
    print(f"Total samples: {total_samples_processed:,}")
    print(f"Total signal duration: {total_duration_processed_s:.2f}s ({total_duration_processed_s/60:.2f} min)")
    print(f"Average file size: {total_file_size_mb/max(total_files,1):.2f} MB")
    
    print(f"\n=== PROCESSING RATES ===")
    print(f"Overall: {overall_processing_rate_mb_s:.2f} MB/s")
    print(f"Spectrograms/second: {total_spectrograms/total_time:.2f}")
    print(f"Files/minute: {total_files/(total_time/60):.2f}")
    print(f"Speed: {total_duration_processed_s/total_time:.2f}x real-time")
    
    print(f"\n=== TIME BREAKDOWN ===")
    total_load = sum(m['load_time'] for m in all_metrics)
    total_spec = sum(m['total_spectrogram_time'] for m in all_metrics)
    total_ann = sum(m['total_annotation_time'] for m in all_metrics)
    total_img_plot = sum(m['total_image_plot_time'] for m in all_metrics)
    total_ovr_plot = sum(m['total_overlay_plot_time'] for m in all_metrics)
    
    print(f"Loading: {total_load:.2f}s ({total_load/total_time*100:.1f}%)")
    print(f"Spectrograms: {total_spec:.2f}s ({total_spec/total_time*100:.1f}%)")
    print(f"Annotations (SigMF→YOLO conversion): {total_ann:.4f}s ({total_ann/total_time*100:.1f}%)")
    print(f"  → {total_annotations_converted:,} annotations in {total_ann:.4f}s = {avg_annotation_conversion_time:.6f}s per annotation")
    print(f"Image plots: {total_img_plot:.2f}s ({total_img_plot/total_time*100:.1f}%)")
    if not args.no_overlay:
        print(f"Overlay plots: {total_ovr_plot:.2f}s ({total_ovr_plot/total_time*100:.1f}%)")
    
    print(f"\n{'='*70}")
    print(f"Detailed metrics saved to: {metrics_file}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
