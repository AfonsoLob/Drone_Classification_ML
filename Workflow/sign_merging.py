#!/usr/bin/env python3
"""
Spectrogram Merger
Creates combinations of signals using the first 0.1s from each file with proper annotation filtering
"""

# Right now, this script is used to create combinations of signals using the first 0.1s from each file with proper annotation filtering

import os
import random
import glob
import time
import numpy as np
import json
from datetime import datetime
from pathlib import Path
import sigmf
from sigmf import SigMFFile


def extract_drone_type_from_filename(file_path):
    """Extract drone type from folder name"""
    parent_dir = os.path.dirname(file_path)
    folder_name = os.path.basename(parent_dir)
    return folder_name


def write_cf32_data(path: Path, data: np.ndarray) -> None:
    """Write complex data in cf32_le format"""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.asarray(data, dtype=np.complex64).view(np.float32).tofile(path)


def _bytes_per_sample_from_datatype(datatype: str) -> int:
    if not datatype:
        return 8  # default to cf32
    dtype = datatype.lower()
    # determine if complex or real
    is_complex = dtype.startswith('c')
    if dtype.startswith('c') or dtype.startswith('r'):
        dtype = dtype[1:]  # remove leading c/r
    digits = ''.join(ch for ch in dtype if ch.isdigit())
    if digits:
        bits = int(digits)
        if bits <= 0:
            bits = 32
    else:
        bits = 32
    bytes_per_component = max(1, bits // 8)
    components = 2 if is_complex else 1
    return bytes_per_component * components


def estimate_sample_count(meta_path: Path) -> int:
    """Estimate number of samples using metadata or raw file size."""
    try:
        smf = sigmf.sigmffile.fromfile(str(meta_path), skip_checksum=True)
        datatype = smf.get_global_field("core:datatype")
        bytes_per_sample = _bytes_per_sample_from_datatype(datatype)

        data_path = meta_path.with_suffix('.sigmf-data')
        if data_path.exists():
            size_bytes = data_path.stat().st_size
            if size_bytes >= bytes_per_sample > 0:
                return size_bytes // bytes_per_sample

        count = smf.get_global_field("core:sample_count")
        if count is not None:
            return int(count)
        try:
            return int(smf.count_samples())
        except Exception:
            data = smf.read_samples()
            return len(data)
    except Exception:
        return 0


def crop_random_segment(data: np.ndarray, fs: float, duration_s: float) -> tuple:
    """
    Return a random contiguous segment of length duration_s seconds.
    Returns: (cropped_data, start_sample)
    If the signal is shorter than requested, return it unchanged with start=0.
    """
    try:
        segment_len = int(duration_s * fs)
        if segment_len <= 0 or len(data) <= segment_len:
            return data, 0
        
        # Always take the first 0.1s
        return data[:segment_len], 0
    except Exception:
        return data, 0


def filter_annotations_for_segment(
    annotations: list,
    start_sample: int,
    segment_length: int,
    fs: float,
) -> list:
    """
    Filter annotations to only those that overlap with the segment [start_sample, start_sample+segment_length].
    Adjust their timestamps to be relative to the segment start.
    """
    filtered = []
    segment_end = start_sample + segment_length
    if fs <= 0:
        return filtered
    
    segment_start_time = start_sample / fs
    segment_end_time = segment_end / fs
    
    for ann in annotations:
        ann_start = float(ann.get('core:sample_start', 0))
        ann_count = float(ann.get('core:sample_count', 0))
        ann_end = ann_start + ann_count
        
        ann_start_time = ann_start / fs
        ann_end_time = ann_end / fs
        
        # Check if annotation overlaps with our segment
        if ann_end > start_sample and ann_start < segment_end:
            # Calculate overlap
            overlap_start_time = max(ann_start_time, segment_start_time)
            overlap_end_time = min(ann_end_time, segment_end_time)
            
            if overlap_end_time <= overlap_start_time:
                continue
            
            # Create new annotation relative to segment start
            new_ann = ann.copy()
            relative_start_time = max(0.0, overlap_start_time - segment_start_time)
            relative_duration = overlap_end_time - overlap_start_time
            
            new_ann['core:sample_start'] = int(round(relative_start_time * fs))
            new_ann['core:sample_count'] = max(1, int(round(relative_duration * fs)))
            filtered.append(new_ann)
    
    return filtered


def load_signal_with_crop(meta_path: str, crop_duration: float = 0.1):
    """
    Load signal data and crop the first 0.1s segment with corresponding annotations.
    Returns dict with cropped data, metadata, and filtered annotations.
    """
    try:
        meta_path = Path(meta_path)
        smf = sigmf.sigmffile.fromfile(str(meta_path), skip_checksum=True)
        fs = smf.get_global_field(SigMFFile.SAMPLE_RATE_KEY)
        cf = smf.get_capture_info(0).get(SigMFFile.FREQUENCY_KEY, 0)
        datatype = smf.get_global_field(SigMFFile.DATATYPE_KEY)
        data = smf.read_samples()
        
        # Convert integer types to float complex (normalize to -1 to +1 range)
        if 'ci16' in datatype:
            # 16-bit signed integer: range is -32768 to 32767
            data = data.astype(np.complex64) / 32768.0
        elif 'ci8' in datatype:
            # 8-bit signed integer: range is -128 to 127
            data = data.astype(np.complex64) / 128.0
        elif 'cu8' in datatype:
            # 8-bit unsigned integer: range is 0 to 255, center at 127.5
            data = (data.astype(np.complex64) - 127.5) / 127.5
        elif 'cf32' not in datatype and 'cf64' not in datatype:
            # Unknown datatype, try to convert to complex64
            data = data.astype(np.complex64)
        
        # Crop first segment (first 0.1s)
        cropped_data, start_sample = crop_first_segment(data, fs, crop_duration)
        segment_length = len(cropped_data)
        
        # Filter and adjust annotations
        original_annotations = smf._metadata.get('annotations', [])
        filtered_annotations = filter_annotations_for_segment(
            original_annotations, start_sample, segment_length, fs
        )
        
        return {
            'data': cropped_data,
            'fs': fs,
            'cf': cf,
            'annotations': filtered_annotations,
            'file_path': str(meta_path),
            'drone_type': extract_drone_type_from_filename(str(meta_path)),
            'original_start_sample': start_sample,
            'crop_duration': crop_duration,
            'datatype': datatype
        }
    except Exception as e:
        import traceback
        print(f"Error loading {meta_path}: {e}")
        print(traceback.format_exc())
        return None


def create_mixed_signal(signals):
    """
    Mix multiple signals together by resampling to common rate and adding.
    Returns: (mixed_data, sample_rate, center_freq, ratios)
    """
    if not signals:
        return None, None, None, None
    
    # Find the frequency range that covers ALL signals
    # Each signal has a center frequency (cf) and bandwidth (fs)
    min_freq_edge = min(s['cf'] - s['fs']/2 for s in signals)  # Lowest frequency
    max_freq_edge = max(s['cf'] + s['fs']/2 for s in signals)  # Highest frequency
    
    # Calculate required bandwidth to cover all signals
    required_bandwidth = max_freq_edge - min_freq_edge
    
    # The mixed signal's sample rate must be at least the required bandwidth
    # Also take max of individual sample rates to preserve detail
    max_individual_fs = max(s['fs'] for s in signals)
    max_fs = max(required_bandwidth, max_individual_fs)
    
    # Center frequency is the middle of the frequency range
    fc = (min_freq_edge + max_freq_edge) / 2
    
    print(f"  Frequency coverage: {min_freq_edge/1e9:.4f} - {max_freq_edge/1e9:.4f} GHz")
    print(f"  Mixed signal: Fc={fc/1e9:.4f} GHz, Fs={max_fs/1e6:.2f} MHz")
    
    # Find maximum length after resampling
    max_length = max(int(len(s['data']) * max_fs / s['fs']) for s in signals)
    mixed_data = np.zeros(max_length, dtype=np.complex64)
    ratios = []
    
    for signal in signals:
        data = signal['data']
        fs = signal['fs']
        signal_cf = signal['cf']
        
        # Resample if necessary
        if fs != max_fs:
            ratio = max_fs / fs
            new_length = int(len(data) * ratio)
            real = np.interp(np.linspace(0, len(data)-1, new_length), 
                           np.arange(len(data)), data.real)
            imag = np.interp(np.linspace(0, len(data)-1, new_length), 
                           np.arange(len(data)), data.imag)
            data_resampled = real + 1j * imag
        else:
            ratio = 1.0
            data_resampled = data
        
        ratios.append(ratio)
        
        # Frequency shift to position signal correctly in mixed spectrum
        # Signal is baseband (centered at 0), we need to shift it to its offset from mixed_cf
        freq_offset = signal_cf - fc  # How far this signal is from the mixed center
        
        if abs(freq_offset) > 1e-6:  # Only shift if there's a meaningful offset
            # Create time array for the resampled signal
            t = np.arange(len(data_resampled)) / max_fs
            # Frequency shift: multiply by e^(j*2*pi*f*t)
            data_resampled = data_resampled * np.exp(1j * 2 * np.pi * freq_offset * t)
            print(f"    Frequency shift: {freq_offset/1e6:.2f} MHz (cf {signal_cf/1e9:.4f} → mixed {fc/1e9:.4f} GHz)")
        
        # Add to mixed signal
        end_idx = min(len(data_resampled), max_length)
        mixed_data[:end_idx] += data_resampled[:end_idx]
    
    return mixed_data, max_fs, fc, ratios


def save_mixed_metadata(signals, ratios, mixed_data, mixed_fs, mixed_cf, output_path):
    """Save mixed signal metadata and data in SigMF format."""
    try:
        meta_path = Path(output_path)
        data_path = meta_path.with_suffix('.sigmf-data')
        
        # Write data file
        write_cf32_data(data_path, mixed_data)
        
        # Build metadata
        sigmf_metadata = {
            "global": {
                "core:author": "Random Spectrogram Merger",
                "core:datatype": "cf32_le",
                "core:extensions": [{
                    "name": "spar",
                    "optional": True,
                    "version": "0.3.0"
                }],
                "core:hw": "Mixed Signal Generator",
                "core:license": "https://creativecommons.org/licenses/by-nc/4.0/",
                "core:num_channels": 1,
                "core:sample_rate": mixed_fs,
                "core:sample_count": len(mixed_data),
                "core:version": "1.2.5",
                "spar:algorithms": [{
                    "datetime": datetime.now().isoformat() + "Z",
                    "name": "sign_merging.py",
                    "params": {
                        "source_files": [s['file_path'] for s in signals],
                        "drone_types": [s['drone_type'] for s in signals],
                        "crop_duration": signals[0].get('crop_duration', 0.1)
                    },
                    "related_fields": [
                        "core:sample_start", "core:sample_count",
                        "core:freq_lower_edge", "core:freq_upper_edge", "core:label"
                    ],
                    "version": "2.0"
                }]
            },
            "captures": [{
                "core:datetime": datetime.now().isoformat() + "Z",
                "core:frequency": mixed_cf,
                "core:sample_start": 0
            }],
            "annotations": []
        }
        
        # Add annotations from each signal (already filtered and adjusted)
        for signal, ratio in zip(signals, ratios):
            for ann in signal.get('annotations', []):
                # Adjust sample positions for resampling
                ann_start_samples = ann.get('core:sample_start', 0)
                ann_count_samples = ann.get('core:sample_count', 0)
                
                start_time = ann_start_samples / signal['fs']
                duration_time = ann_count_samples / signal['fs']
                
                start = int(round(start_time * mixed_fs))
                length = max(1, int(round(duration_time * mixed_fs)))
                
                if start >= len(mixed_data):
                    continue
                if start + length > len(mixed_data):
                    length = len(mixed_data) - start
                    if length <= 0:
                        continue
                
                # Get annotation frequency range
                freq_lower = float(ann.get('core:freq_lower_edge', signal['cf'] - signal['fs']/2))
                freq_upper = float(ann.get('core:freq_upper_edge', signal['cf'] + signal['fs']/2))
                
                # Verify annotation is within mixed signal's displayable bandwidth
                mixed_freq_min = mixed_cf - mixed_fs/2
                mixed_freq_max = mixed_cf + mixed_fs/2
                
                if freq_lower < mixed_freq_min or freq_upper > mixed_freq_max:
                    print(f"    ⚠️  Warning: Annotation frequency {freq_lower/1e9:.4f}-{freq_upper/1e9:.4f} GHz "
                          f"outside mixed signal range {mixed_freq_min/1e9:.4f}-{mixed_freq_max/1e9:.4f} GHz")
                
                sigmf_metadata['annotations'].append({
                    "core:freq_lower_edge": freq_lower,
                    "core:freq_upper_edge": freq_upper,
                    "core:generator": "sign_merging.py",
                    "core:label": ann.get('core:label', signal['drone_type']),
                    "core:sample_count": length,
                    "core:sample_start": start,
                })
        
        # Write metadata file
        with open(meta_path, 'w') as f:
            json.dump(sigmf_metadata, f, indent=4)
        
        return True
    except Exception as e:
        print(f"Error saving mixed metadata: {e}")
        return False


def get_available_signals(base_data_dir, parent_folders=None):
    """Collect available .sigmf-meta files grouped by parent folder."""
    signals_by_parent = {}

    if not os.path.isdir(base_data_dir):
        return signals_by_parent

    if parent_folders:
        parents = [folder for folder in parent_folders
                   if os.path.isdir(os.path.join(base_data_dir, folder))]
    else:
        parents = [entry.name for entry in os.scandir(base_data_dir) if entry.is_dir()]

    for parent in parents:
        root = os.path.join(base_data_dir, parent)
        pattern = os.path.join(root, "**", "*.sigmf-meta")
        files = glob.glob(pattern, recursive=True)
        if files:
            signals_by_parent[parent] = files

    return signals_by_parent


def create_combination(signals_by_parent, parents, parent_weights, output_dir, combo_id, num_signals=3):
    """Create a single combination of signals from a randomly chosen parent folder."""
    try:
        if not parents or num_signals <= 0:
            return False

        parent = random.choices(parents, weights=parent_weights, k=1)[0] if parent_weights else random.choice(parents)
        files = signals_by_parent.get(parent, [])
        if not files:
            return False

        k = min(num_signals, len(files))
        selected_files = random.sample(files, k)

        signals = []
        for meta_file in selected_files:
            signal_data = load_signal_with_crop(meta_file, crop_duration=0.1)
            if signal_data and len(signal_data['data']) > 0:
                signal_data['parent_folder'] = parent
                signals.append(signal_data)
                print(f"  - Loaded {parent}/{signal_data['drone_type']}: {len(signal_data['data'])} samples, "
                      f"{len(signal_data['annotations'])} annotations")
            else:
                print(f"  - Warning: Failed to load {meta_file}")
                return False

        mixed_data, mixed_fs, mixed_cf, ratios = create_mixed_signal(signals)

        if mixed_data is None:
            return False

        output_path = os.path.join(output_dir, f"mixed_{combo_id}.sigmf-meta")
        success = save_mixed_metadata(signals, ratios, mixed_data, mixed_fs, mixed_cf, output_path)

        return success

    except Exception as e:
        print(f"Error creating combination: {e}")
        return False


def main():
    """Main function"""
    print("=" * 60)
    print("SIGNAL MERGER - First 0.1s Segments")
    print("=" * 60)
    
    start_time = time.time()
    
    # Configuration
    base_data_dir = "./data_dev"
    parent_folders = ["Day1", "Drone_RF_Dataset_Basak"]
    output_dir = "random_combinations"
    num_combinations = 200

    if not os.path.exists(base_data_dir):
        print(f"Error: Data directory not found: {base_data_dir}")
        return

    os.makedirs(output_dir, exist_ok=True)

    # Get available signals
    print("\nScanning for signals...")
    print(f"Base directory: {base_data_dir}")
    if parent_folders:
        print(f"Parent folders filter: {', '.join(parent_folders)}")
    else:
        print("Parent folders filter: ALL")

    signals_by_parent = get_available_signals(base_data_dir, parent_folders)
    if not signals_by_parent:
        print("No signals found; exiting.")
        return

    parents = list(signals_by_parent.keys())
    parent_file_counts = {parent: len(files) for parent, files in signals_by_parent.items()}
    parent_sample_totals = {
        parent: sum(estimate_sample_count(Path(meta)) for meta in files)
        for parent, files in signals_by_parent.items()
    }

    total_files = sum(parent_file_counts.values())
    total_samples = sum(parent_sample_totals.values())

    print(f"Found {total_files} files ({total_samples} samples) across {len(signals_by_parent)} parent folders:")
    for parent in parents:
        print(f"  {parent}: {parent_file_counts[parent]} files, {parent_sample_totals[parent]} samples")

    parent_weights = [parent_sample_totals[parent] for parent in parents]
    if not any(parent_weights):
        parent_weights = None
    
    # Create combinations (3-2-1 pattern)
    print(f"\nCreating {num_combinations} combinations...")
    print("Pattern: 3×3-signal + 2×2-signal + 1×1-signal (repeating)")
    
    successful = 0
    
    for i in range(num_combinations):
        combo_id = i + 1201
        
        # Determine number of signals (3-2-1 pattern)
        pattern_pos = i % 6
        if pattern_pos < 3:
            num_signals = 3
        elif pattern_pos < 5:
            num_signals = 2
        else:
            num_signals = 1
        
        print(f"\nCombination {combo_id} ({num_signals} signals):")
        
        if create_combination(signals_by_parent, parents, parent_weights, output_dir, combo_id, num_signals):
            successful += 1
            if successful % 20 == 0:
                print(f"\n>>> Progress: {successful}/{num_combinations} completed")
    
    # Summary
    total_time = time.time() - start_time
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Successfully created: {successful}/{num_combinations} combinations")
    print(f"Total time: {total_time:.2f}s")
    print(f"Average time: {total_time/max(successful,1):.2f}s per combination")
    print(f"Output directory: {output_dir}")
    
    # Save metrics
    metrics_file = os.path.join(output_dir, "merger_metrics.txt")
    with open(metrics_file, 'w') as f:
        f.write(f"Signal Merger Metrics\n")
        f.write(f"{'='*60}\n\n")
        f.write(f"Total combinations: {successful}/{num_combinations}\n")
        f.write(f"Total time: {total_time:.2f}s\n")
        f.write(f"Average time: {total_time/max(successful,1):.2f}s\n")
        f.write(f"Crop duration: 0.1s per signal\n")
        f.write(f"\nSignals by parent folder (files / samples):\n")
        for parent in parents:
            f.write(f"  {parent}: {parent_file_counts[parent]} files / {parent_sample_totals[parent]} samples\n")
    
    print(f"Metrics saved to: {metrics_file}")


if __name__ == "__main__":
    main()
