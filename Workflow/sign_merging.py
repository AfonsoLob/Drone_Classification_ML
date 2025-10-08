#!/usr/bin/env python3
"""
Random Spectrogram Merger
Creates random combinations of signals with 0.1s segments and proper annotation filtering
"""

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


def crop_first_segment(data: np.ndarray, fs: float, duration_s: float) -> tuple:
    """
    Return the first contiguous segment of length duration_s seconds.
    Returns: (cropped_data, start_sample)
    If the signal is shorter than requested, return it unchanged with start=0.
    """
    try:
        segment_len = int(duration_s * fs)
        if segment_len <= 0 or len(data) <= segment_len:
            return data, 0
        
        # Always take the first segment
        start = 0
        end = segment_len
        return data[start:end], start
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
        data = smf.read_samples()
        
        # Crop first segment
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
            'crop_duration': crop_duration
        }
    except Exception as e:
        print(f"Error loading {meta_path}: {e}")
        return None


def create_mixed_signal(signals):
    """
    Mix multiple signals together by resampling to common rate and adding.
    All signals should already be cropped to 0.1s in load_signal_with_crop.
    Returns: (mixed_data, sample_rate, center_freq, ratios)
    """
    if not signals:
        return None, None, None, None
    
    # Find maximum sample rate and frequency range
    max_fs = max(s['fs'] for s in signals)
    min_cf = min(s['cf'] - s['fs']/2 for s in signals)
    max_cf = max(s['cf'] + s['fs']/2 for s in signals)
    fc = (min_cf + max_cf) / 2
    
    # All signals should be 0.1s, so calculate expected length at max_fs
    expected_length = int(0.1 * max_fs)  # 0.1 seconds at max sample rate
    mixed_data = np.zeros(expected_length, dtype=np.complex64)
    ratios = []
    
    for signal in signals:
        data = signal['data']
        fs = signal['fs']
        
        # Verify this signal is actually 0.1s
        expected_samples = int(0.1 * fs)
        if len(data) != expected_samples:
            print(f"Warning: Signal has {len(data)} samples, expected {expected_samples} for 0.1s at {fs} Hz")
        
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
        
        # Add to mixed signal (should be same length as expected_length)
        end_idx = min(len(data_resampled), expected_length)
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
        
        # Add annotations from each signal (already filtered and adjusted for 0.1s)
        for signal, ratio in zip(signals, ratios):
            for ann in signal.get('annotations', []):
                # Annotations are already adjusted to 0.1s segment in load_signal_with_crop
                # Just need to adjust for resampling ratio
                ann_start_samples = ann.get('core:sample_start', 0)
                ann_count_samples = ann.get('core:sample_count', 0)
                
                # Apply resampling ratio
                start = int(round(ann_start_samples * ratio))
                length = max(1, int(round(ann_count_samples * ratio)))
                
                # Ensure annotation fits within 0.1s at mixed sample rate
                max_samples = len(mixed_data)
                if start >= max_samples:
                    continue
                if start + length > max_samples:
                    length = max_samples - start
                    if length <= 0:
                        continue
                
                sigmf_metadata['annotations'].append({
                    "core:freq_lower_edge": ann.get('core:freq_lower_edge', 
                                                    signal['cf'] - signal['fs']/2),
                    "core:freq_upper_edge": ann.get('core:freq_upper_edge', 
                                                   signal['cf'] + signal['fs']/2),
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
    """Collect available .sigmf-meta files grouped by parent folder and sample rate."""
    signals_by_parent = {}
    signals_by_rate_group = {}

    if not os.path.isdir(base_data_dir):
        return signals_by_parent, signals_by_rate_group

    if parent_folders:
        parents = [folder for folder in parent_folders
                   if os.path.isdir(os.path.join(base_data_dir, folder))]
    else:
        parents = [entry.name for entry in os.scandir(base_data_dir) if entry.is_dir()]

    # Define rate groups based on sample rate compatibility
    # Group 1: Numeric folders (122.88 MHz - can cross-merge)
    rate_group_1 = {"3", "4", "5", "7", "11", "12", "16", "19"}
    # Group 2: drone_test_data (200 MHz - solo only)
    rate_group_2 = {"drone_test_data"}
    # Group 3: Named folders (can cross-merge with each other)
    rate_group_3 = {"DJI_Inspire_2_RC", "DJI_Inspire_2_VL", "DJI_Matrice_300_RC", "DJI_Matrice_300_VL", 
                    "NineEagles", "Q205", "SJRC_F11_Pro", "Spektrum_DX4e", "TaranisQX7_FrSky", "WLtoys"}

    for parent in parents:
        root = os.path.join(base_data_dir, parent)
        pattern = os.path.join(root, "**", "*.sigmf-meta")
        files = glob.glob(pattern, recursive=True)
        if files:
            signals_by_parent[parent] = files
            
            # Group by rate compatibility
            if parent in rate_group_1:
                if "rate_group_1" not in signals_by_rate_group:
                    signals_by_rate_group["rate_group_1"] = []
                signals_by_rate_group["rate_group_1"].extend(files)
            elif parent in rate_group_2:
                # drone_test_data gets its own group (solo only)
                signals_by_rate_group["rate_group_2"] = files
            elif parent in rate_group_3:
                # All named folders go into the same group (can cross-merge)
                if "rate_group_3" not in signals_by_rate_group:
                    signals_by_rate_group["rate_group_3"] = []
                signals_by_rate_group["rate_group_3"].extend(files)

    return signals_by_parent, signals_by_rate_group


def create_combination(signals_by_parent, rate_groups, output_dir, combo_id, num_signals=3):
    """Create a single combination of signals from different folders within a rate group."""
    start_time = time.time()
    metrics = {
        'combo_id': combo_id,
        'num_signals': num_signals,
        'rate_group': None,
        'source_folders': [],
        'input_file_sizes': [],
        'output_file_size': 0,
        'total_samples': 0,
        'total_annotations': 0,
        'load_time': 0,
        'mix_time': 0,
        'save_time': 0,
        'total_time': 0,
        'success': False
    }
    
    try:
        if not rate_groups or num_signals <= 0:
            return False, metrics

        # Choose a rate group
        rate_group = random.choice(rate_groups)
        metrics['rate_group'] = rate_group
        
        # Get all folders in this rate group
        if rate_group == "rate_group_1":
            group_folders = {"3", "4", "5", "7", "11", "12", "16", "19"}
        elif rate_group == "rate_group_2":
            # drone_test_data is solo only (1 signal max)
            group_folders = {"drone_test_data"}
            num_signals = 1  # Force solo for drone_test_data
        elif rate_group == "rate_group_3":
            group_folders = {"DJI_Inspire_2_RC", "DJI_Inspire_2_VL", "DJI_Matrice_300_RC", "DJI_Matrice_300_VL", 
                            "NineEagles", "Q205", "SJRC_F11_Pro", "Spektrum_DX4e", "TaranisQX7_FrSky", "WLtoys"}
        else:
            return False, metrics
        
        # Filter to only folders that have signals
        available_folders = [folder for folder in group_folders if folder in signals_by_parent and signals_by_parent[folder]]
        
        if len(available_folders) < num_signals:
            print(f"  - Warning: Not enough different folders in {rate_group} for {num_signals} signals")
            return False, metrics
        
        # Select different folders (one signal per folder)
        selected_folders = random.sample(available_folders, num_signals)
        metrics['source_folders'] = selected_folders
        
        # Load signals and track timing
        load_start = time.time()
        signals = []
        for folder in selected_folders:
            # Pick one random file from this folder
            files = signals_by_parent[folder]
            meta_file = random.choice(files)
            
            # Track input file size
            meta_path = Path(meta_file)
            data_path = meta_path.with_suffix('.sigmf-data')
            if data_path.exists():
                file_size = data_path.stat().st_size
                metrics['input_file_sizes'].append(file_size)
            
            signal_data = load_signal_with_crop(meta_file, crop_duration=0.1)
            if signal_data and len(signal_data['data']) > 0:
                signal_data['rate_group'] = rate_group
                signal_data['source_folder'] = folder
                signals.append(signal_data)
                metrics['total_samples'] += len(signal_data['data'])
                metrics['total_annotations'] += len(signal_data['annotations'])
                print(f"  - Loaded {folder}: {len(signal_data['data'])} samples, "
                      f"{len(signal_data['annotations'])} annotations")
            else:
                print(f"  - Warning: Failed to load {meta_file}")
                return False, metrics
        
        metrics['load_time'] = time.time() - load_start

        # Mix signals and track timing
        mix_start = time.time()
        mixed_data, mixed_fs, mixed_cf, ratios = create_mixed_signal(signals)
        metrics['mix_time'] = time.time() - mix_start

        if mixed_data is None:
            return False, metrics

        # Save mixed signal and track timing
        save_start = time.time()
        output_path = os.path.join(output_dir, f"mixed_{combo_id}.sigmf-meta")
        success = save_mixed_metadata(signals, ratios, mixed_data, mixed_fs, mixed_cf, output_path)
        metrics['save_time'] = time.time() - save_start
        
        # Track output file size
        if success:
            data_path = Path(output_path).with_suffix('.sigmf-data')
            if data_path.exists():
                metrics['output_file_size'] = data_path.stat().st_size
        
        metrics['total_time'] = time.time() - start_time
        metrics['success'] = success

        return success, metrics

    except Exception as e:
        print(f"Error creating combination: {e}")
        metrics['total_time'] = time.time() - start_time
        return False, metrics


def main():
    """Main function"""
    print("=" * 60)
    print("SIGNAL MERGER - Random 0.1s Segments")
    print("=" * 60)
    
    start_time = time.time()
    
    # Configuration
    base_data_dir = "./data_dev/Drone_RF_Dataset_Basak"
    output_dir = "random_combinations"
    num_combinations = 1000

    if not os.path.exists(base_data_dir):
        print(f"Error: Data directory not found: {base_data_dir}")
        return

    os.makedirs(output_dir, exist_ok=True)

    # Get available signals
    print("\nScanning for signals...")
    print(f"Base directory: {base_data_dir}")

    signals_by_parent, signals_by_rate_group = get_available_signals(base_data_dir)
    if not signals_by_rate_group:
        print("No signals found; exiting.")
        return

    rate_groups = list(signals_by_rate_group.keys())
    rate_group_file_counts = {group: len(files) for group, files in signals_by_rate_group.items()}
    rate_group_sample_totals = {
        group: sum(estimate_sample_count(Path(meta)) for meta in files)
        for group, files in signals_by_rate_group.items()
    }

    total_files = sum(rate_group_file_counts.values())
    total_samples = sum(rate_group_sample_totals.values())

    print(f"Found {total_files} files ({total_samples} samples) across {len(signals_by_rate_group)} rate groups:")
    for group in rate_groups:
        print(f"  {group}: {rate_group_file_counts[group]} files, {rate_group_sample_totals[group]} samples")
    
    # Create combinations with balanced distribution
    print(f"\nCreating {num_combinations} combinations...")
    print("Balanced distribution across rate groups:")
    print("  - rate_group_1: Numeric folders (3,4,5,7,11,12,16,19) - 122.88 MHz (can cross-merge)")
    print("  - rate_group_2: drone_test_data - 200 MHz (solo only)")
    print("  - rate_group_3: Named folders (DJI_Inspire_2_RC, NineEagles, etc.) (can cross-merge)")
    
    successful = 0
    all_metrics = []
    
    # Calculate balanced distribution
    group_weights = {}
    for group in rate_groups:
        if group in signals_by_rate_group:
            file_count = len(signals_by_rate_group[group])
            group_weights[group] = file_count
        else:
            group_weights[group] = 0
    
    print(f"\nRate group file counts: {group_weights}")
    
    for i in range(num_combinations):
        combo_id = i + 1501
        
        # Determine number of signals (3-2-1 pattern)
        pattern_pos = i % 6
        if pattern_pos < 3:
            num_signals = 3
        elif pattern_pos < 5:
            num_signals = 2
        else:
            num_signals = 1
        
        print(f"\nCombination {combo_id} ({num_signals} signals):")
        
        success, metrics = create_combination(signals_by_parent, rate_groups, output_dir, combo_id, num_signals)
        all_metrics.append(metrics)
        
        if success:
            successful += 1
            print(f"  ✓ Completed in {metrics['total_time']:.2f}s (load: {metrics['load_time']:.2f}s, "
                  f"mix: {metrics['mix_time']:.2f}s, save: {metrics['save_time']:.2f}s)")
            if successful % 20 == 0:
                print(f"\n>>> Progress: {successful}/{num_combinations} completed")
        else:
            print(f"  ✗ Failed after {metrics['total_time']:.2f}s")
    
    # Summary
    total_time = time.time() - start_time
    
    # Calculate detailed metrics
    successful_metrics = [m for m in all_metrics if m['success']]
    failed_metrics = [m for m in all_metrics if not m['success']]
    
    if successful_metrics:
        avg_total_time = np.mean([m['total_time'] for m in successful_metrics])
        avg_load_time = np.mean([m['load_time'] for m in successful_metrics])
        avg_mix_time = np.mean([m['mix_time'] for m in successful_metrics])
        avg_save_time = np.mean([m['save_time'] for m in successful_metrics])
        
        total_input_size = sum(sum(m['input_file_sizes']) for m in successful_metrics)
        total_output_size = sum(m['output_file_size'] for m in successful_metrics)
        total_samples_processed = sum(m['total_samples'] for m in successful_metrics)
        total_annotations_processed = sum(m['total_annotations'] for m in successful_metrics)
        
        # Rate group breakdown
        rate_group_stats = {}
        for m in successful_metrics:
            group = m['rate_group']
            if group not in rate_group_stats:
                rate_group_stats[group] = {'count': 0, 'total_time': 0, 'avg_time': 0}
            rate_group_stats[group]['count'] += 1
            rate_group_stats[group]['total_time'] += m['total_time']
        
        for group in rate_group_stats:
            rate_group_stats[group]['avg_time'] = rate_group_stats[group]['total_time'] / rate_group_stats[group]['count']
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Successfully created: {successful}/{num_combinations} combinations")
    print(f"Failed: {len(failed_metrics)} combinations")
    print(f"Total time: {total_time:.2f}s")
    
    if successful_metrics:
        print(f"\nPERFORMANCE METRICS:")
        print(f"Average time per combination: {avg_total_time:.2f}s")
        print(f"  - Load time: {avg_load_time:.2f}s ({avg_load_time/avg_total_time*100:.1f}%)")
        print(f"  - Mix time: {avg_mix_time:.2f}s ({avg_mix_time/avg_total_time*100:.1f}%)")
        print(f"  - Save time: {avg_save_time:.2f}s ({avg_save_time/avg_total_time*100:.1f}%)")
        
        print(f"\nDATA PROCESSING:")
        print(f"Total samples processed: {total_samples_processed:,}")
        print(f"Total annotations processed: {total_annotations_processed:,}")
        print(f"Total input data size: {total_input_size / (1024*1024):.1f} MB")
        print(f"Total output data size: {total_output_size / (1024*1024):.1f} MB")
        print(f"Compression ratio: {total_input_size / max(total_output_size, 1):.2f}x")
        
        print(f"\nRATE GROUP PERFORMANCE:")
        for group, stats in rate_group_stats.items():
            print(f"  {group}: {stats['count']} combinations, avg {stats['avg_time']:.2f}s each")
    
    print(f"\nOutput directory: {output_dir}")
    
    # Save detailed metrics
    metrics_file = os.path.join(output_dir, "merger_metrics.txt")
    with open(metrics_file, 'w') as f:
        f.write(f"Signal Merger Detailed Metrics\n")
        f.write(f"{'='*60}\n\n")
        f.write(f"Total combinations: {successful}/{num_combinations}\n")
        f.write(f"Failed combinations: {len(failed_metrics)}\n")
        f.write(f"Total time: {total_time:.2f}s\n")
        f.write(f"Crop duration: 0.1s per signal\n\n")
        
        if successful_metrics:
            f.write(f"PERFORMANCE METRICS:\n")
            f.write(f"Average time per combination: {avg_total_time:.2f}s\n")
            f.write(f"  - Load time: {avg_load_time:.2f}s ({avg_load_time/avg_total_time*100:.1f}%)\n")
            f.write(f"  - Mix time: {avg_mix_time:.2f}s ({avg_mix_time/avg_total_time*100:.1f}%)\n")
            f.write(f"  - Save time: {avg_save_time:.2f}s ({avg_save_time/avg_total_time*100:.1f}%)\n\n")
            
            f.write(f"DATA PROCESSING:\n")
            f.write(f"Total samples processed: {total_samples_processed:,}\n")
            f.write(f"Total annotations processed: {total_annotations_processed:,}\n")
            f.write(f"Total input data size: {total_input_size / (1024*1024):.1f} MB\n")
            f.write(f"Total output data size: {total_output_size / (1024*1024):.1f} MB\n")
            f.write(f"Compression ratio: {total_input_size / max(total_output_size, 1):.2f}x\n\n")
            
            f.write(f"RATE GROUP PERFORMANCE:\n")
            for group, stats in rate_group_stats.items():
                f.write(f"  {group}: {stats['count']} combinations, avg {stats['avg_time']:.2f}s each\n")
            f.write(f"\n")
        
        f.write(f"Signals by rate group (files / samples):\n")
        for group in rate_groups:
            f.write(f"  {group}: {rate_group_file_counts[group]} files / {rate_group_sample_totals[group]} samples\n")
        
        f.write(f"\nDETAILED COMBINATION METRICS:\n")
        f.write(f"{'ID':<6} {'Success':<7} {'Time':<8} {'Load':<8} {'Mix':<8} {'Save':<8} {'Samples':<10} {'Annotations':<12} {'Rate Group':<15}\n")
        f.write(f"{'-'*6} {'-'*7} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*10} {'-'*12} {'-'*15}\n")
        
        for m in all_metrics:
            f.write(f"{m['combo_id']:<6} {'✓' if m['success'] else '✗':<7} "
                   f"{m['total_time']:<8.2f} {m['load_time']:<8.2f} {m['mix_time']:<8.2f} {m['save_time']:<8.2f} "
                   f"{m['total_samples']:<10} {m['total_annotations']:<12} {m['rate_group']:<15}\n")
    
    print(f"Detailed metrics saved to: {metrics_file}")


if __name__ == "__main__":
    main()