#!/usr/bin/env python3
"""
Signal Merger Day 1 - IMPROVED VERSION
Creates mixed signals only from numeric folders (3, 4, 5, 7, 11, 12, 16, 19)
With proper signal mixing, normalization, and frequency handling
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
from scipy import signal as sp_signal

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
        return 8
    dtype = datatype.lower()
    is_complex = dtype.startswith('c')
    if dtype.startswith('c') or dtype.startswith('r'):
        dtype = dtype[1:]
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

def proper_resample(data, old_rate, new_rate):
    """
    Properly resample complex IQ data using scipy.signal.resample_poly
    Preserves complex signal properties better than interpolation
    """
    if old_rate == new_rate:
        return data, 1.0
    
    ratio = new_rate / old_rate
    
    # Use resample_poly for better quality (supports fractional resampling)
    # Find good integer ratio approximation
    from fractions import Fraction
    frac = Fraction(new_rate / old_rate).limit_denominator(1000)
    up = frac.numerator
    down = frac.denominator
    
    try:
        # Resample real and imaginary parts separately with proper filtering
        resampled_real = sp_signal.resample_poly(data.real, up, down)
        resampled_imag = sp_signal.resample_poly(data.imag, up, down)
        resampled = resampled_real + 1j * resampled_imag
        return resampled, ratio
    except Exception as e:
        print(f"Warning: resample_poly failed, falling back to basic interpolation: {e}")
        # Fallback to basic interpolation
        new_length = int(len(data) * ratio)
        real = np.interp(np.linspace(0, len(data)-1, new_length),
                         np.arange(len(data)), data.real)
        imag = np.interp(np.linspace(0, len(data)-1, new_length),
                         np.arange(len(data)), data.imag)
        return real + 1j * imag, ratio

def apply_frequency_shift(data, shift_hz, sample_rate):
    """
    Shift signal in frequency domain by multiplying with complex exponential
    """
    if abs(shift_hz) < 1:  # No meaningful shift
        return data
    
    t = np.arange(len(data)) / sample_rate
    shift = np.exp(2j * np.pi * shift_hz * t)
    return data * shift

def normalize_signal_power(data, target_power=1.0):
    """
    Normalize signal to target power level
    Prevents clipping when mixing signals
    """
    current_power = np.mean(np.abs(data) ** 2)
    if current_power > 0:
        scale = np.sqrt(target_power / current_power)
        return data * scale
    return data

def load_signal_full(meta_path: str):
    """
    Load full signal data without any cropping.
    Returns dict with full data, metadata, and annotations.
    """
    try:
        meta_path = Path(meta_path)
        smf = sigmf.sigmffile.fromfile(str(meta_path), skip_checksum=True)
        fs = smf.get_global_field(SigMFFile.SAMPLE_RATE_KEY)
        cf = smf.get_capture_info(0).get(SigMFFile.FREQUENCY_KEY, 0)
        data = smf.read_samples()
        
        # Get all annotations
        original_annotations = smf._metadata.get('annotations', [])
        
        return {
            'data': data,
            'fs': fs,
            'cf': cf,
            'annotations': original_annotations,
            'file_path': str(meta_path),
            'drone_type': extract_drone_type_from_filename(str(meta_path)),
        }
    except Exception as e:
        print(f"Error loading {meta_path}: {e}")
        return None

def create_mixed_signal_improved(signals, mixing_strategy='balanced', max_length_samples=None):
    """
    Mix multiple signals with proper handling of:
    - Sample rate conversion
    - Frequency alignment
    - Power normalization
    - Length matching
    
    Args:
        signals: List of signal dicts
        mixing_strategy: 'balanced' (equal power) or 'natural' (keep original power)
        max_length_samples: Maximum output length in samples (None = auto)
    
    Returns: (mixed_data, sample_rate, center_freq, ratios, processing_info)
    """
    if not signals:
        return None, None, None, None, None
    
    processing_info = {
        'num_signals': len(signals),
        'original_lengths': [len(s['data']) for s in signals],
        'original_rates': [s['fs'] for s in signals],
        'original_freqs': [s['cf'] for s in signals],
        'resampling_ratios': [],
        'frequency_shifts': [],
        'normalization_factors': [],
    }
    
    # Determine common parameters
    max_fs = max(s['fs'] for s in signals)
    
    # Use average center frequency as target
    avg_cf = np.mean([s['cf'] for s in signals])
    
    # Determine length: use the median length to avoid extreme outliers
    lengths_after_resampling = [int(len(s['data']) * max_fs / s['fs']) for s in signals]
    target_length = int(np.median(lengths_after_resampling))
    
    # Apply max length constraint if specified
    if max_length_samples is not None and target_length > max_length_samples:
        target_length = max_length_samples
        print(f"  Note: Limiting output to {max_length_samples:,} samples (was {int(np.median(lengths_after_resampling)):,})")
    
    # Safety check: prevent extremely large outputs
    max_safe_length = 50_000_000  # 50M samples = ~200MB
    if target_length > max_safe_length:
        print(f"  WARNING: Target length {target_length:,} exceeds safe limit. Capping at {max_safe_length:,}")
        target_length = max_safe_length
    
    print(f"  Mixing parameters: fs={max_fs/1e6:.1f} MHz, cf={avg_cf/1e6:.1f} MHz, length={target_length:,} samples")
    
    # Process each signal
    processed_signals = []
    
    for i, signal in enumerate(signals):
        data = signal['data']
        fs = signal['fs']
        cf = signal['cf']
        
        # Step 1: Resample to common rate
        if fs != max_fs:
            data, ratio = proper_resample(data, fs, max_fs)
            processing_info['resampling_ratios'].append(ratio)
        else:
            ratio = 1.0
            processing_info['resampling_ratios'].append(1.0)
        
        # Step 2: Apply frequency shift to align to common center frequency
        freq_shift = cf - avg_cf
        if abs(freq_shift) > max_fs * 0.01:  # Only shift if > 1% of bandwidth
            data = apply_frequency_shift(data, freq_shift, max_fs)
            processing_info['frequency_shifts'].append(freq_shift)
        else:
            processing_info['frequency_shifts'].append(0)
        
        # Step 3: Trim or pad to target length
        if len(data) > target_length:
            # Randomly crop from middle section to preserve signal characteristics
            start_idx = (len(data) - target_length) // 2
            data = data[start_idx:start_idx + target_length]
        elif len(data) < target_length:
            # Pad with zeros at the end
            pad_width = target_length - len(data)
            data = np.pad(data, (0, pad_width), mode='constant')
        
        # Step 4: Normalize power
        if mixing_strategy == 'balanced':
            # Equal power for all signals
            target_power = 1.0 / len(signals)  # Distribute power evenly
            data = normalize_signal_power(data, target_power)
            processing_info['normalization_factors'].append(np.sqrt(target_power))
        else:
            # Keep natural power but prevent clipping
            processing_info['normalization_factors'].append(1.0)
        
        processed_signals.append({
            'data': data,
            'ratio': ratio,
            'original_signal': signal
        })
    
    # Mix signals by simple addition (now safe due to normalization)
    mixed_data = np.zeros(target_length, dtype=np.complex64)
    ratios = []
    
    for proc_sig in processed_signals:
        mixed_data += proc_sig['data']
        ratios.append(proc_sig['ratio'])
    
    # Final normalization to prevent clipping
    max_val = np.max(np.abs(mixed_data))
    if max_val > 1.0:
        mixed_data = mixed_data / max_val
        processing_info['final_normalization'] = max_val
    else:
        processing_info['final_normalization'] = 1.0
    
    return mixed_data, max_fs, avg_cf, ratios, processing_info

def convert_to_serializable(obj):
    """Convert numpy types to native Python types for JSON serialization"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_to_serializable(val) for key, val in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(item) for item in obj]
    return obj

def save_mixed_metadata(signals, ratios, mixed_data, mixed_fs, mixed_cf, output_path, processing_info=None):
    """Save mixed signal metadata and data in SigMF format."""
    try:
        meta_path = Path(output_path)
        data_path = meta_path.with_suffix('.sigmf-data')
        
        # Write data file
        write_cf32_data(data_path, mixed_data)
        
        # Convert processing_info to serializable format
        if processing_info:
            processing_info = convert_to_serializable(processing_info)
        
        # Build metadata
        sigmf_metadata = {
            "global": {
                "core:author": "Day 1 Signal Merger (Improved)",
                "core:datatype": "cf32_le",
                "core:extensions": [{
                    "name": "spar",
                    "optional": True,
                    "version": "0.3.0"
                }],
                "core:hw": "Mixed Signal Generator Day 1 v2",
                "core:license": "https://creativecommons.org/licenses/by-nc/4.0/",
                "core:num_channels": 1,
                "core:sample_rate": float(mixed_fs),
                "core:sample_count": int(len(mixed_data)),
                "core:version": "1.2.5",
                "spar:algorithms": [{
                    "datetime": datetime.now().isoformat() + "Z",
                    "name": "sign_merging_day1_improved.py",
                    "params": {
                        "source_files": [s['file_path'] for s in signals],
                        "drone_types": [s['drone_type'] for s in signals],
                        "full_signals": True,
                        "mixing_strategy": "balanced",
                        "processing_info": processing_info
                    },
                    "related_fields": [
                        "core:sample_start", "core:sample_count",
                        "core:freq_lower_edge", "core:freq_upper_edge", "core:label"
                    ],
                    "version": "2.1"
                }]
            },
            "captures": [{
                "core:datetime": datetime.now().isoformat() + "Z",
                "core:frequency": float(mixed_cf),
                "core:sample_start": 0
            }],
            "annotations": []
        }
        
        # Add annotations from each signal
        for signal, ratio in zip(signals, ratios):
            for ann in signal.get('annotations', []):
                ann_start_samples = ann.get('core:sample_start', 0)
                ann_count_samples = ann.get('core:sample_count', 0)
                
                # Apply resampling ratio
                start = int(round(ann_start_samples * ratio))
                length = max(1, int(round(ann_count_samples * ratio)))
                
                # Ensure annotation fits within mixed signal length
                max_samples = len(mixed_data)
                if start >= max_samples:
                    continue
                if start + length > max_samples:
                    length = max_samples - start
                if length <= 0:
                    continue
                
                sigmf_metadata['annotations'].append({
                    "core:freq_lower_edge": float(ann.get('core:freq_lower_edge',
                                                    signal['cf'] - signal['fs']/2)),
                    "core:freq_upper_edge": float(ann.get('core:freq_upper_edge',
                                                   signal['cf'] + signal['fs']/2)),
                    "core:generator": "sign_merging_day1_improved.py",
                    "core:label": str(ann.get('core:label', signal['drone_type'])),
                    "core:sample_count": int(length),
                    "core:sample_start": int(start),
                })
        
        # Write metadata file
        with open(meta_path, 'w') as f:
            json.dump(sigmf_metadata, f, indent=4)
        
        return True
    except Exception as e:
        print(f"Error saving mixed metadata: {e}")
        return False

def get_numeric_folder_signals(base_data_dir):
    """Get signals only from numeric folders (3, 4, 5, 7, 11, 12, 16, 19)"""
    signals_by_folder = {}
    numeric_folders = ["3", "4", "5", "7", "11", "12", "16", "19"]
    
    for folder in numeric_folders:
        folder_path = os.path.join(base_data_dir, folder)
        if os.path.exists(folder_path):
            pattern = os.path.join(folder_path, "**", "*.sigmf-meta")
            files = glob.glob(pattern, recursive=True)
            if files:
                signals_by_folder[folder] = files
                print(f"Found {len(files)} signals in folder {folder}")
    
    return signals_by_folder

def create_combination_day1(signals_by_folder, output_dir, combo_id, num_signals=3):
    """Create a single combination of signals from different numeric folders"""
    start_time = time.time()
    
    metrics = {
        'combo_id': combo_id,
        'num_signals': num_signals,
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
        # Get available folders
        available_folders = [folder for folder in signals_by_folder.keys() if signals_by_folder[folder]]
        
        if len(available_folders) < num_signals:
            print(f"  - Warning: Not enough different folders for {num_signals} signals")
            return False, metrics
        
        # Select different folders
        selected_folders = random.sample(available_folders, num_signals)
        metrics['source_folders'] = selected_folders
        
        # Load signals
        load_start = time.time()
        signals = []
        
        for folder in selected_folders:
            files = signals_by_folder[folder]
            meta_file = random.choice(files)
            
            meta_path = Path(meta_file)
            data_path = meta_path.with_suffix('.sigmf-data')
            if data_path.exists():
                file_size = data_path.stat().st_size
                metrics['input_file_sizes'].append(file_size)
            
            signal_data = load_signal_full(meta_file)
            if signal_data and len(signal_data['data']) > 0:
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
        
        # Mix signals with improved method
        mix_start = time.time()
        mixed_data, mixed_fs, mixed_cf, ratios, processing_info = create_mixed_signal_improved(signals)
        metrics['mix_time'] = time.time() - mix_start
        
        if mixed_data is None:
            return False, metrics
        
        # Save mixed signal
        save_start = time.time()
        output_path = os.path.join(output_dir, f"mixed_{combo_id}.sigmf-meta")
        success = save_mixed_metadata(signals, ratios, mixed_data, mixed_fs, mixed_cf, 
                                     output_path, processing_info)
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
    print("SIGNAL MERGER DAY 1 - IMPROVED VERSION")
    print("Numeric Folders Only (3, 4, 5, 7, 11, 12, 16, 19)")
    print("=" * 60)
    
    start_time = time.time()
    
    # Configuration
    base_data_dir = "./data_dev/Drone_RF_Dataset_Basak"
    output_dir = "output_merged_signal_day1"
    num_combinations = 200
    max_length_samples = 10_000_000  # Limit to 10M samples (~40MB per file)
    
    print(f"\nConfiguration:")
    print(f"  Max output length: {max_length_samples:,} samples")
    print(f"  Target combinations: {num_combinations}")
    
    if not os.path.exists(base_data_dir):
        print(f"Error: Data directory not found: {base_data_dir}")
        return
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Get signals from numeric folders only
    print("\nScanning for signals in numeric folders...")
    print(f"Base directory: {base_data_dir}")
    print("Folders: 3, 4, 5, 7, 11, 12, 16, 19")
    
    signals_by_folder = get_numeric_folder_signals(base_data_dir)
    
    if not signals_by_folder:
        print("No signals found in numeric folders; exiting.")
        return
    
    total_files = sum(len(files) for files in signals_by_folder.values())
    print(f"Found {total_files} files across {len(signals_by_folder)} numeric folders")
    
    # Create combinations
    print(f"\nCreating {num_combinations} combinations...")
    print("Using IMPROVED mixing with:")
    print("  - Proper resampling (scipy)")
    print("  - Frequency alignment")
    print("  - Power normalization")
    print("  - Anti-clipping protection")
    
    successful = 0
    all_metrics = []
    
    for i in range(num_combinations):
        combo_id = i + 1
        num_signals = 2 if i % 2 == 0 else 3
        
        print(f"\nCombination {combo_id} ({num_signals} signals):")
        success, metrics = create_combination_day1(signals_by_folder, output_dir, combo_id, num_signals)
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
        
        print("\n" + "=" * 60)
        print("DAY 1 SUMMARY (IMPROVED)")
        print("=" * 60)
        print(f"Successfully created: {successful}/{num_combinations} combinations")
        print(f"Failed: {len(failed_metrics)} combinations")
        print(f"Total time: {total_time:.2f}s")
        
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
        
        print(f"\nIMPROVEMENTS:")
        print(f"  ✓ Proper signal resampling with scipy")
        print(f"  ✓ Frequency alignment to common center freq")
        print(f"  ✓ Balanced power normalization")
        print(f"  ✓ Anti-clipping protection")
        print(f"  ✓ Median length selection")
        
        print(f"\nOutput directory: {output_dir}")
        print(f"Ready for YOLO training with multi-class labels")

if __name__ == "__main__":
    main()