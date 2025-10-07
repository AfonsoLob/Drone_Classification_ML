import argparse
import time
import sigmf
from sigmf import SigMFFile
from pathlib import Path
import os

def main():
    ap = argparse.ArgumentParser(description='Delete ALL annotations from SigMF metadata files')
    ap.add_argument('filepath', type=str, nargs='+', help='Path to SigMF file or folder')
    ap.add_argument('--dry-run', action='store_true', help='Show what would be deleted without making changes')
    ap.add_argument('--output-metrics', type=str, help='Path to save metrics file')
    args = ap.parse_args()

    # Start overall timing
    total_start_time = time.time()
    
    print('Processing:')
    total_files = 0
    total_annotations_removed = 0
    total_load_time = 0.0
    total_deletion_time = 0.0
    total_save_time = 0.0
    total_meta_size = 0
    total_data_size = 0
    
    # Per-file metrics collection
    file_metrics = []
    
    for path in args.filepath:
        # get file paths
        files = Path(path)
        if files.is_dir():
            files = list(files.rglob('*.sigmf-meta'))
        else:
            files = [files]
        
        # process all files
        for filename in files:
            file_start_time = time.time()
            file_metrics_entry = {
                "filename": str(filename),
                "load_time": 0.0,
                "deletion_time": 0.0,
                "save_time": 0.0,
                "total_time": 0.0,
                "annotations_found": 0,
                "annotations_removed": 0,
                "meta_size_bytes": 0,
                "data_size_bytes": 0,
                "total_size_bytes": 0,
                "meta_size_mb": 0.0,
                "data_size_mb": 0.0,
                "total_size_mb": 0.0,
                "success": False,
                "error": None
            }
            
            try:
                # Get file sizes
                meta_file = Path(filename)
                meta_size = os.path.getsize(meta_file) if meta_file.exists() else 0
                
                # Get corresponding .sigmf-data file size
                data_file = meta_file.with_suffix('.sigmf-data')
                data_size = os.path.getsize(data_file) if data_file.exists() else 0
                
                file_metrics_entry["meta_size_bytes"] = meta_size
                file_metrics_entry["data_size_bytes"] = data_size
                file_metrics_entry["total_size_bytes"] = meta_size + data_size
                file_metrics_entry["meta_size_mb"] = meta_size / (1024 * 1024)
                file_metrics_entry["data_size_mb"] = data_size / (1024 * 1024)
                file_metrics_entry["total_size_mb"] = (meta_size + data_size) / (1024 * 1024)
                
                total_meta_size += meta_size
                total_data_size += data_size
                
                # Load SigMF file
                load_start = time.time()
                sig = sigmf.sigmffile.fromfile(str(filename), skip_checksum=True)
                load_time = time.time() - load_start
                total_load_time += load_time
                file_metrics_entry["load_time"] = load_time
                
                print(f"Processing: {filename} (meta: {meta_size/(1024*1024):.2f} MB, data: {data_size/(1024*1024):.2f} MB)")
                
                # Get current annotations count
                annotations = sig._metadata.get(SigMFFile.ANNOTATION_KEY, [])
                annotation_count = len(annotations)
                file_metrics_entry["annotations_found"] = annotation_count
                
                if annotation_count > 0:
                    print(f"  Found {annotation_count} annotations")
                    
                    if not args.dry_run:
                        # Clear all annotations
                        deletion_start = time.time()
                        sig._metadata[SigMFFile.ANNOTATION_KEY] = []
                        deletion_time = time.time() - deletion_start
                        total_deletion_time += deletion_time
                        file_metrics_entry["deletion_time"] = deletion_time
                        
                        # Save file
                        save_start = time.time()
                        sig.tofile(filename)
                        save_time = time.time() - save_start
                        total_save_time += save_time
                        file_metrics_entry["save_time"] = save_time
                        
                        print(f"  Removed {annotation_count} annotations")
                        file_metrics_entry["annotations_removed"] = annotation_count
                    else:
                        print(f"  [DRY RUN] Would remove {annotation_count} annotations")
                        file_metrics_entry["annotations_removed"] = annotation_count
                    
                    total_annotations_removed += annotation_count
                else:
                    print(f"  No annotations found")
                
                file_metrics_entry["success"] = True
                total_files += 1
                
            except Exception as e:
                print(f"Error processing {filename}: {e}")
                file_metrics_entry["error"] = str(e)
                continue
            
            file_metrics_entry["total_time"] = time.time() - file_start_time
            file_metrics.append(file_metrics_entry)
    
    total_time = time.time() - total_start_time
    
    # Calculate averages
    successful_files = [f for f in file_metrics if f["success"]]
    avg_load_time = total_load_time / max(len(successful_files), 1)
    avg_deletion_time = total_deletion_time / max(len(successful_files), 1)
    avg_save_time = total_save_time / max(len(successful_files), 1)
    avg_file_time = sum(f["total_time"] for f in successful_files) / max(len(successful_files), 1)
    
    # Calculate size-related metrics
    total_size_bytes = total_meta_size + total_data_size
    total_size_mb = total_size_bytes / (1024 * 1024)
    avg_meta_size_mb = (total_meta_size / max(len(successful_files), 1)) / (1024 * 1024)
    avg_data_size_mb = (total_data_size / max(len(successful_files), 1)) / (1024 * 1024)
    avg_total_size_mb = (total_size_bytes / max(len(successful_files), 1)) / (1024 * 1024)
    
    # Calculate processing rates
    processing_rate_mb_s = total_size_mb / total_time if total_time > 0 else 0
    load_rate_mb_s = total_size_mb / total_load_time if total_load_time > 0 else 0
    
    # Save metrics if requested
    if args.output_metrics:
        metrics_file = Path(args.output_metrics)
        metrics_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(metrics_file, 'w') as f:
            f.write("=== Annotation Deletion Processing Metrics ===\n\n")
            f.write(f"Total processing time: {total_time:.2f} seconds\n")
            f.write(f"Total files processed: {total_files}\n")
            f.write(f"Successful files: {len(successful_files)}\n")
            f.write(f"Failed files: {len(file_metrics) - len(successful_files)}\n")
            if args.dry_run:
                f.write(f"Total annotations that would be removed: {total_annotations_removed}\n\n")
            else:
                f.write(f"Total annotations removed: {total_annotations_removed}\n\n")
            
            f.write("=== File Size Metrics ===\n")
            f.write(f"Total meta file size: {total_meta_size / (1024*1024):.2f} MB ({total_meta_size:,} bytes)\n")
            f.write(f"Total data file size: {total_data_size / (1024*1024):.2f} MB ({total_data_size:,} bytes)\n")
            f.write(f"Total combined size: {total_size_mb:.2f} MB ({total_size_bytes:,} bytes)\n")
            f.write(f"Average meta file size: {avg_meta_size_mb:.2f} MB\n")
            f.write(f"Average data file size: {avg_data_size_mb:.2f} MB\n")
            f.write(f"Average combined size: {avg_total_size_mb:.2f} MB\n\n")
            
            f.write("=== Processing Rates ===\n")
            f.write(f"Overall processing rate: {processing_rate_mb_s:.2f} MB/s\n")
            f.write(f"Load processing rate: {load_rate_mb_s:.2f} MB/s\n\n")
            
            f.write("=== Overall Averages ===\n")
            f.write(f"Average time per file: {avg_file_time:.2f} seconds\n")
            f.write(f"Average load time: {avg_load_time:.2f} seconds\n")
            f.write(f"Average deletion time: {avg_deletion_time:.2f} seconds\n")
            f.write(f"Average save time: {avg_save_time:.2f} seconds\n\n")
            
            f.write("=== Time Breakdown ===\n")
            f.write(f"Total load time: {total_load_time:.2f}s ({total_load_time/total_time*100:.1f}%)\n")
            f.write(f"Total deletion time: {total_deletion_time:.2f}s ({total_deletion_time/total_time*100:.1f}%)\n")
            f.write(f"Total save time: {total_save_time:.2f}s ({total_save_time/total_time*100:.1f}%)\n\n")
            
            f.write("=== Per-File Details ===\n")
            for i, metrics in enumerate(file_metrics, 1):
                f.write(f"\nFile {i}: {metrics['filename']}\n")
                f.write(f"  Success: {metrics['success']}\n")
                f.write(f"  Meta file size: {metrics['meta_size_mb']:.2f} MB ({metrics['meta_size_bytes']:,} bytes)\n")
                f.write(f"  Data file size: {metrics['data_size_mb']:.2f} MB ({metrics['data_size_bytes']:,} bytes)\n")
                f.write(f"  Total file size: {metrics['total_size_mb']:.2f} MB ({metrics['total_size_bytes']:,} bytes)\n")
                f.write(f"  Load time: {metrics['load_time']:.2f}s\n")
                if metrics['total_size_mb'] > 0 and metrics['load_time'] > 0:
                    f.write(f"  Load rate: {metrics['total_size_mb'] / metrics['load_time']:.2f} MB/s\n")
                f.write(f"  Deletion time: {metrics['deletion_time']:.2f}s\n")
                f.write(f"  Save time: {metrics['save_time']:.2f}s\n")
                f.write(f"  Total time: {metrics['total_time']:.2f}s\n")
                if metrics['total_size_mb'] > 0 and metrics['total_time'] > 0:
                    f.write(f"  Overall processing rate: {metrics['total_size_mb'] / metrics['total_time']:.2f} MB/s\n")
                f.write(f"  Annotations found: {metrics['annotations_found']}\n")
                f.write(f"  Annotations removed: {metrics['annotations_removed']}\n")
                if metrics['error']:
                    f.write(f"  Error: {metrics['error']}\n")
    
    print(f"\nSummary:")
    print(f"Total files processed: {total_files}")
    print(f"Successful files: {len(successful_files)}")
    print(f"Failed files: {len(file_metrics) - len(successful_files)}")
    print(f"Total processing time: {total_time:.2f}s")
    print(f"Average time per file: {avg_file_time:.2f}s")
    
    if args.dry_run:
        print(f"Total annotations that would be removed: {total_annotations_removed}")
    else:
        print(f"Total annotations removed: {total_annotations_removed}")
    
    # Show file size metrics
    print(f"\nFile Size Metrics:")
    print(f"  Total meta file size: {total_meta_size / (1024*1024):.2f} MB")
    print(f"  Total data file size: {total_data_size / (1024*1024):.2f} MB")
    print(f"  Total combined size: {total_size_mb:.2f} MB")
    print(f"  Average file size: {avg_total_size_mb:.2f} MB")
    
    # Show processing rates
    print(f"\nProcessing Rates:")
    print(f"  Overall: {processing_rate_mb_s:.2f} MB/s")
    print(f"  Load rate: {load_rate_mb_s:.2f} MB/s")
    
    # Show timing breakdown
    print(f"\nTiming Breakdown:")
    print(f"  Load time: {total_load_time:.2f}s ({total_load_time/total_time*100:.1f}%)")
    print(f"  Deletion time: {total_deletion_time:.2f}s ({total_deletion_time/total_time*100:.1f}%)")
    print(f"  Save time: {total_save_time:.2f}s ({total_save_time/total_time*100:.1f}%)")
    
    if args.output_metrics:
        print(f"\nMetrics saved to: {args.output_metrics}")

if __name__ == '__main__':
    main()
