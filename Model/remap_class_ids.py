#!/usr/bin/env python3
"""
Remap class IDs in YOLO label files to consecutive indices 0-12
"""

import os
import glob

def remap_class_ids():
    """Remap class IDs in all label files"""
    
    # Original class IDs to new consecutive IDs
    class_mapping = {
        1: 0,   # WiFi -> 0
        10: 1,  # Light RC -> 1
        11: 2,  # Light VL -> 2
        12: 3,  # OcuSync RC -> 3
        13: 4,  # OcuSync VL -> 4
        16: 5,  # SkyLink RC -> 5
        20: 6,  # Spekt DSMX -> 6
        21: 7,  # Spekt DSMX ? -> 7
        22: 8,  # SJRC RC -> 8
        25: 9,  # FHSS/FSK2 -> 9
        27: 10, # FHSS/??? -> 10
        29: 11, # BVQ418 RC -> 11
        30: 12  # BVQ418 VL -> 12
    }
    
    label_dir = "output_merged_signal/labels"
    label_files = glob.glob(os.path.join(label_dir, "*.txt"))
    
    print(f"Found {len(label_files)} label files")
    print("Remapping class IDs...")
    
    remapped_count = 0
    total_lines = 0
    
    for label_file in label_files:
        try:
            with open(label_file, 'r') as f:
                lines = f.readlines()
            
            new_lines = []
            file_changed = False
            
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:  # YOLO format: class_id x y w h
                    old_class_id = int(parts[0])
                    
                    if old_class_id in class_mapping:
                        new_class_id = class_mapping[old_class_id]
                        parts[0] = str(new_class_id)
                        new_lines.append(" ".join(parts) + "\n")
                        file_changed = True
                        total_lines += 1
                    else:
                        # Skip lines with unmapped class IDs
                        print(f"Warning: Skipping class ID {old_class_id} in {os.path.basename(label_file)}")
                else:
                    new_lines.append(line)
            
            if file_changed:
                with open(label_file, 'w') as f:
                    f.writelines(new_lines)
                remapped_count += 1
                
        except Exception as e:
            print(f"Error processing {label_file}: {e}")
    
    print(f"\nRemapping complete!")
    print(f"Files processed: {remapped_count}")
    print(f"Total annotation lines remapped: {total_lines}")
    print(f"Class mapping applied:")
    for old_id, new_id in class_mapping.items():
        print(f"  {old_id} -> {new_id}")

if __name__ == "__main__":
    remap_class_ids()
