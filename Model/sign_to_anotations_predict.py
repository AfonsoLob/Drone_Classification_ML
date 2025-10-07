#!/usr/bin/env python3
"""Predict2 - Signal-based YOLO detection writing updated SigMF metadata copy.

Usage example:
  python models_training/predict2.py \
    --model YOLO_FinalModel/best.pt \
    --signal-data path/to/file.sigmf-data \
    --signal-meta path/to/file.sigmf-meta \
    --output out_dir \
    --confidence 0.25
"""

import os
import json
import time
import argparse
from pathlib import Path

import numpy as np
from ultralytics import YOLO
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import scipy.signal as sps
import cv2

# Avoid Qt plugin conflicts
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ['QT_PLUGIN_PATH'] = ''


def _read_sigmf_meta(meta_path: Path):
    with open(meta_path, 'r') as f:
        return json.load(f)


def _read_sigmf_data(data_path: Path, datatype: str):
    dt = datatype.lower()
    if dt in ('cf32_le', 'cf32'):
        return np.fromfile(str(data_path), dtype=np.complex64)
    if dt in ('ci16_le', 'ci16'):
        raw = np.fromfile(str(data_path), dtype=np.int16)
        if raw.size % 2 != 0:
            raw = raw[:-1]
        iq = raw.reshape(-1, 2)
        return (iq[:, 0].astype(np.float32) + 1j * iq[:, 1].astype(np.float32)) / 32768.0
    return np.fromfile(str(data_path), dtype=np.complex64)


def _generate_spectrogram(samples: np.ndarray, sample_rate: float,
                          nperseg: int = 1024, noverlap: int = 512,
                          out_png: Path | None = None):
    f, t, Sxx = sps.spectrogram(samples, fs=sample_rate, nperseg=nperseg, noverlap=noverlap, mode='magnitude')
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


def main():
    parser = argparse.ArgumentParser(description="Predict2: Run YOLO on SigMF signal and write updated metadata copy")
    parser.add_argument("--model", required=True, help="Path to YOLO model (.pt)")
    parser.add_argument("--signal-data", required=True, help="Path to .sigmf-data")
    parser.add_argument("--signal-meta", required=True, help="Path to .sigmf-meta")
    parser.add_argument("--output", required=True, help="Output directory for labeled spectrogram and updated meta")
    parser.add_argument("--confidence", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--nperseg", type=int, default=1024, help="Spectrogram nperseg")
    parser.add_argument("--noverlap", type=int, default=512, help="Spectrogram noverlap")
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = _read_sigmf_meta(Path(args.signal_meta))
    g = meta.get('global', {})
    captures = meta.get('captures', [])
    datatype = g.get('core:datatype', 'cf32_le')
    sample_rate = float(g.get('core:sample_rate', 100000000.0))
    center_freq = float(captures[0].get('core:frequency', 2440000000.0)) if captures else 2440000000.0

    samples = _read_sigmf_data(Path(args.signal_data), datatype)
    if samples.size == 0:
        print('Error: Empty signal file')
        return

    spectrogram_png = out_dir / f"{Path(args.signal_data).stem}_spectrogram.png"
    spec_info = _generate_spectrogram(samples, sample_rate, nperseg=args.nperseg, noverlap=args.noverlap, out_png=spectrogram_png)

    model = YOLO(args.model)
    detections = _predict_image(model, spectrogram_png, args.confidence)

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

    updated_meta = dict(meta)
    out_global = updated_meta.get('global', {})
    out_global["core:author"] = out_global.get("core:author", "YOLO Prediction Pipeline")
    algo_entry = {
        "datetime": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "name": "yolo_detection",
        "params": {
            "model": str(args.model),
            "confidence_threshold": float(args.confidence),
            "nperseg": int(args.nperseg),
            "noverlap": int(args.noverlap)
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
    # Replace annotations (not append), keep captures as-is
    updated_meta['annotations'] = sigmf_annotations

    out_meta_path = out_dir / f"{Path(args.signal_meta).name}"
    with open(out_meta_path, 'w') as fmeta:
        json.dump(updated_meta, fmeta, indent=2)

    # Draw labeled image and save
    image = cv2.imread(str(spectrogram_png))
    if image is not None:
        for d in detections:
            x1, y1, x2, y2 = map(int, d['bbox'])
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)
            label = f"{d['class_name']} {d['confidence']:.2f}"
            cv2.putText(image, label, (x1, max(0, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1, cv2.LINE_AA)
        labeled_png = out_dir / f"{Path(args.signal_data).stem}_labeled.png"
        cv2.imwrite(str(labeled_png), image)

    print(f"Saved metadata: {out_meta_path}")
    print(f"Saved spectrogram: {spectrogram_png}")
    if image is not None:
        print(f"Saved labeled spectrogram: {labeled_png}")


if __name__ == "__main__":
    main()


