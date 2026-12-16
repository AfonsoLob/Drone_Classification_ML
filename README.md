# RF Drone Detection & Classification

RF drone detection & classification from radio signals (spectrograms + YOLO), NATO VIP Day Hackathon 2025, 3rd place.

**Team:** [Afonso Baixo](https://github.com/AfonsoLob), [Gabriel Santos](https://github.com/GCapaross), [Henrique Freitas](https://github.com/HenriqueFreitas07) · **Original repo:** [HenriqueFreitas07/Drone_Classification_ML](https://github.com/HenriqueFreitas07/Drone_Classification_ML)

## My part

I built the spectrogram annotation GUI, including a magnitude plot that shows the signal behind the spectrogram, and worked on Wi-Fi detection (Parrot's Wi-Fi protocol): a burst-detection setup that bridges the gaps between magnitude spikes, which took Wi-Fi from zero detections to a detectable class. I also worked on training the YOLO models.

![Annotation GUI with three Wi-Fi bursts boxed on the spectrogram and the magnitude plot below](docs/images/gui.png)

*Annotation GUI: Burst Detector 3 finding Wi-Fi bursts on the spectrogram, with the magnitude plot below.*

---

## Drone Classification ML

Comprehensive toolkit for RF-based drone detection, blending offline annotation, YOLO training, and a real-time Kafka-driven inference pipeline. The repository bundles signal-preparation scripts, burst detectors, an annotation GUI, and reproducible model evaluation utilities so that datasets and models can be curated end-to-end.

## Highlights
- **Signal ingestion & augmentation** – tools for cropping/merging SigMF captures and auto-labelling bursts (three detector flavours, including a WiFi-aware `burst_detector_3`).
- **Annotation GUI** – inspect 0.1 s spectrogram windows, adjust the time offset, draw/edit boxes, auto-run burst detectors, and trigger on-the-fly YOLO predictions to label what you see.
- **YOLO training & analytics** – single-entry scripts for training (`Model/yolo_training.py`).
- **Real-time pipeline** – Kafka-based streaming (samples provider → YOLO provider → bridge → React viewer) for monitoring detections live.

## Repository Structure
- `Utils/`
  - `gui_annotator.py` – Tk GUI with manual labelling, detector hooks, waveform preview, and YOLO prediction overlay.
  - `burst_detector.py` / `_2.py` / `_3.py` – threshold-based detectors for different RF burst profiles.
- `Workflow/`
  - `sign_merging.py` – compose mixed spectrograms from SigMF snippets.
  - `workflow_config.json` – pipeline presets for automated scripts.
- `Model/`
  - `yolo_training.py` – Ultralytics training wrapper.
- `samples_provider.py`, `yolo_provider.py`, `bridge.py` – Kafka streaming components.
- `kafka-image-viewer/` – React frontend for real-time monitoring.
- `runs/` & `outputs/` – default destinations for YOLO runs and generated spectrograms/overlays.

## Quick Start
```bash
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

### Launch the Annotation GUI
```bash
python Utils/gui_annotator.py
```
Features:
- Enter a new start time (seconds) to re-render the 0.1 s spectrogram slice.
- Run any burst detector from the dropdown; detections appear instantly.
- Load YOLO weights, set a confidence threshold, click **Predict** to auto-label the displayed spectrogram.
- Draw/edit/delete rectangles and save to the SigMF metadata in one click.

Optional flags: `--start` (default `0.0`).

### Dataset Layout Requirement
Before running the workflow or ground-truth exporter, organise your SigMF captures as the scripts expect:

```
data_dev/
  Drone_RF_Dataset_Basak/
    DJI_Matrice_300_RC/
    DJI_Matrice_300_VL/
    DJI_Inspire_2_RC/
    DJI_Inspire_2_VL/
    Spektrum_DX4e/
    TaranisQX7_FrSky/
    WLtoys/
    NineEagles/
    Q205/
    SJRC_F11_Pro/
  Day1/
    3/
    4/
    5/
    7/
    11/
    12/
    16/
    19/
    ...
```

Each leaf directory should contain matching `.sigmf-meta`/`.sigmf-data` files. Directory names map to the class labels used in the workflow configuration (`Workflow/workflow_config.json`). For reference:

| Folder(s)                              | Detector Label |
|---------------------------------------|----------------|
| `DJI_Matrice_300_RC` / `Day1/16`      | `OcuSync RC`   |
| `DJI_Matrice_300_VL` / `Day1/3`,`4`   | `OcuSync VL`   |
| `DJI_Inspire_2_*`                     | `Light RC`, `Light VL` |
| `Spektrum_DX4e`                       | `Spekt DSMX`   |
| `NineEagles`                          | `Spekt DSMX ?` |
| `TaranisQX7_FrSky`                    | `FHSS/FSK2`    |
| `WLtoys`, `Q205`, `Day1/5`            | `FHSS/???`     |
| `SJRC_F11_Pro`                        | `SJRC RC`      |
| `Day1/7`                              | `BVQ418 RC`, `BVQ418 VL` |
| `Day1/11`, `12`, `19`                 | `WiFi` (Parrot Anafi) |

Update `workflow_config.json` if your directories or labels differ.


### Run the Annotation Workflow
Preconfigure burst detectors/datasets in [`Workflow/workflow_config.json`](Workflow/workflow_config.json), then run:
```bash
python Workflow/run_anotations.py
```
Optional flags (defaults):
- `--config PATH` (`Workflow/workflow_config.json`)
- `--dataset DIR` (limits processing to a subset)
- `--dry-run` (print commands without executing)

`run_anotations.py` walks every task, executes burst detectors, and writes timing metrics to `outputs/workflow_metrics/workflow_metrics.txt` (fixed location).

### Generate Ground-Truth YOLO Labels
With annotations in place, convert SigMF metadata into YOLO label files:
```bash
python Workflow/groudtruth_generator.py data_dev/Day1
```
Optional flags (defaults):
- `--output DIR` (`outputs/data_dev_gt`)
- `--class-file FILE` (`class_list.txt`) or `--classes ...`
- `--window`/`--step` (seconds, default `0.1` / `0.0`)
- `--rbw` (`1e5` Hz), `--navg` (`2`), `--avg-kernel` (`1,3`), `--dynamic-range` (`60`)
- `--n_images` (max plots, default `10`), `--no-overlay`, `--all-drones`, `--drone-folders`, 

### Training a YOLO Model
```bash
python Model/yolo_training.py
```
Optional flags (defaults):
- `--base-dir DIR` (`random_combinations_groundtruth`) with `images/` + `labels/` subfolders
- `--output-dir DIR` (`runs/yolo_merge_training`)
- `--model CKPT` (`yolov8n.pt`), `--epochs` (`100`), `--batch-size` (`8`), `--imgsz` (`640`), `--workers` (`4`)
- `--train-split` / `--val-split` (`0.8` / `0.1`), `--seed` (`42`), `--overwrite`, `--device`, `--skip-train`
Creates train/val/test splits, writes `dataset.yaml`, and launches Ultralytics training (unless `--skip-train` is set).

### Real-Time Pipeline
1. **Start infrastructure**
   ```bash
   docker-compose up -d
   ```
2. **Run services** (each in its own terminal):
   ```bash
   python bridge.py
   python yolo_provider.py
   python samples_provider.py data_dev/Day1
   ```
   Optional flags: `--address` (`localhost:9091`), `--path` (`models/best.pt`), `--n` (files to stream, default `10`).
3. **Launch viewer**
   ```bash
   cd kafka-image-viewer
   npm install
   npm run dev
   ```
   Open `http://localhost:5173` to see live spectrograms with YOLO detections.

## Utilities & Scripts
- `Workflow/sign_merging.py` – sample-rate aware mixing with SigMF metadata preservation.
- `Utils/gui_annotator.py` – now stores waveform preview plus time filtering and YOLO prediction integration.
- `Utils/burst_detector_3.py` – WiFi-focused detector that pads each detection in time and merges the ones that then meet, so a run of separate magnitude spikes becomes one burst.

## Tips
- Detectors output SigMF annotations directly; reload the GUI to see auto-labels.
- In `burst_detector_3`, the time gap it can bridge is set by a fixed padding factor in the code (`flow_margin_pixels`), and scales with sample rate / `--rbw`². At 125 MS/s and the default `--rbw` (200 kHz), each detection is padded by about 0.55 ms per side, so gaps of roughly 1.1 ms are bridged. A lower `--rbw` bridges longer gaps.
- `--freq_closing` fills gaps across frequency, and `--time_closing` only fills very short time gaps (a few µs at those settings). `--min_len` / `--max_len` filter bursts after merging, with the padding included in their length.
- Keep `runs/` tidy by leveraging `--project` and `--name` flags in YOLO commands.
- `.env` variables configure Kafka brokers and WebSocket endpoints for the streaming stack.

## Authors
| Name | GitHub |
|------|--------|
| Afonso Baixo | [![GitHub](https://img.shields.io/badge/@AfonsoLob-black?logo=github)](https://github.com/AfonsoLob) |
| Gabriel Santos | [![GitHub](https://img.shields.io/badge/@GCapaross-black?logo=github)](https://github.com/GCapaross) |
| Henrique Freitas | [![GitHub](https://img.shields.io/badge/@HenriqueFreitas07-black?logo=github)](https://github.com/HenriqueFreitas07) |
