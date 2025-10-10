## Burst Detector 3 and/or parameter improving
Improve thresholds and detections for WiFi protocol
- Evaluate `--bridge_gap` auto-tuning (derive from detected bandwidth/length)

## Model Training - Confusion Matrix
Create an easy to see confusion matrix with only active classes
- Add script to compare multiple checkpoints side-by-side (mAP, confusion)

## GUI
- Remove unused flags/args
- Improve UI design

## Others
- Remove unused files
- Add CLI entrypoints for GUI model predictions (document usage)
- Containerize full real-time stack (samples + YOLO + bridge + viewer)
