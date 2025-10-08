# NATO_Ctrl-Flight

## Real-time Signal Processing and Detection Pipeline

This project implements a real-time signal processing pipeline that processes radio frequency (RF) signals, generates spectrograms, and performs object detection using YOLO models. The system uses Apache Kafka for message streaming and provides a web-based real-time viewer for monitoring detection results.

## System Architecture

The pipeline consists of four main components working together:

1. **Samples Provider** (`samples_provider.py`) - Processes RF signal files and generates spectrograms
2. **YOLO Provider** (`yolo_provider.py`) - Performs object detection on spectrogram images
3. **Bridge** (`bridge.py`) - Bridges Kafka messages to WebSocket for real-time viewing
4. **Kafka Image Viewer** (`kafka-image-viewer/`) - React-based web interface for real-time monitoring

### Data Flow

```
RF Signal Files → Samples Provider → Kafka (SPECTOGRAMS_IMAGES) → YOLO Provider → Kafka (PREDICTIONS) → Bridge → WebSocket → Web Viewer
```

## Component Details

### 1. Samples Provider (`samples_provider.py`)

**Purpose**: Processes RF signal files (SigmF format) and generates spectrogram images for object detection.

**Inner Workings**:
- Reads RF signal files from a specified folder using the `SignalData` class
- Generates spectrograms using matplotlib with configurable parameters
- Segments long signals into time-based chunks for better processing
- Converts spectrograms to base64-encoded images for Kafka transmission
- Publishes images to the `SPECTOGRAMS_IMAGES` Kafka topic

**Command Line Arguments**:
```bash
python samples_provider.py [path] [options]
```

**Arguments**:
- `path` (required): Path to folder containing RF signal files (.sigmf-data files)
- `--address`: Kafka broker address (default: `localhost:9091`)
- `--n`: Number of files to process from folder (default: 10)

**Example**:
```bash
python samples_provider.py streaming_data/ --address localhost:9091 --n 5
```

### 2. YOLO Provider (`yolo_provider.py`)

**Purpose**: Consumes spectrogram images from Kafka, performs object detection using YOLO models, and publishes detection results.

**Inner Workings**:
- Subscribes to the `SPECTOGRAMS_IMAGES` Kafka topic
- Deserializes base64-encoded images from Kafka messages
- Runs YOLO inference on each image to detect objects (drones, birds, airplanes, helicopters, etc.)
- Extracts bounding boxes, class names, and confidence scores
- Publishes detection results to the `PREDICTIONS` Kafka topic
- Tracks inference time and detection statistics

**Command Line Arguments**:
```bash
python yolo_provider.py [options]
```

**Arguments**:
- `--address`: Kafka broker address (default: `localhost:9091`)
- `--path`: Path to YOLO model file (default: `models/best.pt`)

**Example**:
```bash
python yolo_provider.py --address localhost:9091 --path models/best.pt
```

### 3. Bridge (`bridge.py`)

**Purpose**: Acts as a bridge between Kafka topics and WebSocket connections, enabling real-time data streaming to web clients.

**Inner Workings**:
- Runs a Kafka consumer in a separate thread to avoid blocking
- Consumes messages from both `SPECTOGRAMS_IMAGES` and `PREDICTIONS` topics
- Manages WebSocket connections for multiple clients
- Broadcasts Kafka messages to all connected WebSocket clients
- Handles client connection/disconnection gracefully
- Uses asyncio for efficient WebSocket management

**Command Line Arguments**:
```bash
python bridge.py
```

**Environment Variables**:
- `KAFKA_BROKER_ADDRESS`: Kafka broker address (default: `localhost:9091`)
- `WEBSOCKET_HOST`: WebSocket server host (default: `localhost`)
- `WEBSOCKET_PORT`: WebSocket server port (default: `8765`)
- `KAFKA_TOPIC_SPECTROGRAMS_IMAGES`: Topic name for spectrograms (default: `SPECTOGRAMS_IMAGES`)
- `KAFKA_TOPIC_PREDICTIONS`: Topic name for predictions (default: `PREDICTIONS`)

### 4. Kafka Image Viewer (`kafka-image-viewer/`)

**Purpose**: React-based web application that displays real-time detection results with animated bounding boxes and statistics.

**Inner Workings**:
- Connects to WebSocket bridge for real-time data streaming
- Receives both spectrogram images and detection predictions
- Matches images with their corresponding predictions using image IDs
- Renders spectrograms with animated bounding box overlays
- Displays real-time statistics (total images, detections, inference time)
- Uses React with TypeScript, Tailwind CSS, and Framer Motion for animations

**Features**:
- Real-time image display with animated bounding boxes
- Detection statistics dashboard
- Connection status monitoring
- Responsive design with modern UI
- Color-coded detection classes 

## Step-by-Step Pipeline Startup Guide

### Prerequisites

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Start Kafka Infrastructure**:
   ```bash
   docker-compose up -d
   ```
   This starts Kafka broker, Zookeeper, and related services.

3. **Verify Kafka Topics**:
   Ensure the following topics exist:
   - `SPECTOGRAMS_IMAGES`
   - `PREDICTIONS`

### Starting the Pipeline

#### Step 1: Start the Bridge
```bash
python bridge.py
```
The bridge will start WebSocket server on `ws://localhost:8765` and begin listening for Kafka messages.

#### Step 2: Start the YOLO Provider
```bash
python yolo_provider.py --address localhost:9091 --path models/best.pt
```
The YOLO provider will start consuming spectrogram images and performing detections.

#### Step 3: Start the Samples Provider
```bash
python samples_provider.py streaming_data/ --address localhost:9091 --n 10
```
This will process RF signal files and start generating spectrograms for detection.

#### Step 4: Start the Web Viewer
```bash
cd kafka-image-viewer
npm install
npm run dev
```
Open your browser to `http://localhost:5173` to view the real-time detection results.

### Environment Configuration

Create a `.env` file in the project root with the following variables:

```env
# Kafka Configuration
KAFKA_BROKER_ADDRESS=localhost:9091
KAFKA_TOPIC_SPECTROGRAMS_IMAGES=SPECTOGRAMS_IMAGES
KAFKA_TOPIC_PREDICTIONS=PREDICTIONS
KAFKA_GROUP_ID=group1

# WebSocket Configuration
WEBSOCKET_HOST=localhost
WEBSOCKET_PORT=8765

# Model Configuration
DEFAULT_MODEL_PATH=models/best.pt
```

## Data Formats

### Spectrogram Message Format
```json
{
  "file_name": "signal_file.sigmf-data",
  "id": 12345,
  "img": "base64_encoded_image_data",
  "img_size": [800, 600],
  "metadata": {
    "sample_rate": 125000000000,
    "central_frequency": 2400000000,
    "signal_time_s": 10
  }
}
```

### Prediction Message Format
```json
{
  "image_id": 12345,
  "image_name": "signal_file.sigmf-data",
  "image_size": [800, 600],
  "bounding_boxes": [
    {
      "x1": 100,
      "y1": 50,
      "x2": 200,
      "y1": 150,
      "class_id": 0,
      "class_name": "drone",
      "confidence": 0.85
    }
  ],
  "inference_time_ms": 45.2,
  "total_detections": 1,
  "detections_by_class": {
    "drone": 1
  }
}
```

## Troubleshooting

### Common Issues

1. **Kafka Connection Errors**:
   - Ensure Kafka is running: `docker-compose ps`
   - Check broker address in environment variables
   - Verify network connectivity

2. **WebSocket Connection Issues**:
   - Ensure bridge is running on correct port
   - Check firewall settings
   - Verify WebSocket URL in browser

3. **No Images Displayed**:
   - Check if samples provider is generating images
   - Verify YOLO provider is processing images
   - Check Kafka topic message flow

4. **Model Loading Errors**:
   - Ensure model file exists at specified path
   - Check model file format (.pt file)
   - Verify PyTorch and YOLO dependencies

### Logs and Monitoring

- **Samples Provider**: Shows signal processing and Kafka publishing logs
- **YOLO Provider**: Displays inference results and detection statistics
- **Bridge**: Logs WebSocket connections and message broadcasting
- **Web Viewer**: Browser console shows WebSocket connection status and message handling