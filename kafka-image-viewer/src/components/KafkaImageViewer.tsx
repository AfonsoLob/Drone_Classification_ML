import React, { useState, useEffect, useRef } from 'react';
import { Camera, Box, Clock, Zap, AlertCircle } from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';

// Type definitions matching your actual Kafka messages
interface BoundingBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  class_id: number;
  class_name: string;
  confidence: number;
}

interface DetectionsByClass {
  [className: string]: number;
}

interface Metadata {
  sample_rate: number;
  central_frequency: number;
  signal_time_s: number;
}

interface ImageData {
  id: number;
  key: string;
  image_name: string;
  image_size: [number, number];
  image_data: string;
  bounding_boxes: BoundingBox[];
  inference_time_ms: number;
  total_detections: number;
  detections_by_class: DetectionsByClass;
  metadata?: Metadata;
  timestamp: string;
}

interface Stats {
  totalImages: number;
  totalDetections: number;
  avgInferenceTime: number;
}

// Message from PREDICTIONS topic
interface PredictionMessage {
  image_id: number;
  image_name: string;
  image_size: [number, number];
  bounding_boxes: BoundingBox[];
  inference_time_ms: number;
  total_detections: number;
  detections_by_class: DetectionsByClass;
}

// Message from SPECTOGRAMS_IMAGES topic
interface SpectrogramMessage {
  id: number;
  img: string;  // base64 string
  img_size: [number, number];
  metadata: Metadata;
}

type ConnectionStatus = 'connected' | 'disconnected' | 'error';

interface ImageCardProps {
  imageData: ImageData;
}

const KafkaImageViewer: React.FC = () => {
  const [images, setImages] = useState<ImageData[]>([]);
  const [stats, setStats] = useState<Stats>({
    totalImages: 0,
    totalDetections: 0,
    avgInferenceTime: 0
  });
  const [connectionStatus, setConnectionStatus] = useState<ConnectionStatus>('disconnected');
  const wsRef = useRef<WebSocket | null>(null);
  
  // Store pending images by ID (waiting for predictions)
  const pendingImagesRef = useRef<Map<number, Partial<ImageData>>>(new Map());

  // Connect to WebSocket server that bridges Kafka
  useEffect(() => {
    const ws = new WebSocket('ws://localhost:8765');
    wsRef.current = ws;

    ws.onopen = () => {
      console.log('Connected to Kafka WebSocket bridge');
      setConnectionStatus('connected');
    };

    ws.onclose = () => {
      console.log('Disconnected from Kafka WebSocket bridge');
      setConnectionStatus('disconnected');
    };

    ws.onerror = (error) => {
      console.error('WebSocket error:', error);
      setConnectionStatus('error');
    };

    ws.onmessage = (event: MessageEvent) => {
      try {
        const data = JSON.parse(event.data);
        
        // Check if it's a spectrogram image message (has 'img' field)
        if ('img' in data && 'id' in data) {
          handleSpectrogramMessage(data as SpectrogramMessage);
        } 
        // Check if it's a prediction message (has 'bounding_boxes' field)
        else if ('bounding_boxes' in data && 'image_id' in data) {
          handlePredictionMessage(data as PredictionMessage);
        }
      } catch (error) {
        console.error('Error parsing message:', error);
      }
    };

    return () => {
      if (ws.readyState === WebSocket.OPEN) {
        ws.close();
      }
    };
  }, []);

  const handleSpectrogramMessage = (data: SpectrogramMessage): void => {
    const imageId = data.id;
    
    const partialImage: Partial<ImageData> = {
      id: imageId,
      key: imageId.toString(),
      image_name: `spectrogram_${imageId}`,
      image_size: data.img_size,
      image_data: `data:image/png;base64,${data.img}`,
      metadata: data.metadata,
      timestamp: new Date().toISOString(),
    };

    const existingPrediction = pendingImagesRef.current.get(imageId);
    
    if (existingPrediction && existingPrediction.bounding_boxes) {
      const completeImage: ImageData = {
        ...partialImage,
        ...existingPrediction,
        id: imageId,
        key: imageId.toString(),
        image_name: existingPrediction.image_name || `spectrogram_${imageId}`,
        image_size: data.img_size,
        image_data: `data:image/png;base64,${data.img}`,
        metadata: data.metadata,
        bounding_boxes: existingPrediction.bounding_boxes,
        inference_time_ms: existingPrediction.inference_time_ms || 0,
        total_detections: existingPrediction.total_detections || 0,
        detections_by_class: existingPrediction.detections_by_class || {},
        timestamp: new Date().toISOString(),
      };
      
      addCompleteImage(completeImage);
      pendingImagesRef.current.delete(imageId);
    } else {
      pendingImagesRef.current.set(imageId, partialImage);
    }
  };

  const handlePredictionMessage = (data: PredictionMessage): void => {
    const imageId = data.image_id;
    
    const predictionData: Partial<ImageData> = {
      image_name: data.image_name,
      bounding_boxes: data.bounding_boxes,
      inference_time_ms: data.inference_time_ms,
      total_detections: data.total_detections,
      detections_by_class: data.detections_by_class,
    };

    const existingImage = pendingImagesRef.current.get(imageId);
    
    if (existingImage && existingImage.image_data) {
      const completeImage: ImageData = {
        ...existingImage,
        ...predictionData,
        id: imageId,
        key: imageId.toString(),
        image_name: data.image_name,
        image_size: existingImage.image_size || data.image_size,
        image_data: existingImage.image_data,
        metadata: existingImage.metadata,
        timestamp: existingImage.timestamp || new Date().toISOString(),
      };
      
      addCompleteImage(completeImage);
      pendingImagesRef.current.delete(imageId);
    } else {
      pendingImagesRef.current.set(imageId, {
        ...predictionData,
        id: imageId,
        key: imageId.toString(),
        image_size: data.image_size,
      });
    }
  };

  const addCompleteImage = (completeImage: ImageData): void => {
    setImages(prev => [completeImage, ...prev].slice(0, 20));
    
    setStats(prev => ({
      totalImages: prev.totalImages + 1,
      totalDetections: prev.totalDetections + completeImage.total_detections,
      avgInferenceTime: ((prev.avgInferenceTime * prev.totalImages) + completeImage.inference_time_ms) / (prev.totalImages + 1)
    }));
  };

  const ImageCard: React.FC<ImageCardProps> = React.memo(({ imageData }) => {
    const canvasRef = useRef<HTMLCanvasElement>(null);
    const [isLoaded, setIsLoaded] = useState(false);
    const hasAnimated = useRef(false);

    useEffect(() => {
      if (!canvasRef.current) return;

      const canvas = canvasRef.current;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      const img = new Image();

      img.onload = () => {
        canvas.width = imageData.image_size[0];
        canvas.height = imageData.image_size[1];
        
        // Draw image
        ctx.drawImage(img, 0, 0);

        // Only animate once
        if (hasAnimated.current) {
          // Draw boxes immediately without animation
          imageData.bounding_boxes.forEach((box) => {
            const colors: { [key: string]: string } = {
              'drone': '#ef4444',
              'bird': '#3b82f6',
              'airplane': '#10b981',
              'helicopter': '#f59e0b',
              'Light RC': '#a855f7'
            };
            
            const color = colors[box.class_name] || '#8b5cf6';
            
            ctx.strokeStyle = color;
            ctx.lineWidth = 3;
            ctx.strokeRect(box.x1, box.y1, box.x2 - box.x1, box.y2 - box.y1);

            const label = `${box.class_name} ${(box.confidence * 100).toFixed(0)}%`;
            ctx.font = 'bold 14px sans-serif';
            const textMetrics = ctx.measureText(label);
            const textHeight = 20;
            
            ctx.fillStyle = color;
            ctx.fillRect(box.x1, box.y1 - textHeight, textMetrics.width + 10, textHeight);

            ctx.fillStyle = '#ffffff';
            ctx.fillText(label, box.x1 + 5, box.y1 - 5);
          });
          setIsLoaded(true);
          return;
        }

        hasAnimated.current = true;

        // Animate bounding boxes drawing
        const animateBoundingBoxes = (timestamp: number) => {
          const startTime = timestamp;
          const duration = 800; // 800ms animation
          
          const drawFrame = (currentTime: number) => {
            const elapsed = currentTime - startTime;
            const progress = Math.min(elapsed / duration, 1);
            
            // Easing function (ease-out)
            
            // Redraw image
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            ctx.drawImage(img, 0, 0);
            
            // Draw bounding boxes with animation
            imageData.bounding_boxes.forEach((box, index) => {
              const boxDelay = index * 0.1; // Stagger each box by 100ms
              const boxProgress = Math.max(0, Math.min((progress - boxDelay) / (1 - boxDelay), 1));
              
              if (boxProgress > 0) {
                const colors: { [key: string]: string } = {
                  'drone': '#ef4444',
                  'bird': '#3b82f6',
                  'airplane': '#10b981',
                  'helicopter': '#f59e0b',
                  'Light RC': '#a855f7'
                };
                
                const color = colors[box.class_name] || '#8b5cf6';
                
                // Animate box stroke
                const boxWidth = box.x2 - box.x1;
                const boxHeight = box.y2 - box.y1;
                
                ctx.strokeStyle = color;
                ctx.lineWidth = 3;
                ctx.globalAlpha = boxProgress;
                
                // Draw box with scale animation
                const scale = 0.8 + (0.2 * boxProgress);
                const centerX = box.x1 + boxWidth / 2;
                const centerY = box.y1 + boxHeight / 2;
                const scaledX = centerX - (boxWidth * scale) / 2;
                const scaledY = centerY - (boxHeight * scale) / 2;
                
                ctx.strokeRect(
                  scaledX,
                  scaledY,
                  boxWidth * scale,
                  boxHeight * scale
                );

                // Draw label with fade-in
                if (boxProgress > 0.5) {
                  const label = `${box.class_name} ${(box.confidence * 100).toFixed(0)}%`;
                  ctx.font = 'bold 14px sans-serif';
                  const textMetrics = ctx.measureText(label);
                  const textHeight = 20;
                  
                  ctx.globalAlpha = (boxProgress - 0.5) * 2;
                  ctx.fillStyle = color;
                  ctx.fillRect(scaledX, scaledY - textHeight, textMetrics.width + 10, textHeight);

                  ctx.fillStyle = '#ffffff';
                  ctx.fillText(label, scaledX + 5, scaledY - 5);
                }
                
                ctx.globalAlpha = 1;
              }
            });
            
            if (progress < 1) {
              requestAnimationFrame(drawFrame);
            } else {
              setIsLoaded(true);
            }
          };
          
          requestAnimationFrame(drawFrame);
        };
        
        requestAnimationFrame(animateBoundingBoxes);
      };

      img.src = imageData.image_data;
    }, [imageData]);

    const classColors: { [key: string]: string } = {
      'drone': 'bg-red-500',
      'bird': 'bg-blue-500',
      'airplane': 'bg-green-500',
      'helicopter': 'bg-amber-500',
      'Light RC': 'bg-purple-500'
    };

    return (
      <motion.div
        initial={{ opacity: 0, scale: 0.9, y: 20 }}
        animate={{ opacity: 1, scale: 1, y: 0 }}
        exit={{ opacity: 0, scale: 0.9, y: -20 }}
        transition={{ 
          type: "spring",
          stiffness: 300,
          damping: 30
        }}
        className="bg-white rounded-lg shadow-lg overflow-hidden hover:shadow-xl transition-shadow"
      >
        <div className="relative">
          <canvas ref={canvasRef} className="w-full h-auto" />
          <motion.div 
            initial={{ opacity: 0, x: 20 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ delay: 0.3 }}
            className="absolute top-2 right-2 bg-black bg-opacity-60 text-white px-2 py-1 rounded text-xs"
          >
            {imageData.total_detections} detection{imageData.total_detections !== 1 ? 's' : ''}
          </motion.div>
        </div>
        
        <div className="p-4">
          <motion.div 
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ delay: 0.2 }}
            className="flex items-center justify-between mb-3"
          >
            <h3 className="font-semibold text-gray-800 truncate flex-1">
              {imageData.image_name}
            </h3>
            <div className="flex items-center text-xs text-gray-500 ml-2">
              <Clock className="w-3 h-3 mr-1" />
              {imageData.inference_time_ms.toFixed(1)}ms
            </div>
          </motion.div>

          <motion.div 
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ delay: 0.4 }}
            className="flex flex-wrap gap-2 mb-3"
          >
            {Object.entries(imageData.detections_by_class).map(([className, count], index) => (
              <motion.span
                key={className}
                initial={{ opacity: 0, scale: 0 }}
                animate={{ opacity: 1, scale: 1 }}
                transition={{ 
                  delay: 0.5 + (index * 0.1),
                  type: "spring",
                  stiffness: 500,
                  damping: 25
                }}
                className={`${classColors[className] || 'bg-purple-500'} text-white text-xs px-2 py-1 rounded-full`}
              >
                {className}: {count}
              </motion.span>
            ))}
          </motion.div>

          <motion.div 
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ delay: 0.6 }}
            className="text-xs text-gray-400"
          >
            {imageData.image_size[0]} × {imageData.image_size[1]} px
          </motion.div>
        </div>
      </motion.div>
    );
  });

  return (
    <div className="min-h-screen bg-gradient-to-br from-gray-50 to-gray-100">
      {/* Header */}
      <div className="bg-white shadow-md sticky top-0 z-10">
        <div className="max-w-7xl mx-auto px-4 py-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <Camera className="w-8 h-8 text-blue-600" />
              <div>
                <h1 className="text-2xl font-bold text-gray-800">
                  Real-time Detection Stream
                </h1>
                <p className="text-sm text-gray-500">
                  Kafka Image Processing Pipeline
                </p>
              </div>
            </div>

            <div className="flex items-center gap-4">
              <div className="flex items-center gap-2">
                <div className={`w-3 h-3 rounded-full ${
                  connectionStatus === 'connected' ? 'bg-green-500 animate-pulse' : 'bg-red-500'
                }`} />
                <span className="text-sm text-gray-600 capitalize">
                  {connectionStatus}
                </span>
              </div>
            </div>
          </div>

          {/* Stats Bar */}
          <motion.div 
            initial={{ opacity: 0, y: -20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.2 }}
            className="grid grid-cols-3 gap-4 mt-4"
          >
            <motion.div 
              whileHover={{ scale: 1.05 }}
              className="bg-blue-50 rounded-lg p-3"
            >
              <div className="flex items-center gap-2">
                <Camera className="w-5 h-5 text-blue-600" />
                <div>
                  <div className="text-xs text-gray-600">Total Images</div>
                  <motion.div 
                    key={stats.totalImages}
                    initial={{ scale: 1.5, color: '#2563eb' }}
                    animate={{ scale: 1, color: '#1f2937' }}
                    className="text-xl font-bold"
                  >
                    {stats.totalImages}
                  </motion.div>
                </div>
              </div>
            </motion.div>

            <motion.div 
              whileHover={{ scale: 1.05 }}
              className="bg-green-50 rounded-lg p-3"
            >
              <div className="flex items-center gap-2">
                <Box className="w-5 h-5 text-green-600" />
                <div>
                  <div className="text-xs text-gray-600">Total Detections</div>
                  <motion.div 
                    key={stats.totalDetections}
                    initial={{ scale: 1.5, color: '#16a34a' }}
                    animate={{ scale: 1, color: '#1f2937' }}
                    className="text-xl font-bold"
                  >
                    {stats.totalDetections}
                  </motion.div>
                </div>
              </div>
            </motion.div>

            <motion.div 
              whileHover={{ scale: 1.05 }}
              className="bg-purple-50 rounded-lg p-3"
            >
              <div className="flex items-center gap-2">
                <Zap className="w-5 h-5 text-purple-600" />
                <div>
                  <div className="text-xs text-gray-600">Avg Inference</div>
                  <div className="text-xl font-bold text-gray-800">
                    {stats.avgInferenceTime.toFixed(1)}ms
                  </div>
                </div>
              </div>
            </motion.div>
          </motion.div>
        </div>
      </div>

      {/* Main Content */}
      <div className="max-w-7xl mx-auto px-4 py-6">
        {images.length === 0 ? (
          <div className="text-center py-20">
            <AlertCircle className="w-16 h-16 text-gray-400 mx-auto mb-4" />
            <h3 className="text-xl font-semibold text-gray-600 mb-2">
              Waiting for images...
            </h3>
            <p className="text-gray-500">
              Images will appear here as they are processed
            </p>
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {images.map((imageData) => (
              <ImageCard key={`${imageData.id}-${imageData.timestamp}`} imageData={imageData} />
            ))}
          </div>
        )}
      </div>
    </div>
  );
};

export default KafkaImageViewer;