# kafka_websocket_bridge.py
from kafka import KafkaConsumer
import asyncio
import websockets
import json
import threading
import os
from queue import Queue
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Store connected clients
connected_clients = set()

# Queue to pass messages from Kafka thread to async tasks
message_queue = Queue()

def kafka_consumer_thread():
    """Run Kafka consumer in a separate thread to avoid blocking asyncio"""
    kafka_address = os.getenv('KAFKA_BROKER_ADDRESS', 'localhost:9091')
    spectrograms_topic = os.getenv('KAFKA_TOPIC_SPECTROGRAMS_IMAGES', 'SPECTOGRAMS_IMAGES')
    predictions_topic = os.getenv('KAFKA_TOPIC_PREDICTIONS', 'PREDICTIONS')
    
    consumer = KafkaConsumer(
        spectrograms_topic,
        predictions_topic,
        bootstrap_servers=[kafka_address],
        auto_offset_reset='earliest',  # Read from beginning for testing
        enable_auto_commit=True,
        max_poll_records=100,
        value_deserializer=lambda m: m.decode('utf-8')
    )
    
    print(f"Kafka consumer started, listening to topics: {spectrograms_topic}, {predictions_topic}")
    print(f"Kafka broker: {kafka_address}")
    print(f"Group ID: websocket-bridge-{int(threading.get_ident())}")
    
    # Wait a bit for subscription to complete
    consumer.poll(timeout_ms=1000)
    print(f"Assigned partitions: {consumer.assignment()}")
    
    try:
        for message in consumer:
            print(f"Received message from topic: {message.topic}")
            # Put message in queue for async task to handle
            message_queue.put(message.value)
    except Exception as e:
        print(f"Error in Kafka consumer: {e}")
        import traceback
        traceback.print_exc()
    finally:
        consumer.close()
        print("Kafka consumer closed")

async def broadcast_task():
    """Async task to broadcast messages from queue to WebSocket clients"""
    print("Broadcast task started")
    
    while True:
        # Check queue without blocking
        if not message_queue.empty():
            message_value = message_queue.get()
            
            if connected_clients:
                try:
                    data = json.loads(message_value)
                    
                    # Log what we're sending
                    if 'img' in data:
                        print(f"Broadcasting SPECTROGRAM image (id: {data.get('id')}) to {len(connected_clients)} clients")
                    elif 'bounding_boxes' in data:
                        print(f"Broadcasting PREDICTION (image_id: {data.get('image_id')}, detections: {data.get('total_detections')}) to {len(connected_clients)} clients")
                    
                    # Broadcast to all connected clients
                    disconnected_clients = set()
                    for client in connected_clients:
                        try:
                            await client.send(message_value)
                        except Exception as e:
                            print(f"Error sending to client: {e}")
                            disconnected_clients.add(client)
                    
                    # Remove disconnected clients
                    for client in disconnected_clients:
                        connected_clients.discard(client)
                        
                except json.JSONDecodeError as e:
                    print(f"Invalid JSON received: {e}")
        
        # Small delay to prevent busy waiting
        await asyncio.sleep(0.01)

async def kafka_to_websocket(websocket):
    """Handle WebSocket connection"""
    client_addr = websocket.remote_address
    
    # Add client to set
    connected_clients.add(websocket)
    print(f"Client connected from {client_addr}. Total clients: {len(connected_clients)}")
    
    try:
        # Send connection confirmation
        await websocket.send(json.dumps({
            "type": "connection",
            "status": "connected",
            "message": "Connected to Kafka bridge"
        }))
        
        # Keep connection alive and wait for disconnect
        await websocket.wait_closed()
        
    except websockets.exceptions.ConnectionClosed:
        print(f"Client {client_addr} disconnected")
    except Exception as e:
        print(f"Error with client {client_addr}: {e}")
    finally:
        connected_clients.discard(websocket)
        print(f"Client {client_addr} removed. Total clients: {len(connected_clients)}")

async def main():
    # Get WebSocket configuration from environment
    ws_host = os.getenv('WEBSOCKET_HOST', 'localhost')
    ws_port = int(os.getenv('WEBSOCKET_PORT', '8765'))
    
    # Start Kafka consumer in a separate thread
    kafka_thread = threading.Thread(target=kafka_consumer_thread, daemon=True)
    kafka_thread.start()
    print("Kafka consumer thread started")
    
    # Start WebSocket server
    async with websockets.serve(kafka_to_websocket, ws_host, ws_port):
        print(f"WebSocket server started on ws://{ws_host}:{ws_port}")
        
        # Start broadcast task
        broadcast = asyncio.create_task(broadcast_task())
        
        try:
            # Keep running
            await asyncio.Future()
        except KeyboardInterrupt:
            print("\nShutting down...")
            broadcast.cancel()

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Bridge stopped")