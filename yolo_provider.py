from kafka import KafkaConsumer ,KafkaProducer
from pathlib import Path
import argparse
import os
from dotenv import load_dotenv
from model_run import run_model
from PIL import Image
import io
from protocols import KafkaMessageSerializer, SerializationFormat,KafkaMessage

# Load environment variables
load_dotenv()

TOPIC_IMAGES = os.getenv('KAFKA_TOPIC_SPECTROGRAMS_IMAGES', 'SPECTOGRAMS_IMAGES')
GROUP_ID = os.getenv('KAFKA_GROUP_ID', 'group1')
TOPIC_PRED = os.getenv('KAFKA_TOPIC_PREDICTIONS', 'PREDICTIONS')


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='run the model over a list of images or a folder',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--address", help="Kafka broker address", default=os.getenv('KAFKA_BROKER_ADDRESS', 'localhost:9091'))
    parser.add_argument("--path", help="model path", default=os.getenv('DEFAULT_MODEL_PATH', 'models/best.pt')) 
    parser.set_defaults()
    return parser.parse_args()


def consume_topic(message, serializer):
    """Process a single Kafka message and extract the image"""
    try:
        # Deserialize the message
        kafka_msg = serializer.deserialize_value(message.value)
        
        # Debug: Check what we got
        print(f"Deserialized message keys: {kafka_msg.keys()}")
        
        # Extract the components
        img_base64 = kafka_msg.get("img")
        img_size = kafka_msg.get("img_size")  # (width, height)
        metadata = kafka_msg.get("metadata")
        img_id= kafka_msg.get("id")
        file_name= kafka_msg.get("file_name")
        # Decode the base64 image bytes
        img_bytes = serializer.decode_bytes(img_base64)
        # Create PIL Image from bytes
        img = Image.open(io.BytesIO(img_bytes))
        return img, metadata,img_size,img_id,file_name
        
    except Exception as e:
        print(f"Error processing message: {e}")
        import traceback
        traceback.print_exc()
        raise

if __name__ == "__main__":
    args = parse_arguments()
    address = args.address    
    model_path = Path(args.path)
    
    # Initialize serializer
    serializer = KafkaMessageSerializer(SerializationFormat.JSON)
    
    # Connect to Kafka
    consumer = KafkaConsumer(
        TOPIC_IMAGES,
        max_poll_records = 100,
        bootstrap_servers=[address],
        auto_offset_reset='earliest',  # Start from beginning if no offset
        enable_auto_commit=True
    )
   
    # Create a Producer for a new Topic 
    producer= KafkaProducer(bootstrap_servers=[address])
    print(f"Connected to Kafka at {address}")
    print(f"Listening to topic: {TOPIC_IMAGES}")
    print("Waiting for messages... (Press Ctrl+C to stop)")
    
    try:
        for message in consumer:
            img,metadata,size,id,file_name=consume_topic(message=message,serializer=serializer)
            results=run_model(model_path=model_path,images=[img])[0] # since it returns a list of predicted results
            # serializes the results 
            # send results to predictions topic of kafka 
            results.img_id=id
            results.image_name=file_name
            message=KafkaMessage(
                key=hash(str(model_path.__str__)),
                value=results.to_dict()
            )
            kb,vb=serializer.serialize_message(message)
            producer.send(TOPIC_PRED,vb)
            producer.flush() 
    except KeyboardInterrupt:
        print(f"\nInterrupted...") 
    finally:
        consumer.close()
        print("Consumer closed")