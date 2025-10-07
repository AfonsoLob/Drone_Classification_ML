from kafka import KafkaConsumer 
from pathlib import Path
import argparse
from model_run import run_model
from PIL import Image
from protocols import KafkaMessageSerializer,KafkaMessage, SerializationFormat

TOPIC="SPECTOGRAMS_IMAGES"
GROUP_ID="group1"

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='run the model over a list of images or a folder',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("address", help=".pt path of the trained model") 
    parser.add_argument("path", help="model path") 
    parser.set_defaults()
    return parser.parse_args()

def consume_topic(message):
    serializer = KafkaMessageSerializer(SerializationFormat.JSON)
    message=serializer.deserialize_message(message)
    message.to_dict()
    img=Image.frombytes(
    mode="RGBA",
    size="",
    data=message
    )
    img.show()
    return 0 

if __name__ == "__main__":
    args= parse_arguments()
    address= args.address    
    folder_path=Path(args.path)
    #connect
    consumer= KafkaConsumer(TOPIC,GROUP_ID,bootstrap_servers=[address])
    try:
        while True:
            msg_pack = consumer.poll(timeout_ms=500)
            print("consuming")
            for topic_partition, messages in msg_pack.items():
                for message in messages:
                    consume_topic(message)
    except KeyboardInterrupt:
        print(f"Interrupted...") 
    finally:
        consumer.close()
    #get the signal_data object list from the folder
    images=[]

