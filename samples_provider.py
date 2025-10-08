from kafka import KafkaProducer
import time
from pathlib import Path
import argparse
import os
from dotenv import load_dotenv
from protocols import KafkaMessageSerializer,SerializationFormat,KafkaMessage
from utils import read_signals_from_folder,spectogram,FS,CF

# Load environment variables
load_dotenv()

TOPIC = os.getenv('KAFKA_TOPIC_SPECTROGRAMS_IMAGES', 'SPECTOGRAMS_IMAGES')



def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='run the model over a list of images or a folder',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--address", help="Kafka broker address", default=os.getenv('KAFKA_BROKER_ADDRESS', 'localhost:9091'))
    parser.add_argument("path", help="path of the signal files (folder)") 
    parser.add_argument(
        "--n",
        help="Number of files to read off the folder",
        default=10,
    )
    parser.set_defaults()
    return parser.parse_args()

if __name__ == "__main__":
    args= parse_arguments()
    address= args.address    
    folder_path=Path(args.path)
    #connect
    kafka= KafkaProducer(bootstrap_servers=[address])
    #get the signal_data object list from the folder
    images_buffs=[]
    signalDataList=read_signals_from_folder(folder_path,max_files=int(args.n))
    serializer = KafkaMessageSerializer(SerializationFormat.JSON)
    # Create a message
    time_step=0.1
    metadata=dict()
    for sig in signalDataList:
        #get the cf
        fs= sig.get_global_info().get("core:sample_rate",FS)
        cf= sig.get_captures()[0].get("core:frequency",CF)
        #get the fs
        sample_count=int(len(sig.read_samples()))
        signal_time = int(sample_count/fs)
        total_segs=int(signal_time/time_step)
        metadata["sample_rate"] =fs
        metadata["central_frequency"] = cf
        metadata["signal_time_s"] = signal_time
        if time_step is not None and  total_segs >1:
            time_steps_signals= int(signal_time/time_step)
            sample_count_per_step= int(sample_count/time_steps_signals)
        else:
            time_steps_signals=1
            sample_count_per_step=sample_count
        for offset in range(time_steps_signals):
            segment=sig.handle.read_samples(offset*sample_count_per_step,sample_count_per_step)
            img_buff,img_size=spectogram(segment,fs=fs,nperseg=1024,cf=cf)
            #send the bytes information of the images
            try:
                # Get bytes from BytesIO buffer
                img_bytes = img_buff.getvalue() if hasattr(img_buff, 'getvalue') else img_buff
                #serialize the message
                file_name=sig.get_file_name()
                message=KafkaMessage(
                    key="",
                    value={
                    "file_name":f"{file_name}",
                    "id":hash(str(file_name)),
                    "img": serializer.encode_bytes(img_bytes),
                    "img_size":img_size,
                    "metadata":metadata,
                })
                kb,vb= serializer.serialize_message(message)
                # send image buffer to the broker
                kafka.send(TOPIC,vb)
                kafka.flush() 
            except Exception as e:
                raise e
        time.sleep(1)
