from functools import total_ordering
from kafka import KafkaProducer
import time
from pathlib import Path
import argparse
from protocols import KafkaMessage,KafkaMessageSerializer,SerializationFormat
from utils import read_signals_from_folder,spectogram,FS,CF

TOPIC="SPECTOGRAMS_IMAGES"



def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='run the model over a list of images or a folder',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("address", help=".pt path of the trained model") 
    parser.add_argument("path", help="path of the signal files (folder)") 
    parser.add_argument(
        "--n",
        help="Number of files to read off the folder",
        default=10,
    )
    parser.set_defaults()
    return parser.parse_args()

def kafka_conn(address,*args):
    return KafkaProducer(bootstrap_servers=[address],
                         *args)

if __name__ == "__main__":
    args= parse_arguments()
    address= args.address    
    folder_path=Path(args.path)
    #connect
    kafka= kafka_conn(address)
    #get the signal_data object list from the folder
    images_buffs=[]
    signalDataList=read_signals_from_folder(folder_path,max_files=args.n)
    serializer = KafkaMessageSerializer(SerializationFormat.JSON)
    
    # Create a message
    time_step=0.1
    for sig in signalDataList:
        #get the cf
        fs= sig.get_global_info().get("core:sample_rate",FS)
        cf= sig.get_captures()[0].get("core:frequency",CF)
        #get the fs
        print(fs,cf)
        sample_count=int(len(sig.read_samples()))
        signal_time = int(sample_count/fs)
        total_segs=int(signal_time/time_step)
        print(total_segs)
        if time_step is not None and  total_segs >1:
            time_steps_signals= int(signal_time/time_step)
            sample_count_per_step= int(sample_count/time_steps_signals)
            for offset in range(time_steps_signals):
                segment=sig.handle.read_samples(offset*sample_count_per_step,sample_count_per_step)
                print(f"Segment:{segment}, length :{len(segment)}")
                img_buff,img_size=spectogram(segment,fs=fs,nperseg=1024,cf=cf)
                #send the bytes information of the images
                try:
                    #serialize the message
                    message = KafkaMessage(
                        key="",
                        value={
                            "image":img_buff,
                            "size": img_size
                        }
                    )
                    kb,vb= serializer.serialize_message(message)
                    # send image buffer to the broker
                    kafka.send(TOPIC,vb)
                    kafka.flush() 
                except Exception as e:
                    raise e
        time.sleep(1)
