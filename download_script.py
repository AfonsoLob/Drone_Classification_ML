# Download .sigmf-medatadata and .sigmf-data files from a given URL
# For us to not take into account the downsampling factor in runtime we will downsample directly from URL
# So we will download, then we will downsample and save the downsampled version to a new file
# folders: server_signals, server_signals_downsampled

import requests
import os
import numpy as np
import scipy
import matplotlib.pyplot as plt
import sigmf
import argparse
from pathlib import Path

class SignalData:
    def __init__(self, path:str):
        self.path = path
        self.handle = sigmf.sigmffile.fromfile(path)
        self.samples = None
        self.global_info = None
        self.captures = None
        self.annotations = None

    def get_drone_name(self):
        return os.path.basename(os.path.dirname(self.path))
    
    def get_file_name(self):
        return os.path.basename(self.path)
    
    def read_samples(self) -> np.ndarray:
        if self.samples is None:
            self.samples = self.handle.read_samples()
        return np.array(self.samples, dtype=np.complex64)

    def get_global_info(self):
        if self.global_info is None:
            self.global_info = self.handle.get_global_info()
        return self.global_info

    def get_captures(self):
        if self.captures is None:
            self.captures = self.handle.get_captures()
        return self.captures

    def get_annotations(self):
        if self.annotations is None: 
            self.annotations = self.handle.get_annotations()
        return self.annotations
    
    def __str__(self):
        return f"{self.get_file_name()} ({self.get_drone_name()}) - {self.get_global_info().get('core:sample_rate', 'N/A')/1e6:.2f} MHz, {self.get_global_info().get('core:datatype', 'N/A')}"




# In case we want to download files from a server
# def download_signal(url, output_path="server_signals", n=10):
#     # create output directory if it doesn't exist
#     os.makedirs(output_path, exist_ok=True)

#     # downloads "n" files from the given URL, the URL has all files listed
#     # need to check if those files are already downloaded

#     for i in range(n):
#         filename = f"signal_{i}.sigmf-data"
#         file_url = f""
        
def down_sample(samples, k):
    # Remove every k-th sample and return the rest
    # if k <= 0:
    #     raise ValueError("k must be greater than 0")
    # indices = np.arange(len(sample))
    # print(indices)
    # mask = (indices) % k != 0
    # print(mask)
    # return sample[mask]
    # new_array = []

    # for i in range(len(sample)):
    #     if i % k != 0:
    #         new_array.append(sample[i])

    # return new_array

    idx=0
    while True:
        print(idx)
        if ( idx+1) % k == 0:
            np.delete(samples,[idx-1,idx+1])
        else:
            idx+=1
        if idx == len(samples):
            break
    print(len(samples))
    return samples
    


def generate_spectrogram(signal, fs=1.0, nperseg=256, noverlap=128):
    pass

# def read_signal(file_path):
#     """Reads a signal from a binary file and returns it as a numpy array of complex64."""
#     return np.fromfile(file_path, dtype=np.complex64)


def _parse_datatype(datatype_str):
    type_map = {
        'cf32_le': np.complex64,
        'cf64_le': np.complex128,
        'ci16_le': np.dtype([('real', np.int16), ('imag', np.int16)]),
        'ci8': np.dtype([('real', np.int8), ('imag', np.int8)]),
        'rf32_le': np.float32,
        'rf64_le': np.float64,
        'ri16_le': np.int16,
        'ri8': np.int8,
    }
    return type_map.get(datatype_str, np.complex64)


def convert_to_sigmf_data(signal, output_path):
    """Saves the signal to a binary file in .sigmf-data format."""
    signal.tofile(output_path)




if __name__ == "__main__":

    
    signal = Path("./Autel Evo II und Potensic Atom 2.4G 2.sigmf-data") 
        
    signal_data = SignalData(str(signal))
    print("1")

    samples = signal_data.read_samples()
    print("2")

    sampled_file = down_sample(samples, 20)
    print("3")

    print(f"Original signal length: {len(signal)}")
    print(f"Downsampled signal length: {len(sampled_file)}")

    downsampled_signal = convert_to_sigmf_data(sampled_file, "downsampled_signal.sigmf-data")


    










