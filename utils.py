import matplotlib.pyplot as plt 
from PIL import Image
import io
from download_script import SignalData

FS=125e9
CF=2.4e9

def generate_spectrogram(signal,cf=CF, fs=FS, nperseg=1024, noverlap=0,time_step=None,show=False):
    sample_count=len(signal)
    signal_time = int(sample_count/fs)
    if time_step is not None and int(signal_time/time_step) >1:
        time_steps_signals= int(signal_time/time_step)
        sample_count_per_step= sample_count/time_steps_signals
        samples = [ signal[step*sample_count_per_step:step+1*sample_count_per_step] for step in range(time_steps_signals)]
    else:
        samples=signal
    result=[]  
    print(f"Samples:{type(samples[0])}")
    if type(samples[0]) == "list":
        for i,s in enumerate(samples):
            print(f"{i+1}:samples[{[s[:10]]}], length ={len(s)}")
            result.append(spectogram(s,nperseg,fs,cf,noverlap=noverlap,show=show))
    else:
        result.append(spectogram(samples,nperseg,fs,cf,noverlap=noverlap,show=show))
    
    return result


def spectogram(samples,nperseg,fs=FS,cf=CF,noverlap=0,show=False):
    fig, ax = plt.subplots(figsize=(10, 4))
    # Generate spectrogram and capture the actual frequency bins used
    Pxx, freqs, bins, im = ax.specgram(samples, NFFT=nperseg, Fs=fs, Fc=cf, noverlap=noverlap)
    # Remove all whitespace, labels, and ticks
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)

    buf = io.BytesIO()
    # Save with no padding - spectrogram fills entire image
    if show:
        plt.show(block=True)
    fig.savefig(buf, format="png", dpi=150, bbox_inches='tight', pad_inches=0)
    image=Image.open(buf)
    plt.close(fig)
    buf.seek(0)
    return buf, image.size

def read_signals_from_folder(folder,max_files=None):
        if not folder.exists() or not folder.is_dir():
            print(f"Warning: Folder not found or path provided isn't a folder: {folder}")
        sigmf_files=[]

        for data_file in folder.rglob('*.sigmf-data'):
            if data_file.is_file():
                try:
                    signal_data = SignalData(str(data_file))
                    print(f"HEERE:{signal_data}")
                    sigmf_files.append(signal_data)
                    
                    # Stop after finding max_files
                    if max_files is not None and len(sigmf_files) >= max_files:
                        print(f"  Reached limit of {max_files} files, stopping discovery")
                        break
                except Exception as e:
                    print(f"  Error loading {data_file}: {e}")
        return sigmf_files 
