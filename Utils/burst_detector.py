import argparse
import numpy as np
import cv2
import sigmf
from sigmf import SigMFFile
from scipy import fft
from scipy.signal import convolve2d
from pathlib import Path
from dataclasses import dataclass
import sys

# Add Utils directory to path for spar import
sys.path.insert(0, str(Path(__file__).parent))
from spar import SPAR

# template: IQEngine/plugins/simple_detector
# https://github.com/IQEngine/IQEngine/blob/main/plugins/src/simple_detector/simple_detector.py

VERSION = '1.3'
NAME = f'{Path(__file__).name}'

@dataclass
class Plugin: 
    sample_rate: int = 0
    center_freq: int = 0

    # Custom Params
    threshold_dB: float = 30.0
    label: str = ''
    verbose: bool = False # print intermediate results
    debug: bool = False # plot intermediate results for debugging
    # spectrogram/FFT resolution bandwidth
    rbw: int = 100000 # Hz
    # spectrogram averaging
    navg: int = 2 # number of averaging clipped spectrogram
    avg_len: tuple = (1,3) # averaging filter size in time x freq
    # bounding box restrictions
    min_len: float = 1e-5 # s
    max_len: float = np.inf # s
    min_bw: float = 1e6 # Hz
    max_bw: float = 1e8 # Hz
    # merge bounding boxes
    merge_rel_len: float = -0.01 # overlap in time relative to maximum box length for merging two annotations
    merge_rel_bw: float = -0.08 # overlap in frequency relative to maximum box bandwidth for merging two annotations
    # REMARK: negative values allow to merge two annotations with a small distance in time/frequency
    
    def run(self, samples):
       # calculate spectrogram
        fft_size = int(self.sample_rate // self.rbw)
        stp_size = int(fft_size // 2)
        num_rows = int((len(samples)-fft_size) // stp_size + 1)
        spectrogram = np.zeros((num_rows, fft_size), dtype=np.float32)
        win = np.hanning(fft_size).astype(np.complex64)
        win /= np.sqrt((np.abs(win)**2).sum())
        for i in range(num_rows):
            spectrogram[i,:] = np.abs(fft.fftshift(fft.fft(win*samples[i*stp_size:i*stp_size+fft_size])))
        spectrogram *= 1/np.sqrt(self.sample_rate)
        spectrogram[spectrogram<=0] = np.finfo(float).eps**2
        spectrogram = 20*np.log10(spectrogram)

        # estimate noise level
        val, edges = np.histogram(spectrogram.reshape(-1), 300)
        idx = np.argmax(val)
        noise_level = (edges[idx] + edges[idx+1])/2 #np.mean(spectrogram)

        # apply treshold
        threshold_level = noise_level + self.threshold_dB
        #spectrogram_bool = spectrogram > threshold_level
        spectrogram[spectrogram<threshold_level] = threshold_level
        spectrogram -= threshold_level
        if self.verbose or self.debug: print('noise level estimate:', f'{noise_level:.2f}', 'dB/Hz')
    
        # smoothing
        avg = np.ones(self.avg_len, dtype=spectrogram.dtype)/np.prod(self.avg_len)
        for ii in range(self.navg):
            spectrogram = convolve2d(spectrogram, avg, 'same')
        if self.debug:
            import matplotlib.pyplot as plt
            plt.imshow(spectrogram, aspect='auto')
            plt.show(block=True)
            #plt.savefig('spectrogram_bool.png')

        # get contours
        image_8bit = np.uint8(spectrogram/spectrogram.max() * 255)
        #threshold_level = 2#128 # arbitrary
        #_, binarized = cv2.threshold(image_8bit, threshold_level, 255, cv2.THRESH_BINARY)
        binarized = image_8bit
        contours, hierarchy = cv2.findContours(binarized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if self.debug:
            backtorgb = cv2.cvtColor(binarized, cv2.COLOR_GRAY2RGB) # need the image to be RGB to have color bounding boxes
            img = cv2.drawContours(backtorgb, contours, -1, (0, 0, 255), 1)
            plt.imshow(img, aspect='auto')
            plt.show(block=True)
            #cv2.imwrite('contours.png', img)

        # contours to box
        boxes = []
        for contour in contours:
            x,y,w,h = cv2.boundingRect(contour)
            st = int(y * stp_size)
            ln = int(h * stp_size)
            fl = int(x / fft_size * self.sample_rate - (self.sample_rate / 2) + self.center_freq) # Hz
            fu = int((x + w) / fft_size * self.sample_rate - (self.sample_rate / 2) + self.center_freq) # Hz
            boxes.append([st, ln, fl, fu])

        # merge boxes
        if self.verbose or self.debug: print("num boxes before merging:", len(boxes))
        boxes.sort(key=lambda x: x[0])
        for ii in range(2):
            boxes_merged = []
            for bx in boxes:
                appnd = True
                for mer in boxes_merged[max(len(boxes_merged)-100, 0):]:
                    if self._merge_boxes(mer, bx): 
                        appnd = False
                        break
                if appnd: boxes_merged.append(bx)
            boxes = boxes_merged
            
        # remove boxes that are too small/big
        if self.verbose or self.debug: print("num boxes before filtering:", len(boxes))
        boxes_filtered = []
        for bx in boxes:
            if bx[3]-bx[2] >= self.min_bw and bx[1]/self.sample_rate >= self.min_len and \
                bx[3]-bx[2] <= self.max_bw and bx[1]/self.sample_rate <= self.max_len:
                boxes_filtered.append(bx)
        boxes = boxes_filtered
        if self.verbose or self.debug: print("final num boxes:", len(boxes)) 

        # convert to SigMF annotations
        annotations = []
        for bx in boxes:
            an = {}
            an[SigMFFile.START_INDEX_KEY] = bx[0]
            an[SigMFFile.LENGTH_INDEX_KEY] = bx[1]
            an[SigMFFile.FLO_KEY] = bx[2]
            an[SigMFFile.FHI_KEY] = bx[3]
            an[SigMFFile.LABEL_KEY] = self.label
            an[SigMFFile.GENERATOR_KEY] = NAME
            annotations.append(an)

        return {
                "data_output" : [],
                "annotations" : annotations
            }
    
    def _merge_boxes(self, b1, b2): 
        # start, len [samples], f_low, f_upp [Hz]
        bmax = max(b1[3]-b1[2], b2[3]-b2[2]) * self.merge_rel_bw
        lmax = max(b1[1], b2[1])  * self.merge_rel_len
        e1, e2 = b1[0]+b1[1], b2[0]+b2[1]

        if e1-b2[0] >= lmax and e2-b1[0] >= lmax and \
            b1[3]-b2[2] >= bmax and b2[3]-b1[2] >= bmax:
            b1[2], b1[3] = min(b1[2], b2[2]), max(b1[3], b2[3])
            b1[0] = min(b1[0], b2[0])
            b1[1] = max(e1, e2) - b1[0]
            return True
        else:
            return False

def main():
    ap = argparse.ArgumentParser(description='Automatic annotation of clean SigMF recordings')
    ap.add_argument('filepath', type=str, nargs='+', help='Path to SigMF file or folder')
    ap.add_argument('-t', '--threshold', type=float, required=True, help='Detection threshold [dB] above the noise floor')
    ap.add_argument('-l', '--label', type=str, default='', help='Add label to all annotations')
    ap.add_argument('-p', '--preserve', action='store_true', help='Preserve exisiting SigMF annotations')
    ap.add_argument('-v', '--verbose', action='store_true', help='Show intermediate results')
    ap.add_argument('-d', '--debug', action='store_true', help='Debug mode with intermediate output')
    ap.add_argument('--min_len', type=float, default=1e-5, help='Minimum length [s] of an annotation')
    ap.add_argument('--max_len', type=float, default=10, help='Maximum length [s] of an annotation')
    ap.add_argument('--min_bw', type=float, default=1e6, help='Minimum bandwidth [Hz] of an annotation')
    ap.add_argument('--max_bw', type=float, default=1e8, help='Maximum bandwidth [Hz] of an annotation')
    ap.add_argument('--bandwidth', type=float, default=None, help='Bandwidth [Hz] to consider')
    ap.add_argument('--frequency', type=float, default=None, help='Frequency [Hz] to consider')
    ap.add_argument('--length', type=float, default=None, help='Length [s] to consider')
    ap.add_argument('--start', type=float, default=None, help='Time offset [s] to consider')
    args = ap.parse_args()
    
    # burst detector initialization
    bd = Plugin()
    bd.threshold_dB = args.threshold
    bd.label = args.label
    bd.verbose = args.verbose
    bd.debug = args.debug
    bd.min_len = args.min_len
    bd.max_len = args.max_len
    bd.min_bw = args.min_bw
    bd.max_bw = args.max_bw
    run(bd, args, NAME, VERSION)

def run(bd, args, name, version):
    print('Processing:')
    for path in args.filepath:
        # get file paths
        files = Path(path)
        if files.is_dir():
            files = files.rglob('*.sigmf-meta')
        else:
            files = [files]
        
        # process all files
        for filename in files:
            dt = SPAR.current_datetime()
            sig = sigmf.sigmffile.fromfile(str(filename), skip_checksum=True)
            fs = sig.get_global_field(SigMFFile.SAMPLE_RATE_KEY)
            cf = sig.get_capture_info(0).get(SigMFFile.FREQUENCY_KEY, 0)
            length = sig.sample_count/fs
            print(filename, '\nfs:', fs, 'Hz, length:', length, 's')
            
            start_index, count = 0, -1
            if args.start is not None: start_index = round(args.start * fs)
            if args.length is not None: count = round(args.length * fs)
            
            data = sig.read_samples(start_index, count)

            if args.frequency is not None or args.bandwidth is not None:
                dlen = len(data)
                if args.frequency is None: 
                    args.frequency = cf
                else:
                    freqoffset = args.frequency - cf
                    data *= np.exp(2*np.pi*1j * np.arange(dlen)/fs * -freqoffset)
                if args.bandwidth is None: 
                    args.bandwidth = fs
                    fs_r = fs
                else:
                    from scipy.signal import resample
                    num = round(args.bandwidth / fs * dlen)
                    data = resample(data, num)
                    fs_r = num / dlen * fs
                factor = fs/fs_r
                print('decimation factor:', factor)
                fs = args.bandwidth
                cf = args.frequency

            bd.sample_rate = fs
            bd.center_freq = cf
            res = bd.run(data)
            res = res['annotations']
            
            if args.frequency is not None or args.bandwidth is not None:
                for an in res:
                    an[SigMFFile.START_INDEX_KEY] = round(factor * an[SigMFFile.START_INDEX_KEY])
                    an[SigMFFile.LENGTH_INDEX_KEY] = round(factor * an[SigMFFile.LENGTH_INDEX_KEY])
            if args.start is not None:
                for an in res:
                    an[SigMFFile.START_INDEX_KEY] += start_index
            
            res.sort(key=lambda x: x[SigMFFile.START_INDEX_KEY])
            if args.preserve:
                sig._metadata[SigMFFile.ANNOTATION_KEY] += res
                sig._metadata[SigMFFile.ANNOTATION_KEY].sort(key=lambda x: x[SigMFFile.START_INDEX_KEY])
            else:
                sig._metadata[SigMFFile.ANNOTATION_KEY] = res

            # add spar extension and algorithm object
            SPAR.add_extension(sig)
            keys = [SigMFFile.START_INDEX_KEY, SigMFFile.LENGTH_INDEX_KEY, SigMFFile.FLO_KEY, 
                    SigMFFile.FHI_KEY, SigMFFile.LABEL_KEY]
            alg = SPAR.get_algorithm_object(name, keys, dt, version, 
                        params={"threshold_dB": bd.threshold_dB}) #TODO more params?
            SPAR.add_algorithm_object(sig, alg)

            sig.tofile(filename)

if __name__ == '__main__':
    main()
