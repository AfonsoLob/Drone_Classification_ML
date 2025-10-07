import argparse
import numpy as np
import sigmf
from sigmf import SigMFFile
from scipy import fft
from scipy.signal import medfilt
from pathlib import Path
from dataclasses import dataclass
import sys

# Add Utils directory to path for local imports
sys.path.insert(0, str(Path(__file__).parent))
from burst_detector import run
from spar import SPAR


VERSION = '1.1'
NAME = f'{Path(__file__).name}'

@dataclass
class Plugin: 
    sample_rate: int = 0
    center_freq: int = 0

    # Custom Params
    threshold_dB: float = 5.0
    freq_threshold_dB: float = None
    label: str = ''
    verbose: bool = False # print intermediate results
    debug: bool = False # plot intermediate results for debugging
    # time domain averaging
    navg_per_MHz: int = 1 # relative to sample rate
    percentile: int = 10 # percentile for noise estimation
    # FFT resolution bandwidth
    rbw: int = 100000 # Hz
    # bounding box restrictions
    min_len: float = 1.5e-5 # s
    max_len: float = np.inf # s
    min_bw: float = 1e6 # Hz
    max_bw: float = 1e8 # Hz
    # merge bounding boxes
    merge_rel_len: float = 0.01 # overlap in time relative to maximum box length for merging two annotations
    merge_rel_bw: float = -0.08 # overlap in frequency relative to maximum box bandwidth for merging two annotations
    # REMARK: negative values allow to merge two annotations with a small distance in time/frequency
    
    def run(self, samples):
        # estimate noise
        N = int(self.navg_per_MHz * self.sample_rate / 1e6)
        pwr = np.abs(samples[:len(samples)//N*N])**2
        pwr = np.sum(np.reshape(pwr, (-1, N)), axis=1) / N
        pwr = 10 * np.log10(pwr)
        pwr = medfilt(pwr, 31) #TODO
        noise = np.percentile(pwr, self.percentile)
        thr_dB = noise + self.threshold_dB
        noise_level = noise - 10 * np.log10(self.sample_rate)
        if self.verbose or self.debug: 
            print('noise level estimate:', f'{noise_level:.2f}', 'dB/Hz')

        # burst detection
        peaks = (pwr >= thr_dB)
        peaks = np.concatenate([np.array([0]), peaks]).astype(np.int8)
        peaks[-1] = 0
        peaks = peaks[1:] - peaks[:-1]
        packet_start = np.nonzero(peaks == 1)[0]
        packet_end = np.nonzero(peaks == -1)[0]
        assert packet_start.shape == packet_end.shape
        if self.verbose or self.debug: 
            print(len(packet_start), 'bursts detected')
        packets = np.zeros_like(pwr)
        for s,e in zip(packet_start, packet_end):
            packets[s:e] = 1
        if self.debug:
            from matplotlib import pyplot as plt
            spwr = pwr[:min(100000, len(pwr))] 
            xd = np.arange(len(spwr))*N/self.sample_rate
            max_v = np.max(spwr)
            dv = max_v - noise
            plt.figure()
            plt.plot(xd, spwr)
            plt.plot(xd, thr_dB*np.ones(spwr.shape))
            plt.plot(xd, packets[:len(spwr)] * 1.1*dv + noise)
            plt.title(f"(Subset of) Detected packets")
            plt.show(block=True)
        packet_start = np.clip(packet_start - 1, a_min=0, a_max=len(pwr)) * N
        packet_end = np.clip(packet_end + 1, a_min=0, a_max=len(pwr)) * N

        # iterate over all bursts
        fft_size = int(self.sample_rate // self.rbw)
        stp_size = int(fft_size // 2)
        xf = fft.fftshift(fft.fftfreq(fft_size,d=1/self.sample_rate))
        boxes = []
        for i, (s,e) in enumerate(zip(packet_start, packet_end)):
            psize = (e - s) / self.sample_rate
            if psize < self.min_len or psize > self.max_len:
                continue

            # calculate spectrum estimate
            data = samples[s:e]
            num_fft = int((len(data)-fft_size) // stp_size + 1)
            spectrum = np.zeros(fft_size, dtype=np.float32)
            win = np.hanning(fft_size).astype(np.complex64)
            win /= np.sqrt((np.abs(win)**2).sum())
            for i in range(num_fft):
                spectrum += np.abs(fft.fftshift(fft.fft(win*data[i*stp_size:i*stp_size+fft_size])))
            spectrum /= num_fft * np.sqrt(self.sample_rate)
            spectrum[spectrum<=0] = np.finfo(float).eps**2
            spectrum = 20*np.log10(spectrum)
            if self.freq_threshold_dB is None:
                thr_dB = (np.max(spectrum) + noise_level) / 2
            else:
                thr_dB = noise_level + self.freq_threshold_dB
            if self.debug:
                plt.figure()
                plt.plot(xf, spectrum)
                plt.plot(xf, thr_dB*np.ones(fft_size))
                plt.plot(xf, noise_level*np.ones(fft_size))
                plt.title(f"Spectrum (length: {psize*1e3} ms)")
                plt.show(block=True)

            mask = np.nonzero(spectrum >= thr_dB)[0]
            fl = round(xf[mask[0]]) + self.center_freq
            fu = round(xf[mask[-1]]) + self.center_freq
            bw = fu - fl
            if bw < self.min_bw or bw > self.max_bw:
                continue
            else:
                boxes.append([s, e-s, fl ,fu])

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

        if self.verbose or self.debug: print("num boxes:", len(boxes)) 

        # convert to SigMF annotations
        annotations = []
        for bx in boxes:
            an = {}
            an[SigMFFile.START_INDEX_KEY] = int(bx[0])
            an[SigMFFile.LENGTH_INDEX_KEY] = int(bx[1])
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
        lmax = max(b1[1], b2[1]) * self.merge_rel_len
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
    ap.add_argument('-t', '--threshold', type=float, required=True, help='Time detection threshold [dB] above the noise floor')
    ap.add_argument('-l', '--label', type=str, default='', help='Add label to all annotations')
    ap.add_argument('-p', '--preserve', action='store_true', help='Preserve exisiting SigMF annotations')
    ap.add_argument('-v', '--verbose', action='store_true', help='Show intermediate results')
    ap.add_argument('-d', '--debug', action='store_true', help='Debug mode with intermediate output')
    ap.add_argument('--percentile', type=int, default=10, help='Percentile to estimate noise level')
    ap.add_argument('--freqthreshold', type=float, default=None, help='Frequency detection threshold [dB] above the noise floor')
    ap.add_argument('--min_len', type=float, default=1.5e-5, help='Minimum length [s] of an annotation')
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
    bd.freq_threshold_dB = args.freqthreshold
    bd.label = args.label
    bd.verbose = args.verbose
    bd.debug = args.debug
    bd.percentile = args.percentile
    bd.min_len = args.min_len
    bd.max_len = args.max_len
    bd.min_bw = args.min_bw
    bd.max_bw = args.max_bw
    run(bd, args, NAME, VERSION)


if __name__ == '__main__':
    main()
