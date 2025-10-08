import argparse
import numpy as np
import sigmf
from sigmf import SigMFFile
from scipy import fft
from scipy.signal import convolve2d
from scipy.ndimage import binary_closing, binary_opening, generate_binary_structure
from pathlib import Path
from dataclasses import dataclass
import cv2
import sys

# Add Utils directory to path for shared helpers
sys.path.insert(0, str(Path(__file__).parent))
from burst_detector import run as base_run  # reuse common run/preserve logic

VERSION = "1.0"
NAME = f"{Path(__file__).name}"


@dataclass
class Plugin:
    sample_rate: int = 0
    center_freq: int = 0

    # Detection parameters
    threshold_dB: float = 12.0
    percentile: int = 15
    label: str = "WiFi"
    verbose: bool = False
    debug: bool = False

    # Spectrogram settings
    rbw: int = 200_000  # Hz
    navg: int = 2
    avg_len: tuple = (3, 5)

    # Morphology
    time_closing: int = 3
    freq_closing: int = 40 # 9 - 12
    time_opening: int = 1
    freq_opening: int = 3

    # Bounding box constraints
    min_len: float = 5e-4  # s
    max_len: float = 0.2   # s
    min_bw: float = 5e6    # Hz
    max_bw: float = 40e6   # Hz
    margin: float = 0.01   # relative to time step size

    merge_rel_len: float = -0.05
    merge_rel_bw: float = -0.1

    def run(self, samples: np.ndarray):
        fft_size = int(self.sample_rate // self.rbw)
        fft_size = max(256, fft_size)
        stp_size = max(1, fft_size // 2)
        num_rows = max(1, int((len(samples) - fft_size) // stp_size + 1))

        spectrogram = np.zeros((num_rows, fft_size), dtype=np.float32)
        win = np.hanning(fft_size).astype(np.complex64)
        win /= np.sqrt((np.abs(win) ** 2).sum())

        for i in range(num_rows):
            segment = samples[i * stp_size: i * stp_size + fft_size]
            if len(segment) < fft_size:
                break
            spec_line = fft.fftshift(fft.fft(win * segment))
            spectrogram[i, :] = np.abs(spec_line)

        spectrogram *= 1 / np.sqrt(self.sample_rate)
        np.maximum(spectrogram, np.finfo(float).eps, out=spectrogram)
        spectrogram = 20 * np.log10(spectrogram)

        noise_level = np.percentile(spectrogram, self.percentile)
        if self.verbose or self.debug:
            print(f"noise level estimate: {noise_level:.2f} dB/Hz")

        threshold_level = noise_level + self.threshold_dB
        mask = spectrogram >= threshold_level

        if self.avg_len != (1, 1):
            avg = np.ones(self.avg_len, dtype=np.float32) / np.prod(self.avg_len)
            for _ in range(self.navg):
                spectrogram = convolve2d(spectrogram, avg, mode="same", boundary="symm")
            mask = spectrogram >= threshold_level

        struct_close = np.ones((max(1, self.time_closing), max(1, self.freq_closing)), dtype=bool)
        struct_open = np.ones((max(1, self.time_opening), max(1, self.freq_opening)), dtype=bool)

        mask = binary_closing(mask, structure=struct_close)
        if self.time_opening > 1 or self.freq_opening > 1:
            mask = binary_opening(mask, structure=struct_open)

        if self.debug:
            import matplotlib.pyplot as plt
            plt.figure(figsize=(10, 4))
            plt.imshow(spectrogram, aspect='auto', origin='lower')
            plt.title('Spectrogram (dB)')
            plt.colorbar()
            plt.figure(figsize=(10, 4))
            plt.imshow(mask, aspect='auto', origin='lower')
            plt.title('Binary mask after morphology')
            plt.show(block=True)

        image_8bit = (mask.astype(np.uint8) * 255)
        freq_kernel = np.ones((1, max(1, self.freq_closing * 2 + 1)), dtype=np.uint8)
        image_8bit = cv2.morphologyEx(image_8bit, cv2.MORPH_CLOSE, freq_kernel)

        contours, _ = cv2.findContours(image_8bit, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        flow_margin_pixels = max(1, int(0.7 * stp_size)) # IMPORTANT: Builds the bridge between gaps

        boxes = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w == 0 or h == 0:
                continue

            y0 = max(0, y - flow_margin_pixels)
            y1 = min(mask.shape[0], y + h + flow_margin_pixels)

            start_sample = int(y0 * stp_size)
            length_samples = int((y1 - y0) * stp_size)
            fl = int((x / fft_size) * self.sample_rate - (self.sample_rate / 2) + self.center_freq)
            fu = int(((x + w) / fft_size) * self.sample_rate - (self.sample_rate / 2) + self.center_freq)
            boxes.append([start_sample, length_samples, fl, fu])

        boxes.sort(key=lambda b: b[0])
        merged = []
        for bx in boxes:
            appended = True
            for existing in merged[max(len(merged) - 100, 0):]:
                if self._merge_boxes(existing, bx):
                    appended = False
                    break
            if appended:
                merged.append(bx)
        boxes = merged

        filtered = []
        for start, length, fl, fu in boxes:
            duration = length / self.sample_rate
            bandwidth = fu - fl
            if duration < self.min_len or duration > self.max_len:
                continue
            if bandwidth < self.min_bw or bandwidth > self.max_bw:
                continue
            filtered.append([start, length, fl, fu])

        if self.verbose:
            print(f"Detected {len(filtered)} WiFi bursts")

        annotations = []
        for start, length, fl, fu in filtered:
            ann = {
                SigMFFile.START_INDEX_KEY: int(start),
                SigMFFile.LENGTH_INDEX_KEY: int(length),
                SigMFFile.FLO_KEY: int(fl),
                SigMFFile.FHI_KEY: int(fu),
                SigMFFile.LABEL_KEY: self.label,
                SigMFFile.GENERATOR_KEY: NAME,
            }
            annotations.append(ann)

        return {"data_output": [], "annotations": annotations}

    def _merge_boxes(self, b1, b2):
        bmax = max(b1[3] - b1[2], b2[3] - b2[2]) * self.merge_rel_bw
        lmax = max(b1[1], b2[1]) * self.merge_rel_len
        e1, e2 = b1[0] + b1[1], b2[0] + b2[1]

        if e1 - b2[0] >= lmax and e2 - b1[0] >= lmax and \
                b1[3] - b2[2] >= bmax and b2[3] - b1[2] >= bmax:
            b1[2], b1[3] = min(b1[2], b2[2]), max(b1[3], b2[3])
            b1[0] = min(b1[0], b2[0])
            b1[1] = max(e1, e2) - b1[0]
            return True
        return False


def main():
    parser = argparse.ArgumentParser(description="WiFi-specific burst detector")
    parser.add_argument('filepath', type=str, nargs='+', help='Path to SigMF file or directory')
    parser.add_argument('-t', '--threshold', type=float, required=True,
                        help='Detection threshold [dB] above noise percentile')
    parser.add_argument('--percentile', type=int, default=15,
                        help='Percentile for noise estimate (dB domain)')
    parser.add_argument('-l', '--label', type=str, default='WiFi', help='Annotation label')
    parser.add_argument('--preserve', action='store_true', help='Preserve existing annotations')
    parser.add_argument('-v', '--verbose', action='store_true', help='Verbose output')
    parser.add_argument('-d', '--debug', action='store_true', help='Debug plots')
    parser.add_argument('--min_len', type=float, default=5e-4, help='Minimum duration [s]')
    parser.add_argument('--max_len', type=float, default=0.2, help='Maximum duration [s]')
    parser.add_argument('--min_bw', type=float, default=5e6, help='Minimum bandwidth [Hz]')
    parser.add_argument('--max_bw', type=float, default=40e6, help='Maximum bandwidth [Hz]')
    parser.add_argument('--rbw', type=int, default=200_000, help='Approximate RBW [Hz] for spectrogram')
    parser.add_argument('--bandwidth', type=float, default=None, help='Bandwidth [Hz] to consider')
    parser.add_argument('--frequency', type=float, default=None, help='Center frequency [Hz] for translation')
    parser.add_argument('--time_closing', type=int, default=3, help='Morphological closing size (time axis)')
    parser.add_argument('--freq_closing', type=int, default=9, help='Morphological closing size (freq axis)')
    parser.add_argument('--time_opening', type=int, default=1, help='Morphological opening size (time axis)')
    parser.add_argument('--freq_opening', type=int, default=3, help='Morphological opening size (freq axis)')
    parser.add_argument('--start', type=float, default=None, help='Time offset [s] to consider')
    parser.add_argument('--length', type=float, default=None, help='Clip length [s] to process')
    args = parser.parse_args()

    plugin = Plugin()
    plugin.threshold_dB = args.threshold
    plugin.percentile = args.percentile
    plugin.label = args.label
    plugin.verbose = args.verbose
    plugin.debug = args.debug
    plugin.min_len = args.min_len
    plugin.max_len = args.max_len
    plugin.min_bw = args.min_bw
    plugin.max_bw = args.max_bw
    plugin.rbw = args.rbw
    plugin.time_closing = args.time_closing
    plugin.freq_closing = args.freq_closing
    plugin.time_opening = args.time_opening
    plugin.freq_opening = args.freq_opening

    base_run(plugin, args, NAME, VERSION)


if __name__ == "__main__":
    main()
