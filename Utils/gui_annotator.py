#!/usr/bin/env python3
"""Interactive SigMF burst detection and manual labeling GUI."""
import argparse
import io
import json
import sys
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import sigmf
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
from sigmf import SigMFFile

import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Make sure we can import the annotation scripts
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
SCRIPTS_ROOT = PROJECT_ROOT / "annotation-scripts-main"
sys.path.append(str(SCRIPTS_ROOT))
from burst_detector import main as burst_detector_main  # type: ignore
from burst_detector_2 import main as burst_detector2_main  # type: ignore
from burst_detector_3 import main as burst_detector3_main  # type: ignore

DETECTORS = {
    "(burst_detector)": burst_detector_main,
    "(burst_detector_2)": burst_detector2_main,
    "(burst_detector_3)": burst_detector3_main,
}


@dataclass
class Rectangle:
    start_time: float
    duration: float
    f_low: float
    f_high: float
    label: str
    canvas_id: Optional[int] = None
    text_id: Optional[int] = None


@dataclass
class AppState:
    path: Optional[Path] = None
    rectangles: List[Rectangle] = field(default_factory=list)
    image: Optional[Image.Image] = None
    image_tk: Optional[ImageTk.PhotoImage] = None
    waveform_image: Optional[Image.Image] = None
    waveform_image_tk: Optional[ImageTk.PhotoImage] = None
    drawing_rect: Optional[int] = None
    start_x: int = 0
    start_y: int = 0
    fs: float = 0.0
    cf: float = 0.0
    duration: float = 0.0
    freq_low: float = 0.0
    freq_high: float = 0.0
    actual_freq_low: float = 0.0
    actual_freq_high: float = 0.0
    actual_time_start: float = 0.0
    actual_time_end: float = 0.0
    plot_xlim: tuple[float, float] = (0.0, 0.0)
    plot_ylim: tuple[float, float] = (0.0, 0.0)
    plot_bounds: tuple[int, int, int, int] = (0, 0, 0, 0)  # (left, top, right, bottom) in pixels
    file_list: List[Path] = field(default_factory=list)
    file_index: int = -1


class AnnotatorApp(tk.Tk):
    DEFAULT_OUTLINE = "red"
    DEFAULT_OUTLINE_WIDTH = 1.5
    SELECTED_OUTLINE = "#00FFFF"
    SELECTED_OUTLINE_WIDTH = 3
    DEFAULT_TEXT_FILL = "yellow"
    SELECTED_TEXT_FILL = "#00FFFF"
    DEFAULT_FONT = ("Arial", 8)
    SELECTED_FONT = ("Arial", 8, "bold")
    STARTING_SECOND = 0.0

    def __init__(self, start) -> None:
        super().__init__()
        self.title("SigMF Annotator")
        self.state = AppState()
        self.class_choices = self._load_class_choices()
        self.start_time_var = tk.StringVar(value=f"{start:.1f}")
        self._build_ui()
        self.update_navigation_buttons()
        self.STARTING_SECOND = start

    # ------------------------------------------------------------------
    # UI
    def _build_ui(self) -> None:
        # Configure main window for horizontal layout
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)  # Spectrogram area gets the space

        # Top control panel - organized in sections
        panel_bg = "#f4f6f8"
        control_panel = tk.Frame(self, padx=16, pady=12, bg=panel_bg, relief="groove", bd=1)
        control_panel.grid(row=0, column=0, sticky="ew", padx=12, pady=10)
        control_panel.grid_columnconfigure(0, weight=0)
        control_panel.grid_columnconfigure(1, weight=1)
        control_panel.grid_columnconfigure(2, weight=1)
        control_panel.grid_columnconfigure(3, weight=0)

        # Section 1: File operations
        file_frame = tk.LabelFrame(control_panel, text="File", font=("Arial", 10, "bold"), padx=10, pady=8, bg=panel_bg)
        file_frame.grid(row=0, column=0, rowspan=2, padx=(0, 18), sticky="n")
        file_frame.configure(labelanchor="n")

        self._create_button(file_frame, "Load .sigmf-meta", self.load_file).pack(fill="x", pady=(0, 6))
        self.prev_button = self._create_button(file_frame, "Previous", self.load_previous_file, state=tk.DISABLED)
        self.prev_button.pack(fill="x", pady=3)
        self.next_button = self._create_button(file_frame, "Next", self.load_next_file, state=tk.DISABLED)
        self.next_button.pack(fill="x", pady=3)

        # File name display
        self.file_label = tk.Label(file_frame, text="No file loaded", font=("Arial", 8), fg="#6b7280", bg=panel_bg, wraplength=150, justify="center")
        self.file_label.pack(pady=(8, 0))

        # Section 2: Detector selection
        detector_frame = tk.LabelFrame(control_panel, text="Detector", font=("Arial", 10, "bold"), padx=10, pady=8, bg=panel_bg)
        detector_frame.grid(row=0, column=1, padx=(0, 18), sticky="new")
        self.detector_var = tk.StringVar(value=list(DETECTORS.keys())[0])
        detector_menu = tk.OptionMenu(detector_frame, self.detector_var, *DETECTORS.keys())
        detector_menu.config(width=22)
        detector_menu.pack(fill="x")

        # Section 2b: Time window controls
        time_frame = tk.LabelFrame(control_panel, text="Time Window", font=("Arial", 10, "bold"), padx=10, pady=8, bg=panel_bg)
        time_frame.grid(row=1, column=1, padx=(0, 18), sticky="nw")
        tk.Label(time_frame, text="Start (s):", bg=panel_bg).grid(row=0, column=0, sticky="w")
        self.start_entry = tk.Entry(time_frame, textvariable=self.start_time_var, width=14, relief="solid", bd=1)
        self.start_entry.grid(row=0, column=1, padx=(6, 0), sticky="ew")
        self._create_button(time_frame, "Apply", self.apply_start_time, width=14).grid(row=1, column=0, columnspan=2, pady=(8, 0))
        time_frame.grid_columnconfigure(1, weight=1)
        
        # Section 3: Parameters
        params_frame = tk.LabelFrame(control_panel, text="Parameters", font=("Arial", 10, "bold"), padx=12, pady=10, bg=panel_bg)
        params_frame.grid(row=0, column=2, rowspan=2, padx=(0, 18), sticky="nsew")
        param_fields = [
            ("Threshold", "threshold_var", "20"),
            ("Min BW", "min_bw_var", ""),
            ("Max BW", "max_bw_var", ""),
            ("Min Len", "min_len_var", ""),
            ("Max Len", "max_len_var", ""),
        ]
        for row_idx, (label, attr, default) in enumerate(param_fields):
            tk.Label(params_frame, text=f"{label}:", anchor="w", bg=panel_bg).grid(row=row_idx, column=0, sticky="w", pady=4)
            var = tk.StringVar(value=default)
            entry = tk.Entry(params_frame, textvariable=var, width=14, relief="solid", bd=1)
            entry.grid(row=row_idx, column=1, sticky="ew", pady=4)
            setattr(self, attr, var)
        params_frame.grid_columnconfigure(1, weight=1)

        # Section 4: Actions
        actions_frame = tk.LabelFrame(control_panel, text="Actions", font=("Arial", 10, "bold"), padx=12, pady=12, bg=panel_bg)
        actions_frame.grid(row=0, column=3, rowspan=2, sticky="n")
        
        self._create_button(actions_frame, "Run Detector", self.run_detector, bg="#2f855a").pack(fill="x", pady=3)
        self._create_button(actions_frame, "Save Params", self.save_parameters, bg="#2b6cb0").pack(fill="x", pady=3)
        self._create_button(actions_frame, "Clear All", self.clear_all, bg="#c53030").pack(fill="x", pady=3)
        self._create_button(actions_frame, "Save Labels", self.save_labels, bg="#6b46c1").pack(fill="x", pady=3)

        # Section 5: Annotation controls
        annot_frame = tk.LabelFrame(control_panel, text="Annotation", font=("Arial", 10, "bold"), padx=12, pady=12, bg=panel_bg)
        annot_frame.grid(row=0, column=4, rowspan=2, padx=(0, 6), sticky="n")
        
        tk.Label(annot_frame, text="Class:", bg=panel_bg).pack(anchor="w")
        self.label_var = tk.StringVar(value="")
        label_menu = tk.OptionMenu(annot_frame, self.label_var, "", *self.class_choices)
        label_menu.config(width=18)
        label_menu.pack(fill="x", pady=(6, 10))
        
        self._create_button(annot_frame, "Set Class", self.apply_label_to_selected, bg="#d97706").pack(fill="x", pady=3)
        self._create_button(annot_frame, "Delete Selected", self.delete_selected, bg="#97266d").pack(fill="x", pady=3)

        # Main content area
        content = tk.Frame(self, padx=10, pady=10)
        content.grid(row=1, column=0, sticky="nsew")
        content.columnconfigure(0, weight=1)
        content.rowconfigure(0, weight=1)
        content.rowconfigure(1, weight=0)

        # Spectrogram canvas
        self.canvas = tk.Canvas(content, bg="black", relief="sunken", bd=2)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

        # Waveform canvas
        self.waveform_canvas = tk.Canvas(content, bg="black", relief="sunken", bd=2, height=150)
        self.waveform_canvas.grid(row=1, column=0, sticky="ew", pady=(8, 0))

        # Rectangle list (horizontal at bottom)
        list_frame = tk.Frame(self, bg="#f5f5f5", relief="sunken", bd=1)
        list_frame.grid(row=2, column=0, sticky="ew", padx=10, pady=5)
        list_frame.columnconfigure(0, weight=1)
        
        tk.Label(list_frame, text="Detected Annotations:", font=("Arial", 10, "bold")).pack(anchor="w", padx=5, pady=(5, 0))
        self.rect_list = tk.Listbox(list_frame, height=4, font=("Arial", 9))
        self.rect_list.pack(fill="x", padx=5, pady=(5, 5))
        self.rect_list.bind("<<ListboxSelect>>", self.on_select)

    # ------------------------------------------------------------------
    # File handling
    def load_file(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("SigMF metadata", "*.sigmf-meta")])
        if not path:
            return
        selected = Path(path)
        index = self._prepare_file_list(selected)
        if index == -1:
            messagebox.showerror("Error", "Unable to determine file order for navigation.")
            return
        self._load_file_at_index(index)

    def apply_start_time(self) -> None:
        value = self.start_time_var.get().strip()
        if not value:
            return
        try:
            start_val = float(value)
            if start_val < 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid Input", "Start time must be a non-negative number.")
            self.start_time_var.set(f"{self.STARTING_SECOND:.1f}")
            return

        self.STARTING_SECOND = start_val
        if self.state.path is not None:
            self._load_from_path(self.state.path)

    def load_previous_file(self) -> None:
        if self.state.file_index <= 0:
            return
        self._load_file_at_index(self.state.file_index - 1)

    def load_next_file(self) -> None:
        if not self.state.file_list:
            return
        if self.state.file_index >= len(self.state.file_list) - 1:
            return
        self._load_file_at_index(self.state.file_index + 1)

    def _load_file_at_index(self, index: int) -> None:
        if not self.state.file_list or index < 0 or index >= len(self.state.file_list):
            return
        self.state.file_index = index
        path = self.state.file_list[index]
        self._load_from_path(path)
        self.update_navigation_buttons()

    def _prepare_file_list(self, selected: Path) -> int:
        directory = selected.parent
        files = sorted(directory.glob("*.sigmf-meta"))
        selected_resolved = selected.resolve()
        index = -1
        for i, candidate in enumerate(files):
            if candidate.resolve() == selected_resolved:
                index = i
                break
        if index == -1:
            files.append(selected)
            files.sort()
            for i, candidate in enumerate(files):
                if candidate.resolve() == selected_resolved:
                    index = i
                    break
        self.state.file_list = files
        self.state.file_index = index
        return index

    def _load_from_path(self, path: Path) -> None:
        self.state.path = path

        # Update file name display
        file_name = path.name
        self.file_label.config(text=file_name, fg="black")
        self.start_time_var.set(f"{self.STARTING_SECOND:.1f}")

        meta = sigmf.sigmffile.fromfile(str(path), skip_checksum=True)
        fs = meta.get_global_field(SigMFFile.SAMPLE_RATE_KEY)
        cf = meta.get_capture_info(0).get(SigMFFile.FREQUENCY_KEY, 0)
        start = int(self.STARTING_SECOND * fs)
        sample_count = int(fs * 0.1)

        samples = meta.read_samples(start_index=start, count=sample_count)  # Read up to 0.1s of data

        fig, ax = plt.subplots(figsize=(10, 4))
        # Generate spectrogram and capture the actual frequency bins used
        Pxx, freqs, bins, im = ax.specgram(samples, NFFT=1024, Fs=fs, Fc=cf, noverlap=0)

        # Remove all whitespace, labels, and ticks
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.spines['left'].set_visible(False)

        # Store the actual frequency range used by matplotlib
        self.state.actual_freq_low = freqs[0] + cf
        self.state.actual_freq_high = freqs[-1] + cf
        self.state.actual_time_start = bins[0]
        self.state.actual_time_end = bins[-1]

        buf = io.BytesIO()
        # Save with no padding - spectrogram fills entire image
        fig.savefig(buf, format="png", dpi=150, bbox_inches='tight', pad_inches=0)
        plt.close(fig)
        buf.seek(0)

        self.state.image = Image.open(buf)
        self.state.image_tk = ImageTk.PhotoImage(self.state.image)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.state.image_tk)
        self.canvas.config(width=self.state.image.width, height=self.state.image.height)

        # Waveform plot (magnitude)
        time_axis = np.arange(len(samples)) / fs if fs else np.arange(len(samples))
        waveform = np.abs(samples)
        fig_wf, ax_wf = plt.subplots(figsize=(10, 2))
        ax_wf.plot(time_axis, waveform, color="#00d9ff", linewidth=0.7)
        ax_wf.set_xlim(time_axis[0], time_axis[-1] if len(time_axis) > 0 else 0)
        ax_wf.set_xticks([])
        ax_wf.set_yticks([])
        for spine in ax_wf.spines.values():
            spine.set_visible(False)
        buf_wf = io.BytesIO()
        fig_wf.savefig(buf_wf, format="png", dpi=150, bbox_inches='tight', pad_inches=0)
        plt.close(fig_wf)
        buf_wf.seek(0)

        self.state.waveform_image = Image.open(buf_wf)
        self.state.waveform_image_tk = ImageTk.PhotoImage(self.state.waveform_image)
        self.waveform_canvas.delete("all")
        self.waveform_canvas.create_image(0, 0, anchor="nw", image=self.state.waveform_image_tk)
        self.waveform_canvas.config(width=self.state.waveform_image.width, height=self.state.waveform_image.height)

        # Force canvas update
        self.canvas.update()
        self.waveform_canvas.update()

        self.state.fs = fs
        self.state.cf = cf
        self.state.duration = len(samples) / fs if fs else 0
        self.state.freq_low = cf - fs / 2
        self.state.freq_high = cf + fs / 2
        # Initialize actual ranges (will be updated by spectrogram generation)
        self.state.actual_freq_low = self.state.freq_low
        self.state.actual_freq_high = self.state.freq_high
        self.state.actual_time_start = self.STARTING_SECOND
        self.state.actual_time_end = self.STARTING_SECOND + self.state.duration

        self.state.rectangles.clear()
        self.rect_list.delete(0, tk.END)
        self.canvas.delete("rect")
        self.load_annotations()

    def update_navigation_buttons(self) -> None:
        prev_state = tk.NORMAL if self.state.file_index > 0 else tk.DISABLED
        next_state = tk.NORMAL if self.state.file_list and self.state.file_index < len(self.state.file_list) - 1 else tk.DISABLED
        self.prev_button.config(state=prev_state)
        self.next_button.config(state=next_state)

    # ------------------------------------------------------------------
    # Detector execution
    def run_detector(self) -> None:
        if self.state.path is None:
            messagebox.showerror("Error", "Load a SigMF metadata file first.")
            return
        
        # Build parameters from input fields
        params = {}
        if self.threshold_var.get().strip():
            try:
                params["threshold"] = float(self.threshold_var.get())
            except ValueError:
                messagebox.showerror("Error", "Threshold must be a number")
                return
        
        if self.min_bw_var.get().strip():
            try:
                params["min_bw"] = float(self.min_bw_var.get())
            except ValueError:
                messagebox.showerror("Error", "Min BW must be a number")
                return
        
        if self.max_bw_var.get().strip():
            try:
                params["max_bw"] = float(self.max_bw_var.get())
            except ValueError:
                messagebox.showerror("Error", "Max BW must be a number")
                return
        
        if self.min_len_var.get().strip():
            try:
                params["min_len"] = float(self.min_len_var.get())
            except ValueError:
                messagebox.showerror("Error", "Min Len must be a number")
                return
        
        if self.max_len_var.get().strip():
            try:
                params["max_len"] = float(self.max_len_var.get())
            except ValueError:
                messagebox.showerror("Error", "Max Len must be a number")
                return
        
        detector_fn = DETECTORS[self.detector_var.get()]
        argv = ["burst_detector.py", str(self.state.path)]
        argv.extend(["--start", str(self.STARTING_SECOND)])
        argv.extend(["--length", str(0.1)])
        print(argv)
        for key, value in params.items():
            argv.extend([f"--{key}", str(value)])
        def worker() -> None:
            orig = sys.argv
            sys.argv = argv
            try:
                detector_fn()
            finally:
                sys.argv = orig
            self.after(100, self.load_annotations)

        threading.Thread(target=worker, daemon=True).start()

    def save_parameters(self) -> None:
        if self.state.path is None:
            messagebox.showerror("Error", "Load a SigMF metadata file first.")
            return

        config_path = PROJECT_ROOT / "sigmf_yolo/workflow_config.json"
        if not config_path.exists():
            messagebox.showerror("Error", f"Config file not found: {config_path}")
            return

        args: Dict[str, Any] = {}

        def parse_float(label: str, value_str: str) -> Optional[float]:
            text = value_str.strip()
            if not text:
                return None
            try:
                return float(text)
            except ValueError:
                messagebox.showerror("Error", f"{label} must be a number.")
                raise

        try:
            threshold_val = parse_float("Threshold", self.threshold_var.get())
            if threshold_val is not None:
                args["threshold"] = threshold_val

            min_bw_val = parse_float("Min BW", self.min_bw_var.get())
            if min_bw_val is not None:
                args["min_bw"] = min_bw_val

            max_bw_val = parse_float("Max BW", self.max_bw_var.get())
            if max_bw_val is not None:
                args["max_bw"] = max_bw_val

            min_len_val = parse_float("Min Len", self.min_len_var.get())
            if min_len_val is not None:
                args["min_len"] = min_len_val

            max_len_val = parse_float("Max Len", self.max_len_var.get())
            if max_len_val is not None:
                args["max_len"] = max_len_val
        except ValueError:
            return

        label_value = self.label_var.get().strip()
        if label_value:
            args["label"] = label_value

        detector_key = self.detector_var.get()
        detector_name = detector_key.strip("()")
        step = {
            "detector": f"{detector_name}.py",
            "args": args,
        }
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        task_entry = {
            "name": f"GUI Saved {self.state.path.stem} @ {timestamp}",
            "paths": [str(self.state.path)],
            "steps": [step],
        }

        try:
            with config_path.open("r", encoding="utf-8") as handle:
                config = json.load(handle)
        except json.JSONDecodeError as exc:
            messagebox.showerror("Error", f"Failed to parse config file:\n{exc}")
            return

        tasks = config.get("tasks")
        if tasks is None:
            tasks = []
            config["tasks"] = tasks
        tasks.append(task_entry)

        try:
            with config_path.open("w", encoding="utf-8") as handle:
                json.dump(config, handle, indent=2)
                handle.write("\n")
        except OSError as exc:
            messagebox.showerror("Error", f"Failed to write config file:\n{exc}")
            return

        messagebox.showinfo("Saved", "Parameters stored in workflow_config.json")

    # ------------------------------------------------------------------
    # Annotation syncing
    def load_annotations(self) -> None:
        if self.state.path is None:
            return
        meta = sigmf.sigmffile.fromfile(str(self.state.path), skip_checksum=True)
        fs = meta.get_global_field(SigMFFile.SAMPLE_RATE_KEY)

        self.state.rectangles.clear()
        self.rect_list.delete(0, tk.END)
        self.canvas.delete("rect")

        for an in meta._metadata.get(SigMFFile.ANNOTATION_KEY, []):
            start_sec = an.get(SigMFFile.START_INDEX_KEY, 0) / fs
            length_sec = an.get(SigMFFile.LENGTH_INDEX_KEY, 0) / fs
            if start_sec < self.state.actual_time_start or start_sec > self.state.actual_time_end:
                continue
            rect = Rectangle(
                start_time=start_sec,
                duration=length_sec,
                f_low=an.get(SigMFFile.FLO_KEY, 0),
                f_high=an.get(SigMFFile.FHI_KEY, 0),
                label=an.get(SigMFFile.LABEL_KEY, "")
            )
            self.add_rectangle(rect)

    # ------------------------------------------------------------------
    # Canvas interactions
    def on_press(self, event: tk.Event) -> None:
        if self.state.image_tk is None:
            return
        self.state.start_x, self.state.start_y = event.x, event.y
        self.state.drawing_rect = self.canvas.create_rectangle(event.x, event.y, event.x, event.y, outline="yellow", tags="rect")

    def on_drag(self, event: tk.Event) -> None:
        if self.state.drawing_rect is None:
            return
        self.canvas.coords(self.state.drawing_rect, self.state.start_x, self.state.start_y, event.x, event.y)

    def on_release(self, event: tk.Event) -> None:
        if self.state.drawing_rect is None or self.state.image is None:
            return
        x0, y0, x1, y1 = self.canvas.coords(self.state.drawing_rect)
        if abs(x1 - x0) < 2 or abs(y1 - y0) < 2:
            self.canvas.delete(self.state.drawing_rect)
            self.state.drawing_rect = None
            return
        rect = self.pixel_rect_to_domain(x0, y0, x1, y1, "")
        rect.canvas_id = self.state.drawing_rect
        self.canvas.itemconfig(
            rect.canvas_id,
            outline=self.DEFAULT_OUTLINE,
            width=self.DEFAULT_OUTLINE_WIDTH,
        )
        self.state.rectangles.append(rect)
        self.update_rect_list(select_indices=[len(self.state.rectangles) - 1])
        self.state.drawing_rect = None

    # ------------------------------------------------------------------
    # Rectangle list actions
    def on_select(self, event: tk.Event) -> None:
        idxs = self._selected_indices()
        if not idxs:
            self.refresh_selection_styles()
            return
        rect = self.state.rectangles[idxs[0]]
        self.label_var.set(rect.label if self._label_is_valid(rect.label) else "")
        self.refresh_selection_styles()

    def delete_selected(self) -> None:
        idxs = self._selected_indices()
        for idx in reversed(idxs):
            rect = self.state.rectangles.pop(idx)
            if rect.canvas_id is not None:
                self.canvas.delete(rect.canvas_id)
            if rect.text_id is not None:
                self.canvas.delete(rect.text_id)
        if self.state.rectangles:
            next_idx = min(idxs[0], len(self.state.rectangles) - 1) if idxs else None
        else:
            next_idx = None
        self.update_rect_list(select_indices=[next_idx] if next_idx is not None else [])

    def clear_all(self) -> None:
        for rect in self.state.rectangles:
            if rect.canvas_id is not None:
                self.canvas.delete(rect.canvas_id)
            if rect.text_id is not None:
                self.canvas.delete(rect.text_id)
        self.state.rectangles.clear()
        self.update_rect_list(select_indices=[])

    # ------------------------------------------------------------------
    # Saving
    def save_labels(self) -> None:
        if self.state.path is None:
            messagebox.showerror("Error", "Load a SigMF file first.")
            return
        meta = sigmf.sigmffile.fromfile(str(self.state.path), skip_checksum=True)
        fs = meta.get_global_field(SigMFFile.SAMPLE_RATE_KEY)
        annotations: List[Dict[str, Any]] = []
        for rect in self.state.rectangles:
            annotations.append({
                SigMFFile.START_INDEX_KEY: int(round(rect.start_time * fs)),
                SigMFFile.LENGTH_INDEX_KEY: int(round(rect.duration * fs)),
                SigMFFile.FLO_KEY: rect.f_low,
                SigMFFile.FHI_KEY: rect.f_high,
                SigMFFile.LABEL_KEY: rect.label,
            })
        meta._metadata[SigMFFile.ANNOTATION_KEY] = annotations
        meta.tofile(str(self.state.path))
        messagebox.showinfo("Saved", "Annotations updated.")

    # ------------------------------------------------------------------
    # Helpers
    def update_rect_list(self, select_indices: Optional[List[int]] = None) -> None:
        if select_indices is None:
            select_indices = self._selected_indices()
        self.rect_list.delete(0, tk.END)
        for rect in self.state.rectangles:
            bw = (rect.f_high - rect.f_low) / 1e6
            self.rect_list.insert(tk.END, f"{rect.label or '[no label]'} | t={rect.start_time*1e3:.1f} ms bw={bw:.2f} MHz")
        for idx in select_indices:
            if idx is not None and 0 <= idx < self.rect_list.size():
                self.rect_list.selection_set(idx)
                self.rect_list.activate(idx)
                self.rect_list.see(idx)
        self.refresh_selection_styles()

    def refresh_selection_styles(self) -> None:
        selected = set(self._selected_indices())
        for idx, rect in enumerate(self.state.rectangles):
            if rect.canvas_id is None:
                continue
            if idx in selected:
                self.canvas.itemconfig(rect.canvas_id, outline=self.SELECTED_OUTLINE, width=self.SELECTED_OUTLINE_WIDTH)
                self.canvas.tag_raise(rect.canvas_id)
                if rect.text_id is not None:
                    self.canvas.itemconfig(rect.text_id, fill=self.SELECTED_TEXT_FILL, font=self.SELECTED_FONT)
                    self.canvas.tag_raise(rect.text_id)
            else:
                self.canvas.itemconfig(rect.canvas_id, outline=self.DEFAULT_OUTLINE, width=self.DEFAULT_OUTLINE_WIDTH)
                if rect.text_id is not None:
                    self.canvas.itemconfig(rect.text_id, fill=self.DEFAULT_TEXT_FILL, font=self.DEFAULT_FONT)

    def pixel_rect_to_domain(self, x0: float, y0: float, x1: float, y1: float, label: str) -> Rectangle:
        if self.state.image is None or self.state.actual_time_end <= self.state.actual_time_start:
            return Rectangle(0.0, 0.0, 0.0, 0.0, label)
        
        width, height = self.state.image.size
        freq_span = self.state.actual_freq_high - self.state.actual_freq_low
        time_span = self.state.actual_time_end - self.state.actual_time_start
        
        # Ensure coordinates are within bounds
        x0 = max(0, min(width, x0))
        x1 = max(0, min(width, x1))
        y0 = max(0, min(height, y0))
        y1 = max(0, min(height, y1))
        
        # Sort coordinates to ensure proper rectangle
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
        
        # Convert pixel coordinates to time domain
        start_time = self.state.actual_time_start + (x0 / width) * time_span
        duration = ((x1 - x0) / width) * time_span
        
        # Convert pixel coordinates to frequency domain
        # Note: frequency axis is inverted (high freq at top)
        f_high = self.state.actual_freq_high - (y0 / height) * freq_span
        f_low = self.state.actual_freq_high - (y1 / height) * freq_span
        
        return Rectangle(start_time=start_time, duration=duration, f_low=f_low, f_high=f_high, label=label)

    def domain_rect_to_pixels(self, rect: Rectangle) -> tuple[int, int, int, int]:
        if self.state.image is None or self.state.actual_time_end <= self.state.actual_time_start:
            return (0, 0, 0, 0)
        
        width, height = self.state.image.size
        freq_span = self.state.actual_freq_high - self.state.actual_freq_low
        time_span = self.state.actual_time_end - self.state.actual_time_start
        
        # Convert time coordinates to pixels
        x0 = ((rect.start_time - self.state.actual_time_start) / time_span) * width
        x1 = ((rect.start_time + rect.duration - self.state.actual_time_start) / time_span) * width
        
        # Convert frequency coordinates to pixels
        # Note: frequency axis is inverted (high freq at top)
        y0 = (self.state.actual_freq_high - rect.f_high) / freq_span * height
        y1 = (self.state.actual_freq_high - rect.f_low) / freq_span * height
        
        # Ensure coordinates are within bounds
        x0 = max(0, min(width, int(x0)))
        x1 = max(0, min(width, int(x1)))
        y0 = max(0, min(height, int(y0)))
        y1 = max(0, min(height, int(y1)))
        
        return x0, y0, x1, y1

    def add_rectangle(self, rect: Rectangle) -> None:
        coords = self.domain_rect_to_pixels(rect)
        x0, y0, x1, y1 = coords
        
        # Create rectangle
        canvas_id = self.canvas.create_rectangle(
            *coords,
            outline=self.DEFAULT_OUTLINE,
            width=self.DEFAULT_OUTLINE_WIDTH,
            tags="rect",
        )
        rect.canvas_id = canvas_id

        # Add text label if rectangle has a label
        if rect.label:
            # Position text at the top-left of the rectangle
            text_x = x0 + 2
            text_y = y0 + 2
            rect.text_id = self.canvas.create_text(
                text_x,
                text_y,
                text=rect.label,
                fill=self.DEFAULT_TEXT_FILL,
                font=self.DEFAULT_FONT,
                anchor="nw",
                tags="rect",
            )

        self.state.rectangles.append(rect)
        self.update_rect_list()

    def apply_label_to_selected(self) -> None:
        label = self.label_var.get()
        if not label:
            return
        if not self._label_is_valid(label):
            messagebox.showerror("Error", "Select a class from the dropdown before labeling.")
            return
        for idx in self._selected_indices():
            rect = self.state.rectangles[idx]
            rect.label = label
            
            # Update text label on canvas
            if rect.text_id is not None:
                self.canvas.delete(rect.text_id)
                rect.text_id = None
            
            # Add new text label
            if rect.canvas_id is not None:
                coords = self.canvas.coords(rect.canvas_id)
                if coords:
                    x0, y0, x1, y1 = coords
                    text_x = x0 + 2
                    text_y = y0 + 2
                    rect.text_id = self.canvas.create_text(
                        text_x,
                        text_y,
                        text=label,
                        fill=self.DEFAULT_TEXT_FILL,
                        font=self.DEFAULT_FONT,
                        anchor="nw",
                        tags="rect",
                    )
        self.update_rect_list()

    def _create_button(self, parent: tk.Widget, text: str, command, *, bg: str = "#2563eb", fg: str = "white", width: int = 18, state: str = tk.NORMAL) -> tk.Button:
        button = tk.Button(
            parent,
            text=text,
            command=command,
            width=width,
            bg=bg,
            fg=fg,
            activebackground=bg,
            activeforeground=fg,
            relief="flat",
            bd=0,
            pady=6,
            font=("Arial", 9, "bold"),
        )
        button.configure(cursor="hand2")
        button["state"] = state
        return button

    def _selected_indices(self) -> List[int]:
        return [int(i) for i in self.rect_list.curselection()]

    def _label_is_valid(self, label: str) -> bool:
        return label in self.class_choices

    def _load_class_choices(self) -> List[str]:
        class_file = PROJECT_ROOT / "class_list.txt"
        try:
            with class_file.open("r", encoding="utf-8") as handle:
                classes = [line.strip() for line in handle if line.strip()]
        except OSError:
            messagebox.showerror("Error", f"Unable to read class list from {class_file}.")
            classes = []
        return classes



def main() -> None:
    # Command-line args: 
    parser = argparse.ArgumentParser(description="Argument for window selection")
    parser.add_argument("--start", type=float, default=0.0, help="Window starting point")
    args = parser.parse_args()

    app = AnnotatorApp(args.start)
    app.mainloop()
    


if __name__ == "__main__":
    main()
