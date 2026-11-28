"""
DICTATE 3.0 — Offline, accuracy-focused speech-to-text for Windows
No Groq, no paid API, no internet needed after the model is downloaded.

Recommended setup (Python 3.12, 64-bit):
    py -3.12 -m pip install --upgrade pip
    py -3.12 -m pip install faster-whisper PyAudio numpy

Run:
    py -3.12 dictate_3_0.py

First launch downloads the Whisper model once (internet required).
The model is then cached locally and transcription works offline.
"""

import os
import re
import time
import wave
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox
from datetime import datetime

import numpy as np
import pyaudio
from faster_whisper import WhisperModel


# ------------------------------- CONFIG -------------------------------

SAMPLE_RATE = 16000
CHANNELS = 1
FORMAT = pyaudio.paInt16
CHUNK_MS = 30
CHUNK = int(SAMPLE_RATE * CHUNK_MS / 1000)

# Accuracy-first model. medium.en is a good fit for 6 GB VRAM with int8_float16.
MODEL_NAME = "medium.en"
GPU_COMPUTE = "int8_float16"
CPU_COMPUTE = "int8"

# Silence-based phrase segmentation.
SILENCE_SECONDS = 0.65
MIN_PHRASE_SECONDS = 0.65
MAX_PHRASE_SECONDS = 14.0
NOISE_CALIBRATION_SECONDS = 0.8
ENERGY_MULTIPLIER = 2.2
MIN_ENERGY_THRESHOLD = 260

WORD_FIXES = {
    "python": "Python",
    "javascript": "JavaScript",
    "github": "GitHub",
    "vs code": "VS Code",
    "api": "API",
    "chat gpt": "ChatGPT",
    "forex": "Forex",
    "html": "HTML",
    "css": "CSS",
    "godot": "Godot",
    "after effects": "After Effects",
    "pytorch": "PyTorch",
    "whisper": "Whisper",
}

BG = "#0b1020"
PANEL = "#111a2e"
PANEL2 = "#17233b"
TEXT = "#e8eefc"
MUTED = "#93a4c3"
ACCENT = "#4f8cff"
GREEN = "#25c58a"
RED = "#ef5350"
BORDER = "#263653"


# ------------------------------- TEXT -------------------------------

def fix_words(text):
    for wrong in sorted(WORD_FIXES, key=len, reverse=True):
        text = re.sub(r"\b" + re.escape(wrong) + r"\b",
                      WORD_FIXES[wrong], text, flags=re.IGNORECASE)
    text = re.sub(r"\bi\b", "I", text)
    return text.strip()


def clean_transcript(text):
    """Conservative offline formatting; does not rewrite the speaker's meaning."""
    t = fix_words(text)
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)
    t = re.sub(r"([,;!?])(?=\S)", r"\1 ", t)
    if t:
        t = t[0].upper() + t[1:]
        if not re.search(r'[.!?…:;"\']$', t):
            t += "."
    return t


# ------------------------------- APP -------------------------------

class DictateApp:
    def __init__(self, root):
        self.root = root
        self.root.title("DICTATE 3.0 — Offline Voice Studio")
        self.root.geometry("1000x700")
        self.root.minsize(740, 540)
        self.root.configure(bg=BG)

        self.audio = None
        self.stream = None
        self.capture_thread = None
        self.model = None
        self.model_device = "Not loaded"
        self.model_ready = threading.Event()
        self.model_error = None

        self.is_recording = False
        self.closing = False
        self.audio_queue = queue.Queue()
        self.ui_queue = queue.Queue()
        self.undo_stack = []

        self._build_ui()
        self._bind_shortcuts()

        self.model_thread = threading.Thread(target=self._load_model, daemon=True)
        self.model_thread.start()
        self.transcribe_thread = threading.Thread(target=self._transcribe_worker, daemon=True)
        self.transcribe_thread.start()
        self.root.after(80, self._poll_ui)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def _build_ui(self):
        header = tk.Frame(self.root, bg=BG)
        header.pack(fill="x", padx=22, pady=(18, 12))

        left = tk.Frame(header, bg=BG)
        left.pack(side="left")
        tk.Label(left, text="DICTATE", bg=BG, fg=TEXT,
                 font=("Segoe UI", 24, "bold")).pack(anchor="w")
        tk.Label(left, text="3.0  /  OFFLINE SPEECH INTELLIGENCE",
                 bg=BG, fg=MUTED, font=("Segoe UI", 9, "bold")).pack(anchor="w")

        self.device_label = tk.Label(header, text="MODEL: LOADING...",
                                     bg=BG, fg="#f3c969",
                                     font=("Segoe UI", 9, "bold"))
        self.device_label.pack(side="right", pady=15)

        bar = tk.Frame(self.root, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        bar.pack(fill="x", padx=22, pady=(0, 12))

        self.record_btn = tk.Button(
            bar, text="●  START RECORDING", command=self.toggle_recording,
            bg=ACCENT, fg="white", activebackground="#3678ed",
            activeforeground="white", relief="flat", bd=0,
            font=("Segoe UI", 10, "bold"), padx=18, pady=12, cursor="hand2"
        )
        self.record_btn.pack(side="left", padx=12, pady=10)

        self.dot = tk.Label(bar, text="●", bg=PANEL, fg=GREEN,
                            font=("Segoe UI", 13))
        self.dot.pack(side="left", padx=(8, 3))
        self.status = tk.Label(bar, text="Loading offline speech model...",
                               bg=PANEL, fg=MUTED, font=("Segoe UI", 10))
        self.status.pack(side="left")

        self.activity = tk.Label(bar, text="", bg=PANEL, fg="#f3c969",
                                 font=("Segoe UI", 9, "bold"))
        self.activity.pack(side="right", padx=15)

        editor = tk.Frame(self.root, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        editor.pack(fill="both", expand=True, padx=22, pady=(0, 12))

        editor_top = tk.Frame(editor, bg=PANEL)
        editor_top.pack(fill="x", padx=15, pady=(12, 7))
        tk.Label(editor_top, text="TRANSCRIPT", bg=PANEL, fg=TEXT,
                 font=("Segoe UI", 10, "bold")).pack(side="left")
        tk.Label(editor_top, text="Audio is processed locally on your PC",
                 bg=PANEL, fg=MUTED, font=("Segoe UI", 9)).pack(side="right")

        text_frame = tk.Frame(editor, bg=PANEL)
        text_frame.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self.text = tk.Text(
            text_frame, wrap="word", undo=True, maxundo=-1,
            bg="#0e1729", fg=TEXT, insertbackground="white",
            selectbackground="#294b7e", relief="flat", bd=0,
            font=("Segoe UI", 12), padx=16, pady=15,
            spacing1=3, spacing3=5
        )
        scroll = tk.Scrollbar(text_frame, command=self.text.yview)
        self.text.configure(yscrollcommand=scroll.set)
        self.text.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.text.bind("<KeyRelease>", lambda _e: self._update_counts())

        footer = tk.Frame(self.root, bg=BG)
        footer.pack(fill="x", padx=22, pady=(0, 12))
        self._button(footer, "Clean text", self.cleanup).pack(side="left", padx=(0, 7))
        self._button(footer, "Copy", self.copy).pack(side="left", padx=7)
        self._button(footer, "Save .txt", self.save).pack(side="left", padx=7)
        self._button(footer, "Undo", self.undo).pack(side="left", padx=7)
        self._button(footer, "Clear", self.clear, "#38202a").pack(side="left", padx=7)

        self.counts = tk.Label(footer, text="0 words · 0 characters",
                               bg=BG, fg=MUTED, font=("Segoe UI", 9))
        self.counts.pack(side="right", padx=5)
        tk.Label(
            self.root,
            text="SHORTCUTS  Ctrl+Space  Record/Stop     Ctrl+S  Save     Ctrl+Shift+C  Copy     Ctrl+L  Clear",
            bg=BG, fg="#7184a7", font=("Segoe UI", 8)
        ).pack(pady=(0, 8))

    def _button(self, parent, label, command, color=PANEL2):
        return tk.Button(
            parent, text=label, command=command, bg=color, fg=TEXT,
            activebackground="#263a5d", activeforeground="white",
            relief="flat", bd=0, padx=14, pady=9,
            font=("Segoe UI", 9, "bold"), cursor="hand2"
        )

    def _bind_shortcuts(self):
        self.root.bind("<Control-space>", lambda _e: self.toggle_recording())
        self.root.bind("<Control-s>", lambda _e: self.save())
        self.root.bind("<Control-Shift-C>", lambda _e: self.copy())
        self.root.bind("<Control-l>", lambda _e: self.clear())

    # ---------------- model loading ----------------

    def _load_model(self):
        try:
            self.ui_queue.put(("status", "Loading medium.en model (first run may download it)..."))
            try:
                self.model = WhisperModel(
                    MODEL_NAME, device="cuda", compute_type=GPU_COMPUTE
                )
                self.model_device = "RTX 3050 GPU"
            except Exception as gpu_exc:
                print("CUDA unavailable; switching to CPU:", gpu_exc)
                self.ui_queue.put(("status", "GPU setup unavailable — loading CPU model..."))
                self.model = WhisperModel(
                    MODEL_NAME, device="cpu", compute_type=CPU_COMPUTE,
                    cpu_threads=max(2, (os.cpu_count() or 4) - 1)
                )
                self.model_device = "CPU (int8)"
            self.model_ready.set()
            self.ui_queue.put(("model_ready", self.model_device))
        except Exception as exc:
            self.model_error = str(exc)
            self.model_ready.set()
            self.ui_queue.put(("model_error", self.model_error))

    # ---------------- recording ----------------

    def toggle_recording(self):
        if self.is_recording:
            self.stop_recording()
        else:
            self.start_recording()

    def start_recording(self):
        if not self.model_ready.is_set():
            self.status.config(text="Please wait — speech model is still loading")
            return
        if self.model is None:
            messagebox.showerror("Model error", self.model_error or "The model did not load.")
            return
        try:
            self.audio = pyaudio.PyAudio()
            self.stream = self.audio.open(
                format=FORMAT, channels=CHANNELS, rate=SAMPLE_RATE,
                input=True, frames_per_buffer=CHUNK
            )
            self.is_recording = True
            self.record_btn.config(text="■  STOP RECORDING", bg=RED,
                                   activebackground="#d94340")
            self.dot.config(fg=RED)
            self.status.config(text="Calibrating microphone...")
            self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
            self.capture_thread.start()
        except Exception as exc:
            self._release_audio()
            messagebox.showerror(
                "Microphone error",
                f"Could not open the microphone:\n\n{exc}\n\n"
                "Check Windows microphone permission and close other apps using the mic."
            )
            self.status.config(text="Microphone unavailable")

    def _capture_loop(self):
        frames = []
        noise_samples = []
        calibration_chunks = max(1, int(NOISE_CALIBRATION_SECONDS * 1000 / CHUNK_MS))
        for _ in range(calibration_chunks):
            if not self.is_recording:
                break
            try:
                raw = self.stream.read(CHUNK, exception_on_overflow=False)
                frames.append(raw)
                noise_samples.append(self._rms(raw))
            except Exception as exc:
                self.ui_queue.put(("error", f"Microphone read error: {exc}"))
                self.is_recording = False
                return

        noise_floor = float(np.median(noise_samples)) if noise_samples else 100.0
        threshold = max(MIN_ENERGY_THRESHOLD, noise_floor * ENERGY_MULTIPLIER)
        self.ui_queue.put(("status", "Listening — speak naturally"))

        speech_frames = []
        speech_started = False
        silence_chunks = 0
        max_chunks = int(MAX_PHRASE_SECONDS * 1000 / CHUNK_MS)
        min_chunks = int(MIN_PHRASE_SECONDS * 1000 / CHUNK_MS)
        silence_limit = max(1, int(SILENCE_SECONDS * 1000 / CHUNK_MS))

        while self.is_recording:
            try:
                raw = self.stream.read(CHUNK, exception_on_overflow=False)
            except Exception as exc:
                self.ui_queue.put(("error", f"Microphone read error: {exc}"))
                break

            energy = self._rms(raw)
            if energy >= threshold:
                speech_started = True
                silence_chunks = 0
                speech_frames.append(raw)
            elif speech_started:
                speech_frames.append(raw)
                silence_chunks += 1

            if speech_started and (
                silence_chunks >= silence_limit or len(speech_frames) >= max_chunks
            ):
                if len(speech_frames) >= min_chunks:
                    audio_bytes = b"".join(speech_frames)
                    self.audio_queue.put(audio_bytes)
                    self.ui_queue.put(("status", "Transcribing speech locally..."))
                speech_frames = []
                speech_started = False
                silence_chunks = 0

        # Flush the final phrase when Stop is pressed.
        if speech_frames and len(speech_frames) >= min_chunks:
            self.audio_queue.put(b"".join(speech_frames))
        self.ui_queue.put(("recording_stopped", None))

    @staticmethod
    def _rms(raw):
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
        if samples.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(samples * samples)))

    def stop_recording(self):
        self.is_recording = False
        self._release_audio()
        self.record_btn.config(text="●  START RECORDING", bg=ACCENT,
                               activebackground="#3678ed")
        self.dot.config(fg=GREEN)
        self.status.config(text="Stopping microphone... processing final phrase if present")

    def _release_audio(self):
        if self.stream is not None:
            try:
                self.stream.stop_stream()
                self.stream.close()
            except Exception:
                pass
            self.stream = None
        if self.audio is not None:
            try:
                self.audio.terminate()
            except Exception:
                pass
            self.audio = None

    # ---------------- transcription worker ----------------

    def _transcribe_worker(self):
        while not self.closing:
            try:
                audio_bytes = self.audio_queue.get(timeout=0.25)
            except queue.Empty:
                continue
            try:
                samples = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                segments, info = self.model.transcribe(
                    samples,
                    language="en",
                    beam_size=5,
                    best_of=5,
                    temperature=0.0,
                    condition_on_previous_text=True,
                    vad_filter=False,
                    word_timestamps=False,
                    initial_prompt=(
                        "Technical English transcription. Correct capitalization for "
                        "Python, JavaScript, GitHub, VS Code, API, ChatGPT, Forex, "
                        "HTML, CSS, Godot, After Effects and PyTorch."
                    ),
                )
                result = " ".join(segment.text.strip() for segment in segments).strip()
                if result:
                    self.ui_queue.put(("transcript", clean_transcript(result)))
                else:
                    self.ui_queue.put(("status", "No clear speech detected — try again"))
            except Exception as exc:
                self.ui_queue.put(("error", f"Transcription failed: {exc}"))
            finally:
                self.audio_queue.task_done()
                self.ui_queue.put(("queue_check", None))

    # ---------------- UI queue ----------------

    def _poll_ui(self):
        if self.closing:
            return
        try:
            while True:
                kind, value = self.ui_queue.get_nowait()
                if kind == "status":
                    self.status.config(text=value)
                elif kind == "model_ready":
                    self.device_label.config(text=f"MODEL: MEDIUM.EN  ·  {value.upper()}", fg=GREEN)
                    self.status.config(text="Ready — offline model loaded")
                elif kind == "model_error":
                    self.device_label.config(text="MODEL: FAILED", fg=RED)
                    self.status.config(text="Model failed to load")
                    messagebox.showerror("Model download/load failed", value)
                elif kind == "transcript":
                    self._append_transcript(value)
                elif kind == "recording_stopped":
                    if not self.is_recording:
                        self.status.config(text="Stopped — ready")
                elif kind == "error":
                    self.status.config(text="Error")
                    messagebox.showerror("DICTATE error", value)
                elif kind == "queue_check":
                    if not self.is_recording and self.audio_queue.empty():
                        self.status.config(text="Stopped — ready")
        except queue.Empty:
            pass
        self.root.after(80, self._poll_ui)

    # ---------------- editing and export ----------------

    def _append_transcript(self, value):
        current = self.text.get("1.0", "end-1c").rstrip()
        if current:
            self.text.insert("end", " " + value)
        else:
            self.text.insert("end", value)
        self.text.see("end")
        self._update_counts()
        if self.is_recording:
            self.status.config(text="Listening — speak naturally")

    def _update_counts(self):
        content = self.text.get("1.0", "end-1c")
        self.counts.config(text=f"{len(content.split())} words · {len(content)} characters")

    def _snapshot(self):
        self.undo_stack.append(self.text.get("1.0", "end-1c"))
        if len(self.undo_stack) > 50:
            self.undo_stack.pop(0)

    def cleanup(self):
        original = self.text.get("1.0", "end-1c")
        cleaned = clean_transcript(original)
        if cleaned != original:
            self._snapshot()
            self.text.delete("1.0", "end")
            self.text.insert("1.0", cleaned)
            self.status.config(text="Text cleaned")
            self._update_counts()

    def copy(self):
        content = self.text.get("1.0", "end-1c")
        if not content:
            self.status.config(text="Nothing to copy")
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(content)
        self.status.config(text="Copied to clipboard")

    def save(self):
        content = self.text.get("1.0", "end-1c")
        if not content.strip():
            self.status.config(text="Nothing to save")
            return
        name = datetime.now().strftime("dictate-%Y%m%d-%H%M%S.txt")
        path = filedialog.asksaveasfilename(
            defaultextension=".txt", initialfile=name,
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")]
        )
        if path:
            try:
                with open(path, "w", encoding="utf-8-sig") as f:
                    f.write(content)
                self.status.config(text="Transcript saved")
            except OSError as exc:
                messagebox.showerror("Save failed", str(exc))

    def clear(self):
        content = self.text.get("1.0", "end-1c")
        if content:
            self._snapshot()
            self.text.delete("1.0", "end")
            self._update_counts()
            self.status.config(text="Transcript cleared")

    def undo(self):
        if self.undo_stack:
            previous = self.undo_stack.pop()
            self.text.delete("1.0", "end")
            self.text.insert("1.0", previous)
            self._update_counts()
            self.status.config(text="Undo complete")
        else:
            try:
                self.text.edit_undo()
                self._update_counts()
            except tk.TclError:
                self.status.config(text="Nothing to undo")

    def close(self):
        self.closing = True
        self.is_recording = False
        self._release_audio()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = DictateApp(root)
    root.mainloop()
