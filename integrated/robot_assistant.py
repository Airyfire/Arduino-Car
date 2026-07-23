#!/usr/bin/env python3
"""Unified voice, driving and vision assistant for a Raspberry Pi 5 robot.

The fast path is deliberately separate from the slow path:
  * camera capture always writes only the newest frame;
  * YOLO reads a sampled newest frame (never a growing backlog);
  * speech recognition and text-to-speech run on their own threads;
  * Moondream is loaded once and used only after a detailed visual question;
  * Llama is loaded once and asked only to route ambiguous/chat requests.

Run from this directory or the project root. By default it uses the local
Ollama model `llama3.2:1b`.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import shutil
import subprocess
import threading
import time
import tempfile
import urllib.error
import urllib.request
import wave
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import onnxruntime as ort
import speech_recognition as sr
from PIL import Image
from picamera2 import Picamera2, Preview

# This keeps the proven serial/heartbeat implementation as the single owner of
# Arduino communications.  The project root is added so this works when this
# file is launched directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
import sys
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from arduinoAPI import ArduinoAPI, ArduinoAPIError  # noqa: E402


COCO_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass",
    "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
    "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed",
    "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
)
MOTION_WORDS = ("forward", "backward", "left", "right", "stop")


@dataclass
class Settings:
    yolo_model: Path = PROJECT_ROOT / "yolo11n.onnx"
    moondream_model: Path = PROJECT_ROOT / "moondream-0_5b-int8.mf"
    llama_model: Path | None = None
    ollama_model: str | None = "llama3.2:1b"
    camera_size: tuple[int, int] = (1280, 720)
    yolo_size: int = 416
    yolo_interval: float = 0.35
    confidence: float = 0.45
    headless: bool = False
    no_audio: bool = False
    audio_device: str | None = None
    microphone_device: int | None = None


class LatestValue:
    """A thread-safe one-item mailbox. New data replaces stale data."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._value: Any = None

    def put(self, value: Any) -> None:
        with self._lock:
            self._value = value

    def get(self) -> Any:
        with self._lock:
            return self._value


def put_latest(items: queue.Queue[Any], value: Any) -> None:
    """Queue one current job, dropping obsolete work rather than adding latency."""
    try:
        items.put_nowait(value)
    except queue.Full:
        try:
            items.get_nowait()
        except queue.Empty:
            pass
        try:
            items.put_nowait(value)
        except queue.Full:
            pass


@contextmanager
def silence_native_stderr() -> Any:
    """Hide ALSA/PyAudio device-probing noise, without hiding Python errors."""
    devnull = os.open(os.devnull, os.O_WRONLY)
    saved_stderr = os.dup(2)
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(saved_stderr, 2)
        os.close(devnull)
        os.close(saved_stderr)


def voice_hat_microphone_index() -> int | None:
    """Locate the Google Voice HAT rather than relying on ALSA's default card."""
    with silence_native_stderr():
        names = sr.Microphone.list_microphone_names()
    for index, name in enumerate(names):
        lowered = name.lower()
        if "voicehat" in lowered or "googlevoice" in lowered or "snd_rpi_google" in lowered:
            print(f"[speech] auto-selected Voice HAT microphone [{index}]: {name}")
            return index
    print("[speech] Google Voice HAT microphone was not found; using the system default")
    return None


class Camera:
    def __init__(self, size: tuple[int, int], yolo_size: int, use_native_preview: bool) -> None:
        self.latest = LatestValue()
        self.latest_yolo = LatestValue()
        self._running = threading.Event()
        self.size = size
        self.use_native_preview = use_native_preview
        self.preview_started = False
        self.picam = Picamera2()
        # The full main stream goes directly to the preview. The separate lores
        # stream is the only image YOLO touches, so inference cannot slow display.
        lores_height = max(2, int(yolo_size * size[1] / size[0]) // 2 * 2)
        config = self.picam.create_video_configuration(
            main={"size": size, "format": "RGB888"},
            lores={"size": (yolo_size, lores_height), "format": "YUV420"},
            buffer_count=6,
            controls={"FrameRate": 30,"NoiseReductionMode": 2,  # libcontrols.draft.NoiseReductionModeEnum.HighQuality
    },
        )
        self.picam.configure(config)
        self.thread = threading.Thread(target=self._capture_loop, name="camera", daemon=True)

    def start(self) -> None:
        # DRM renders on the Pi's physical console, not into an RDP/X11/Wayland
        # desktop. Prefer the OpenCV/Qt window whenever a desktop display is
        # present so a remote RDP user sees the camera feed.
        desktop_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        if self.use_native_preview and not desktop_display:
            try:
                # DRM is the non-Qt hardware path used by rpicam-hello. QTGL
                # conflicts with OpenCV's bundled Qt plugin in this environment.
                self.picam.start_preview(Preview.DRM)
                self.preview_started = True
            except Exception as exc:
                print(f"[camera] native preview unavailable ({exc}); falling back to OpenCV")
        elif self.use_native_preview:
            print("[camera] desktop display detected; using OpenCV preview for this session")
        self.picam.start()
        self._running.set()
        self.thread.start()

    def _capture_loop(self) -> None:
        while self._running.is_set():
            try:
                if self.preview_started:
                    # Do not copy the high-resolution display stream while it is
                    # being rendered by the GPU. Only pull the small YOLO stream.
                    yuv = self.picam.capture_array("lores")
                else:
                    arrays, _ = self.picam.capture_arrays(["main", "lores"])
                    bgr, yuv = arrays
                    self.latest.put((time.monotonic(), bgr))
                self.latest_yolo.put((time.monotonic(), yuv))
            except Exception as exc:
                print(f"[camera] {exc}")
                time.sleep(0.2)

    def frame_copy(self) -> np.ndarray | None:
        if self.preview_started:
            try:
                return self.picam.capture_array("main").copy()
            except Exception as exc:
                print(f"[camera] detail capture failed: {exc}")
                return None
        item = self.latest.get()
        return None if item is None else item[1].copy()

    def yolo_frame_copy(self) -> np.ndarray | None:
        item = self.latest_yolo.get()
        if item is None:
            return None
        # I420 conversion happens only at the low YOLO cadence, never at 30 FPS.
        return cv2.cvtColor(item[1], cv2.COLOR_YUV2BGR_I420)

    def set_overlay(self, detections: list[Any], source_size: tuple[int, int]) -> None:
        """Draw low-resolution YOLO results over the GPU-rendered main stream."""
        if not self.preview_started:
            return
        overlay = np.zeros((self.size[1], self.size[0], 4), dtype=np.uint8)
        source_width, source_height = source_size
        for item in detections:
            x, y, width, height = item.box
            x = round(x * self.size[0] / source_width)
            y = round(y * self.size[1] / source_height)
            width = round(width * self.size[0] / source_width)
            height = round(height * self.size[1] / source_height)
            cv2.rectangle(overlay, (x, y), (x + width, y + height), (40, 220, 40, 255), 2)
            cv2.putText(overlay, f"{item.name} {item.confidence:.0%}", (x, max(18, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, .5, (40, 220, 40, 255), 2)
        self.picam.set_overlay(overlay)

    def close(self) -> None:
        self._running.clear()
        self.thread.join(timeout=1)
        try:
            self.picam.stop()
        finally:
            if self.preview_started:
                self.picam.stop_preview()


@dataclass
class Detection:
    name: str
    confidence: float
    box: tuple[int, int, int, int]


class YoloDetector:
    def __init__(self, model_path: Path, input_size: int, confidence: float, interval: float) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"YOLO model not found: {model_path}")
        options = ort.SessionOptions()
        # Pi 5 has four cores; leaving cores available keeps audio/camera responsive.
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = input_size
        self.confidence = confidence
        self.interval = interval
        self.source_size = (input_size, input_size)
        self.latest = LatestValue()
        self._running = threading.Event()
        self.thread: threading.Thread | None = None

    def start(self, camera: Camera) -> None:
        self._running.set()
        self.thread = threading.Thread(target=self._loop, args=(camera,), name="yolo", daemon=True)
        self.thread.start()

    def _loop(self, camera: Camera) -> None:
        while self._running.is_set():
            started = time.monotonic()
            frame = camera.yolo_frame_copy()
            if frame is not None:
                try:
                    detections = self.detect(frame)
                    self.latest.put(detections)
                    camera.set_overlay(detections, self.source_size)
                except Exception as exc:
                    print(f"[yolo] {exc}")
            remaining = self.interval - (time.monotonic() - started)
            if remaining > 0:
                time.sleep(remaining)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        height, width = frame.shape[:2]
        self.source_size = (width, height)
        scale = min(self.input_size / width, self.input_size / height)
        resized = cv2.resize(frame, (round(width * scale), round(height * scale)))
        canvas = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        pad_x, pad_y = (self.input_size - resized.shape[1]) // 2, (self.input_size - resized.shape[0]) // 2
        canvas[pad_y:pad_y + resized.shape[0], pad_x:pad_x + resized.shape[1]] = resized
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (self.input_size, self.input_size), swapRB=True)
        output = self.session.run(None, {self.input_name: blob})[0]
        rows = output[0].T if output.ndim == 3 and output.shape[1] < output.shape[2] else output[0]
        boxes: list[list[int]] = []
        scores: list[float] = []
        class_ids: list[int] = []
        for row in rows:
            class_id = int(np.argmax(row[4:]))
            score = float(row[4 + class_id])
            if score < self.confidence:
                continue
            cx, cy, box_w, box_h = row[:4]
            x = int((cx - box_w / 2 - pad_x) / scale)
            y = int((cy - box_h / 2 - pad_y) / scale)
            bw, bh = int(box_w / scale), int(box_h / scale)
            boxes.append([max(0, x), max(0, y), min(bw, width), min(bh, height)])
            scores.append(score)
            class_ids.append(class_id)
        indices = cv2.dnn.NMSBoxes(boxes, scores, self.confidence, 0.45)
        return [Detection(COCO_CLASSES[class_ids[int(i)]], scores[int(i)], tuple(boxes[int(i)])) for i in indices]

    def summary(self) -> str:
        detections = self.latest.get() or []
        if not detections:
            return "I do not detect a known object right now."
        counts: dict[str, int] = {}
        for item in detections:
            counts[item.name] = counts.get(item.name, 0) + 1
        return "I can see " + ", ".join(f"{count} {name}{'' if count == 1 else 's'}" for name, count in counts.items()) + "."

    def annotate(self, frame: np.ndarray) -> np.ndarray:
        display_height, display_width = frame.shape[:2]
        source_width, source_height = self.source_size
        for item in self.latest.get() or []:
            x, y, w, h = item.box
            # Detection coordinates belong to the lores camera stream. Scale
            # them to the live high-resolution stream before drawing.
            x = round(x * display_width / source_width)
            y = round(y * display_height / source_height)
            w = round(w * display_width / source_width)
            h = round(h * display_height / source_height)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (40, 220, 40), 2)
            cv2.putText(frame, f"{item.name} {item.confidence:.0%}", (x, max(18, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, .5, (40, 220, 40), 2)
        return frame

    def close(self) -> None:
        self._running.clear()
        if self.thread:
            self.thread.join(timeout=1)


class Speaker:
    def __init__(self, enabled: bool, audio_device: str | None, speaking: threading.Event) -> None:
        self.enabled = enabled
        self.speaking = speaking
        self.audio_device = audio_device or os.environ.get("ROBOT_AUDIO_DEVICE") or self._detect_usb_audio_device()
        self.jobs: queue.Queue[str | None] = queue.Queue(maxsize=4)
        self.thread = threading.Thread(target=self._loop, name="speaker", daemon=True)
        self.thread.start()

    def say(self, text: str) -> None:
        text = " ".join(text.split())[:500]
        print(f"[robot] {text}")
        if self.enabled:
            # Mute recognition before queueing speech, preventing a queued TTS
            # line from being transcribed as a new robot command.
            self.speaking.set()
            put_latest(self.jobs, text)

    @staticmethod
    def _detect_usb_audio_device() -> str | None:
        """Prefer the connected USB speaker over the Voice HAT microphone card."""
        try:
            result = subprocess.run(["aplay", "-L"], capture_output=True, text=True, check=False)
            for line in result.stdout.splitlines():
                if line.startswith("plughw:CARD=") and ("UAC" in line.upper() or "USB" in line.upper()):
                    device = line.strip()
                    print(f"[tts] auto-selected USB output: {device}")
                    return device
        except OSError:
            pass
        return None

    def _loop(self) -> None:
        """Keep Piper loaded for natural speech; eSpeak is an emergency fallback."""
        voice = self._load_piper_voice()
        engine = shutil.which("espeak-ng") or shutil.which("espeak")
        while True:
            text = self.jobs.get()
            if text is None:
                return
            try:
                if voice and self._speak_with_piper(voice, text):
                    continue
                if engine:
                    subprocess.run([engine, "-s", "175", "-v", "en-us", text], check=False,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            finally:
                # Do not open the mic between queued replies. Once the queue is
                # empty, SpeechRecognition needs a silence tail before listening.
                if self.jobs.empty():
                    time.sleep(1.2)
                    self.speaking.clear()

    @staticmethod
    def _load_piper_voice() -> Any | None:
        # Amy is complete and verified in the current local Piper cache.
        voice_name = os.environ.get("ROBOT_PIPER_VOICE", "en_US-amy-medium")
        cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "text-to-speech" / "piper"
        model_path = cache_root / f"{voice_name}.onnx"
        config_path = cache_root / f"{voice_name}.onnx.json"
        if not model_path.exists() or not config_path.exists():
            print(f"[tts] Piper voice not found: {voice_name}; using eSpeak fallback")
            return None
        try:
            from piper.voice import PiperVoice
            print(f"[tts] using Piper voice: {voice_name}")
            return PiperVoice.load(model_path, config_path=config_path)
        except Exception as exc:
            print(f"[tts] Piper failed to load: {exc}; using eSpeak fallback")
            return None

    def _speak_with_piper(self, voice: Any, text: str) -> bool:
        wav_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temporary:
                wav_name = temporary.name
            with wave.open(wav_name, "wb") as wav_file:
                wrote_header = False
                for chunk in voice.synthesize(text):
                    if not wrote_header:
                        wav_file.setnchannels(chunk.sample_channels)
                        wav_file.setsampwidth(chunk.sample_width)
                        wav_file.setframerate(chunk.sample_rate)
                        wrote_header = True
                    wav_file.writeframes(chunk.audio_int16_bytes)
            if not wrote_header:
                return False
            for player_name in ("aplay", "paplay", "ffplay"):
                player = shutil.which(player_name)
                if not player:
                    continue
                if player_name == "aplay":
                    command = [player, "-q"]
                    if self.audio_device:
                        command.extend(["-D", self.audio_device])
                    command.append(wav_name)
                elif player_name == "ffplay":
                    command = [player, "-nodisp", "-autoexit", "-loglevel", "quiet", wav_name]
                else:
                    command = [player, wav_name]
                if subprocess.run(command, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
                    return True
            device_note = f" device '{self.audio_device}'" if self.audio_device else " the default audio device"
            print(f"[tts] Piper created speech but could not play it through{device_note}")
            return False
        except Exception as exc:
            print(f"[tts] Piper synthesis failed: {exc}")
            return False
        finally:
            if wav_name:
                Path(wav_name).unlink(missing_ok=True)

    def close(self) -> None:
        put_latest(self.jobs, None)


class LlamaRouter:
    """Small, bounded Llama call. It is not allowed to directly control motors."""

    def __init__(self, model_path: Path | None, ollama_model: str | None) -> None:
        self.llm: Any = None
        self.ollama_model = ollama_model
        self._ollama_process: subprocess.Popen[bytes] | None = None
        self._server_lock = threading.Lock()
        if not model_path:
            if ollama_model:
                print(f"[llama] using local Ollama model: {ollama_model}")
            return
        self.ollama_model = None  # An explicit GGUF takes precedence.
        if not model_path.exists():
            print(f"[llama] model not found: {model_path}; using local fallback routing")
            return
        try:
            from llama_cpp import Llama
            self.llm = Llama(model_path=str(model_path), n_ctx=768, n_threads=3, n_batch=128, verbose=False)
            print("[llama] loaded GGUF")
        except ImportError:
            print("[llama] install llama-cpp-python to use a GGUF file directly")

    @staticmethod
    def _ollama_ready() -> bool:
        """Return whether the local Ollama HTTP server accepts requests."""
        try:
            with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=1):
                return True
        except (urllib.error.URLError, OSError):
            return False

    def ensure_server(self) -> None:
        """Start Ollama only when no existing local server is available."""
        with self._server_lock:
            if not self.ollama_model or self.llm is not None or self._ollama_ready():
                return
            if self._ollama_process and self._ollama_process.poll() is None:
                return
            executable = shutil.which("ollama")
            if not executable:
                print("[llama] Ollama executable not found; chat will be unavailable")
                return
            try:
                self._ollama_process = subprocess.Popen([executable, "serve"], stdout=subprocess.DEVNULL)
            except OSError as exc:
                print(f"[llama] could not start Ollama: {exc}")
                return
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                if self._ollama_ready():
                    print("[llama] started Ollama server")
                    return
                if self._ollama_process.poll() is not None:
                    break
                time.sleep(.2)
            print("[llama] Ollama server did not become ready; chat will retry on demand")

    def close(self) -> None:
        """Do not disturb an existing Ollama service; stop only our child process."""
        if self._ollama_process and self._ollama_process.poll() is None:
            self._ollama_process.terminate()
            try:
                self._ollama_process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._ollama_process.kill()

    def _complete(self, messages: list[dict[str, str]], temperature: float, max_tokens: int) -> str:
        if self.llm is not None:
            answer = self.llm.create_chat_completion(messages=messages, temperature=temperature, max_tokens=max_tokens)
            return answer["choices"][0]["message"]["content"].strip()
        if not self.ollama_model:
            raise RuntimeError("No Llama model is configured")
        self.ensure_server()
        body = json.dumps({"model": self.ollama_model, "messages": messages, "stream": False,
                           "options": {"temperature": temperature, "num_ctx": 768, "num_predict": max_tokens}}).encode("utf-8")
        request = urllib.request.Request("http://127.0.0.1:11434/api/chat", body,
                                         {"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                return json.loads(response.read())["message"]["content"].strip()
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
            raise RuntimeError("Ollama is unavailable; start it with `ollama serve`") from exc

    def route(self, text: str) -> dict[str, str]:
        fallback = heuristic_route(text)
        if self.llm is None and not self.ollama_model:
            return fallback
        prompt = ("Classify the robot user's request. Return ONLY valid JSON with keys intent and reply. "
                  "intent must be one of chat, vision, detail. Detail means colour, text, identity, count, "
                  "or a detailed description of the current camera image. Do not give driving instructions. "
                  f"User: {text}")
        try:
            result = json.loads(self._complete([{"role": "user", "content": prompt}], .1, 80))
            if result.get("intent") in {"chat", "vision", "detail"}:
                return {"intent": result["intent"], "reply": str(result.get("reply", ""))}
        except Exception as exc:
            print(f"[llama] routing failed: {exc}")
        return fallback

    def chat(self, text: str, history: deque[dict[str, str]]) -> str:
        messages = [{"role": "system", "content": "You are a concise helpful robot assistant. Keep replies under two sentences."}, *history, {"role": "user", "content": text}]
        try:
            return self._complete(messages, .4, 100)
        except Exception as exc:
            return f"I could not run Llama: {exc}"

    def chat_stream(self, text: str, history: deque[dict[str, str]]) -> Any:
        """Yield Ollama tokens as they arrive; GGUF remains a single response."""
        messages = [{"role": "system", "content": "You are a concise helpful robot assistant. Keep replies under two sentences."}, *history, {"role": "user", "content": text}]
        if self.llm is not None:
            yield self.chat(text, history)
            return
        if not self.ollama_model:
            yield "I could not run Llama: No Llama model is configured"
            return
        self.ensure_server()
        body = json.dumps({"model": self.ollama_model, "messages": messages, "stream": True,
                           "options": {"temperature": .4, "num_ctx": 768, "num_predict": 100}}).encode("utf-8")
        request = urllib.request.Request("http://127.0.0.1:11434/api/chat", body,
                                         {"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                for line in response:
                    event = json.loads(line)
                    chunk = event.get("message", {}).get("content", "")
                    if chunk:
                        yield str(chunk)
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
            yield f"I could not run Llama: {exc}"


def parse_motion(text: str) -> tuple[str, float | None, int | None] | None:
    lowered = text.lower().replace("-", " ").strip()
    # Do not treat a descriptive phrase such as "what is on the right?" as a
    # motor order. Directions require an imperative motion phrase or start the
    # utterance by themselves; STOP uses the same explicit rule.
    if re.match(r"^(?:(?:please|robot|car)\s+)*(?:stop|halt|freeze|brake)\b", lowered) or re.search(r"\b(?:stop|halt|freeze|brake)\s+(?:the\s+)?(?:robot|car|motors?|moving)\b", lowered):
        return "stop", None, None
    direction = re.search(r"\b(?:move|go|drive|turn|rotate|travel|roll)\s+(?:to\s+)?(forward|back(?:ward)?|reverse|left|right)\b", lowered)
    leading_direction = re.match(r"^(?:please\s+)?(forward|back(?:ward)?|reverse|left|right)\b", lowered)
    raw_command = (direction or leading_direction)
    if not raw_command:
        return None
    command = raw_command.group(1)
    if command in {"back", "backward", "reverse"}:
        command = "backward"
    duration_match = re.search(r"\b(?:for\s+)?(\d+(?:\.\d+)?)\s*(?:s|sec(?:ond)?s?)\b", lowered)
    speed_match = re.search(r"\b(?:speed|at)\s+(\d+)\b", lowered)
    return command, float(duration_match.group(1)) if duration_match else None, int(speed_match.group(1)) if speed_match else None


def heuristic_route(text: str) -> dict[str, str]:
    lowered = text.lower()
    vision = ("see", "seeing", "look", "camera", "image", "in front", "around me", "what is", "what's")
    detail = ("color", "colour", "describe", "read", "text", "wearing", "detail", "how many")
    if any(word in lowered for word in vision) or any(word in lowered for word in detail):
        return {"intent": "detail" if any(word in lowered for word in detail) else "vision", "reply": ""}
    return {"intent": "chat", "reply": ""}


class RobotAssistant:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.camera = Camera(settings.camera_size, settings.yolo_size, not settings.headless)
        self.yolo = YoloDetector(settings.yolo_model, settings.yolo_size, settings.confidence, settings.yolo_interval)
        self.speaking = threading.Event()
        self.latest_heard = LatestValue()
        self.latest_reply = LatestValue()
        self._ollama_status = "checking"
        self._ollama_status_check = 0.0
        self.speaker = Speaker(not settings.no_audio, settings.audio_device, self.speaking)
        self.router = LlamaRouter(settings.llama_model, settings.ollama_model)
        self.arduino = ArduinoAPI()
        # Capturing audio and sending it to the online recognizer are separate:
        # a slow network request must never prevent the next utterance from
        # being captured.
        self.audio_jobs: queue.Queue[sr.AudioData | None] = queue.Queue(maxsize=1)
        self.voice_jobs: queue.Queue[str | None] = queue.Queue(maxsize=2)
        self.detail_jobs: queue.Queue[tuple[str, np.ndarray] | None] = queue.Queue(maxsize=1)
        self.history: deque[dict[str, str]] = deque(maxlen=6)
        self._running = threading.Event()
        self._motion_lock = threading.Lock()
        self._motion_generation = 0
        self._moondream: Any = None
        self._listener: Callable[[bool], None] | None = None
        self._recognizer: sr.Recognizer | None = None
        self.workers = [
            threading.Thread(target=self._recognition_loop, name="recognition", daemon=True),
            threading.Thread(target=self._voice_loop, name="agent", daemon=True),
            threading.Thread(target=self._detail_loop, name="moondream", daemon=True),
        ]

    def start(self) -> None:
        # Server start must not delay the live camera preview. It is ready in
        # the background before the first general Llama conversation.
        threading.Thread(target=self.router.ensure_server, name="ollama-start", daemon=True).start()
        self.camera.start()
        self.yolo.start(self.camera)
        self.arduino.start_heartbeat()
        try:
            self.arduino.connect()
        except ArduinoAPIError as exc:
            print(f"[arduino] {exc}; reconnecting in background")
        self._running.set()
        for worker in self.workers:
            worker.start()
        if not self.settings.no_audio:
            self._start_microphone()
        self._say("Robot assistant ready.")

    def _start_microphone(self) -> None:
        recognizer = sr.Recognizer()
        # recognize_google uses this value for its HTTP request.  Without it a
        # dropped Wi-Fi connection can leave the background listener waiting
        # forever after it has captured a phrase.
        recognizer.operation_timeout = 10
        recognizer.energy_threshold = 850
        recognizer.dynamic_energy_threshold = True
        recognizer.pause_threshold = .8
        self._recognizer = recognizer
        device_index = self.settings.microphone_device
        if device_index is None:
            device_index = voice_hat_microphone_index()
        with silence_native_stderr():
            mic = sr.Microphone(device_index=device_index)
        with mic as source:
            recognizer.adjust_for_ambient_noise(source, duration=1.5)

        def callback(_: sr.Recognizer, audio: sr.AudioData) -> None:
            if self.speaking.is_set():
                return
            put_latest(self.audio_jobs, audio)

        # SpeechRecognition opens the microphone inside its background thread.
        # Keep the ALSA/JACK fallback probe quiet there, but leave all Python
        # errors and our explicit status messages visible.
        listening = threading.Event()
        listening.set()

        def listen_loop() -> None:
            try:
                with silence_native_stderr():
                    with mic as source:
                        while listening.is_set():
                            try:
                                audio = recognizer.listen(source, timeout=1, phrase_time_limit=8)
                            except sr.WaitTimeoutError:
                                continue
                            if listening.is_set():
                                callback(recognizer, audio)
            except Exception as exc:
                print(f"[speech] microphone listener stopped: {exc}")

        listener_thread = threading.Thread(target=listen_loop, name="microphone", daemon=True)
        listener_thread.start()

        def stop_listener(wait_for_stop: bool = True) -> None:
            listening.clear()
            if wait_for_stop and listener_thread is not threading.current_thread():
                listener_thread.join(timeout=2)

        self._listener = stop_listener

    def _recognition_loop(self) -> None:
        while True:
            audio = self.audio_jobs.get()
            if audio is None:
                return
            if self.speaking.is_set() or self._recognizer is None:
                continue
            try:
                text = self._recognizer.recognize_google(audio).lower()
                print(f"[heard] {text}")
                self.latest_heard.put(text)
                put_latest(self.voice_jobs, text)
            except sr.UnknownValueError:
                pass
            except sr.RequestError as exc:
                print(f"[speech] {exc}")

    def _voice_loop(self) -> None:
        while True:
            text = self.voice_jobs.get()
            if text is None:
                return
            if self.speaking.is_set():
                continue
            self.handle_text(text)

    def handle_text(self, text: str) -> None:
        motion = parse_motion(text)
        if motion:
            self._drive(*motion)
            return
        # These camera phrases are deterministic, so do not make a slow Llama
        # call before answering a time-sensitive vision request.
        fast_route = heuristic_route(text)
        if fast_route["intent"] in {"vision", "detail"}:
            self._handle_vision(text, fast_route["intent"])
            return
        route = self.router.route(text)
        if route["intent"] == "vision":
            self._handle_vision(text, "vision")
        elif route["intent"] == "detail":
            self._handle_vision(text, "detail")
        else:
            reply = ""
            speech_buffer = ""
            for chunk in self.router.chat_stream(text, self.history):
                reply += chunk
                self.latest_reply.put(reply)
                speech_buffer += chunk
                speech_buffer = self._speak_ready_chunks(speech_buffer)
            if speech_buffer.strip():
                self._say(speech_buffer.strip())
            self.history.append({"role": "user", "content": text})
            self.history.append({"role": "assistant", "content": reply})

    def _speak_ready_chunks(self, text: str) -> str:
        """Start Piper early, using natural sentence/clause boundaries first."""
        while True:
            boundary = re.search(r"[.!?;:]\s+", text)
            if boundary:
                self._say(text[:boundary.end()].strip())
                text = text[boundary.end():]
                continue
            # Ollama emits small token groups. Six words is short enough to
            # feel live but avoids the unpleasant one-word-at-a-time TTS.
            words = list(re.finditer(r"\S+", text))
            if len(words) >= 6:
                cut = words[5].end()
                self._say(text[:cut].strip())
                text = text[cut:].lstrip()
                continue
            return text

    def _say(self, text: str) -> None:
        """Publish every spoken response to the RDP status panel."""
        self.latest_reply.put(text)
        self.speaker.say(text)

    def _handle_vision(self, text: str, intent: str) -> None:
        if intent == "vision":
            self._say(self.yolo.summary())
        else:
            frame = self.camera.frame_copy()
            if frame is None:
                self._say("The camera is not ready yet.")
            else:
                self._say("Okay, let me process the image.")
                put_latest(self.detail_jobs, (text, frame))

    def _drive(self, command: str, duration: float | None, speed: int | None) -> None:
        with self._motion_lock:
            self._motion_generation += 1
            generation = self._motion_generation
            try:
                self.arduino.set_motion(command, speed)
                if command == "stop":
                    self._say("Stopping.")
                    return
                self._say(f"Moving {command}" + (f" for {duration:g} seconds." if duration else "."))
                if duration:
                    threading.Timer(duration, self._stop_if_current, args=(generation,)).start()
            except (ArduinoAPIError, ValueError) as exc:
                self._say(f"Motor command failed: {exc}")

    def _stop_if_current(self, generation: int) -> None:
        with self._motion_lock:
            if generation == self._motion_generation:
                self.arduino.set_motion("stop")
                self._say("Stopped.")

    def _detail_loop(self) -> None:
        while True:
            job = self.detail_jobs.get()
            if job is None:
                return
            question, bgr = job
            try:
                if self._moondream is None:
                    import moondream as md
                    self._moondream = md.vl(model=str(self.settings.moondream_model))
                image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                answer = self._moondream.query(image, question)["answer"]
                self._say(f"I see {answer}")
            except Exception as exc:
                self._say(f"I could not process the detailed image: {exc}")

    @staticmethod
    def _wrap_status(text: str, width: int, font_scale: float = .55) -> list[str]:
        """Wrap status text by rendered width, not an arbitrary character count."""
        words = (text or "—").split()
        lines: list[str] = []
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if current and cv2.getTextSize(candidate, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)[0][0] > width:
                lines.append(current)
                current = word
            else:
                current = candidate
        if current:
            lines.append(current)
        return lines

    def _dashboard_frame(self, frame: np.ndarray) -> np.ndarray:
        """Append connection and conversation status for the RDP OpenCV view."""
        now = time.monotonic()
        if now - self._ollama_status_check > 2:
            self._ollama_status_check = now
            if self.router.llm is not None:
                self._ollama_status = "DIRECT GGUF READY"
            elif not self.router.ollama_model:
                self._ollama_status = "DISABLED"
            else:
                self._ollama_status = "RUNNING" if self.router._ollama_ready() else "OFFLINE / STARTING"
        panel_height = 210
        panel = np.full((panel_height, frame.shape[1], 3), (28, 28, 28), dtype=np.uint8)
        port = getattr(self.arduino.serial_port, "port", "")
        arduino_status = f"Arduino: {'CONNECTED' if self.arduino.connected else 'RECONNECTING'}"
        if port:
            arduino_status += f"  ({port})"
        ollama_status = f"Ollama: {self._ollama_status}"
        cv2.putText(panel, arduino_status, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, .6,
                    (70, 220, 70) if self.arduino.connected else (50, 80, 255), 2)
        cv2.putText(panel, ollama_status, (16, 58), cv2.FONT_HERSHEY_SIMPLEX, .6,
                    (70, 220, 70) if self._ollama_status in {"RUNNING", "DIRECT GGUF READY"} else (50, 180, 255), 2)
        y = 88
        for label, value, colour in (
            ("Heard", self.latest_heard.get(), (255, 220, 80)),
            ("Output", self.latest_reply.get(), (230, 230, 230)),
        ):
            lines = self._wrap_status(f"{label}: {value or '—'}", panel.shape[1] - 32)
            for line in lines[:3]:
                cv2.putText(panel, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX, .55, colour, 1, cv2.LINE_AA)
                y += 21
            if y > panel_height - 10:
                break
        return np.vstack((frame, panel))

    def display_loop(self) -> None:
        if self.settings.headless or self.camera.preview_started:
            while self._running.is_set():
                time.sleep(.25)
            return
        # DRM is not available on a desktop/X11 session and may be unavailable
        # over some remote displays.  In that case the camera remains live and
        # OpenCV is the intended preview fallback.
        window_name = "Robot assistant (press q to quit)"
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            # Some Qt-backed OpenCV builds abort the entire process instead of
            # raising cv2.error when no window server exists. Avoid calling the
            # GUI API at all in a plain SSH/serial session.
            print("[camera] no desktop display is available; continuing headless")
            while self._running.is_set():
                time.sleep(.25)
            return
        try:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, self.settings.camera_size[0], self.settings.camera_size[1] + 210)
        except cv2.error as exc:
            print(f"[camera] OpenCV preview unavailable ({exc}); continuing headless")
            while self._running.is_set():
                time.sleep(.25)
            return
        print("[camera] using OpenCV preview; press q to quit")
        while self._running.is_set():
            frame = self.camera.frame_copy()
            if frame is not None:
                cv2.imshow(window_name, self._dashboard_frame(self.yolo.annotate(frame)))
            # waitKey services the window event loop; without it an OpenCV
            # window can appear frozen even though capture is still running.
            if cv2.waitKey(1) & 0xFF == ord("q"):
                self._running.clear()
                break
            time.sleep(.001)
        cv2.destroyWindow(window_name)

    def close(self) -> None:
        self._running.clear()
        if self._listener:
            self._listener(False)
        put_latest(self.audio_jobs, None)
        put_latest(self.voice_jobs, None)
        put_latest(self.detail_jobs, None)
        try:
            self.arduino.set_motion("stop")
        except Exception:
            pass
        self.arduino.close()
        self.yolo.close()
        self.camera.close()
        self.speaker.close()
        self.router.close()


def arguments() -> Settings:
    parser = argparse.ArgumentParser(description="Unified Pi 5 robot voice, drive and vision assistant")
    parser.add_argument("--llama-model", type=Path, help="Optional direct GGUF path; overrides Ollama")
    parser.add_argument("--ollama-model", default="llama3.2:1b", help="Local Ollama model (default: llama3.2:1b)")
    parser.add_argument("--no-ollama", action="store_true", help="Disable Ollama")
    parser.add_argument("--yolo-model", type=Path, default=PROJECT_ROOT / "yolo11n.onnx")
    parser.add_argument("--moondream-model", type=Path, default=PROJECT_ROOT / "moondream-0_5b-int8.mf")
    parser.add_argument("--headless", action="store_true", help="Do not open the OpenCV preview window")
    parser.add_argument("--no-audio", action="store_true", help="Disable microphone and spoken output (useful for testing)")
    parser.add_argument("--audio-device", help="ALSA output device, e.g. plughw:0,0; also accepts ROBOT_AUDIO_DEVICE")
    parser.add_argument("--microphone-device", type=int, help="PyAudio input device index; defaults to auto-detected Google Voice HAT")
    parser.add_argument("--yolo-interval", type=float, default=.35, help="Seconds between YOLO inference attempts")
    args = parser.parse_args()
    ollama_model = None if args.no_ollama or args.llama_model else args.ollama_model
    return Settings(args.yolo_model, args.moondream_model, args.llama_model, ollama_model,
                    yolo_interval=max(.1, args.yolo_interval), headless=args.headless, no_audio=args.no_audio,
                    audio_device=args.audio_device, microphone_device=args.microphone_device)


def main() -> int:
    robot = RobotAssistant(arguments())
    try:
        robot.start()
        robot.display_loop()
    except KeyboardInterrupt:
        pass
    finally:
        robot.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
