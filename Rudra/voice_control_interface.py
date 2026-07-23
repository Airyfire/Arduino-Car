#!/usr/bin/env python3
"""Voice-controlled robot interface with live YOLO detection overlay.

Ties together the existing project modules into a single main loop:
  - STT  (speech_recognition background listener)
  - TTS  (integrated_app/text_to_speech.speak_text)
  - YOLO (integrated_app/yolo.load_onnx_model / detect_frame)
  - Motion commands (command.parse_voice_motion / apply_motion, arduinoAPI)

Run from the project root:
    python3 voice_control_interface.py

Press ESC in the camera window or Ctrl-C in the terminal to exit.

CHANGES FROM PREVIOUS VERSION (speed + accuracy):
  - Command matching switched from substring checks to compiled, word-
    boundary regexes so "back" no longer accidentally fires on words that
    merely contain it, and matches are checked most-specific-first.
  - All speech now goes through a single dedicated TTS thread/queue instead
    of the general priority-task workers, so replies never overlap or garble
    each other, and speaking never blocks command dispatch.
  - Detections are smoothed over a short rolling window (majority vote per
    label) before being spoken or drawn, cutting down on flicker/false
    positives from single-frame noise.
  - Low-confidence detections are filtered out before they ever reach the
    description logic or the overlay.
  - Removed the "Let me take a look" filler line before /describe replies —
    it added a full TTS phrase of latency before the actual answer.
  - Recognizer tuned for faster end-of-utterance detection (shorter
    pause_threshold / non_speaking_duration) and a phrase_time_limit so a
    single utterance can't stall the listener.
  - YOLO now runs on a resized copy of the frame (faster inference) while
    the overlay is still drawn at full display resolution.
  - Simple repeat-command debounce so a held-over word from the same
    utterance can't double-trigger motion.
"""

from __future__ import annotations

import os
import re
import sys
import threading
import time
import queue
import itertools
from collections import Counter, deque
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import speech_recognition as sr
import random

# ---------------------------------------------------------------------------
# Ensure the integrated_app package is importable from the project root.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent   # .../project
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "integrated_app"))

from integrated_app.text_to_speech import speak_text          # TTS helper
from integrated_app.yolo import load_onnx_model, detect_frame # YOLO helper
from command import parse_voice_motion, apply_motion, arduino_api  # motion parser & shared hardware link
from arduinoAPI import ArduinoAPIError             # hardware link exceptions


# ========================== CONFIGURATION ==================================
MODEL_FILENAME       = "yolo11n.onnx"
CAMERA_SIZE          = (640, 480)
YOLO_INFER_SIZE      = (320, 240)   # smaller frame for inference -> faster YOLO
MIC_CALIBRATE_SEC    = 2.0
TTS_RATE             = 160           # words-per-minute for espeak / piper
WINDOW_TITLE         = "Voice-Controlled Robot — YOLO Detection"
DETECTION_CONF_MIN   = 0.45          # ignore detections below this confidence
DETECTION_SMOOTH_N   = 4             # frames of history for majority-vote smoothing
YOLO_INTERVAL_SEC    = 0.15          # ~6-7 FPS inference cap
COMMAND_DEBOUNCE_SEC = 1.0           # ignore an identical command fired again this fast
# ===========================================================================


# ========================== SHARED STATE ===================================
_detections_lock   = threading.Lock()
_latest_detections: list[dict] = []          # smoothed, confidence-filtered
_detection_history: deque = deque(maxlen=DETECTION_SMOOTH_N)

_shutdown_event = threading.Event()

_task_queue = queue.PriorityQueue()
_task_counter = itertools.count()

# Dedicated single-worker queues so STT, TTS, and motion tasks do not block one another.
_stt_queue: "queue.Queue[tuple[sr.Recognizer, sr.AudioData]]" = queue.Queue()
_tts_queue: "queue.Queue[str]" = queue.Queue()

_last_command_key: str | None = None
_last_command_time: float = 0.0
_command_lock = threading.Lock()


def submit_task(priority: int, func, *args):
    """Submit a task to the general priority queue. Lower number = higher priority."""
    _task_queue.put((priority, next(_task_counter), func, args))


def say(text: str) -> None:
    """Queue text for the dedicated TTS thread (never overlaps with other speech)."""
    _tts_queue.put(text)


def _worker_loop():
    """General worker thread loop to process non-speech tasks by priority."""
    while not _shutdown_event.is_set() or not _task_queue.empty():
        try:
            priority, task_id, func, args = _task_queue.get(timeout=0.1)
        except queue.Empty:
            if _shutdown_event.is_set():
                break
            continue

        try:
            func(*args)
        except Exception as e:
            print(f"[Worker] Task error: {e}")
        finally:
            _task_queue.task_done()


def _tts_worker_loop():
    """Single-threaded TTS consumer -- guarantees speech never overlaps."""
    while not _shutdown_event.is_set() or not _tts_queue.empty():
        try:
            text = _tts_queue.get(timeout=0.1)
        except queue.Empty:
            if _shutdown_event.is_set():
                break
            continue
        try:
            speak_text(text, rate=TTS_RATE)
        except Exception as e:
            print(f"[TTS] Error: {e}")
        finally:
            _tts_queue.task_done()


def _process_audio(recognizer: sr.Recognizer, audio: sr.AudioData) -> None:
    """Process audio in a worker thread so the callback stays responsive."""
    if _shutdown_event.is_set():
        return
    try:
        text = recognizer.recognize_google(audio).lower()
    except sr.RequestError:
        try:
            text = recognizer.recognize_sphinx(audio).lower()
        except Exception:
            print("[STT] Recognition failed (offline and no Sphinx).")
            return
    except sr.UnknownValueError:
        return  # silence / unintelligible -- skip quietly

    print(f"[STT] Heard: '{text}'")
    for pattern, handler in VOICE_COMMANDS:
        if pattern.search(text):
            try:
                handler(text)
            except Exception as exc:
                print(f"[CMD] Error executing command: {exc}")
            return

    print(f"[STT] Unrecognised command: '{text}'")


def _stt_worker_loop() -> None:
    """Worker thread for speech recognition tasks."""
    while not _shutdown_event.is_set() or not _stt_queue.empty():
        try:
            recognizer, audio = _stt_queue.get(timeout=0.1)
        except queue.Empty:
            if _shutdown_event.is_set():
                break
            continue
        try:
            _process_audio(recognizer, audio)
        finally:
            _stt_queue.task_done()
# ===========================================================================


# ========================== HELPERS ========================================
@contextmanager
def _suppress_stderr():
    """Temporarily silence C-level library noise (ALSA / PortAudio)."""
    devnull = os.open(os.devnull, os.O_WRONLY)
    saved   = os.dup(2)
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(devnull)
        os.close(saved)


def _smooth_detections(raw_detections: list[dict]) -> list[dict]:
    """Filter low-confidence noise and stabilize detections across a short window."""
    filtered = [d for d in raw_detections if d["confidence"] >= DETECTION_CONF_MIN]
    _detection_history.append(filtered)

    clusters: list[dict] = []
    for frame_dets in _detection_history:
        for det in frame_dets:
            label = det["label"]
            x1, y1, x2, y2 = det["box"]
            center = ((x1 + x2) / 2, (y1 + y2) / 2)
            size = max(x2 - x1, y2 - y1)
            matched = False

            for cluster in clusters:
                if cluster["label"] != label:
                    continue
                dx = center[0] - cluster["center"][0]
                dy = center[1] - cluster["center"][1]
                dist = (dx * dx + dy * dy) ** 0.5
                if dist <= max(20.0, 0.25 * size):
                    cluster["count"] += 1
                    if det["confidence"] > cluster["best"]["confidence"]:
                        cluster["best"] = det
                    cluster["center"] = (
                        (cluster["center"][0] * (cluster["count"] - 1) + center[0]) / cluster["count"],
                        (cluster["center"][1] * (cluster["count"] - 1) + center[1]) / cluster["count"],
                    )
                    matched = True
                    break

            if not matched:
                clusters.append({
                    "label": label,
                    "center": center,
                    "best": det,
                    "count": 1,
                })

    min_frames = max(1, len(_detection_history) // 2)
    return [cluster["best"] for cluster in clusters if cluster["count"] >= min_frames]


def _describe_scene(detections: list[dict]) -> str:
    """Build a short natural-language summary of current YOLO detections."""
    if not detections:
        return random.choice([
            "I don't see anything notable right now.",
            "It looks pretty empty from my perspective.",
            "I'm not picking up any objects at the moment.",
        ])

    ranked = sorted(detections, key=lambda d: d["confidence"], reverse=True)[:5]
    parts = [f"a {det['label']} at {int(det['confidence'] * 100)} percent confidence" for det in ranked]

    objects_str = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + ", and " + parts[-1]

    phrases = [
        f"Right now, I can see {objects_str}.",
        f"I'm looking at {objects_str}.",
        f"It looks like there is {objects_str} in front of me.",
    ]
    return random.choice(phrases)


def _load_camera():
    """Try Picamera2 first (Raspberry Pi), then fall back to OpenCV."""
    try:
        from picamera2 import Picamera2
        cam = Picamera2()
        cfg = cam.create_preview_configuration(
            main={"size": CAMERA_SIZE, "format": "RGB888"},
        )
        cam.configure(cfg)
        cam.start()
        time.sleep(1.5)
        return cam, "picamera2"
    except (ImportError, RuntimeError):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError("No camera found (tried Picamera2 and OpenCV).")
        return cap, "opencv"


def _grab_frame(camera, cam_type: str) -> np.ndarray:
    if cam_type == "picamera2":
        return camera.capture_array()
    ok, frame = camera.read()
    if not ok:
        raise RuntimeError("Failed to read frame from camera.")
    return frame
# ===========================================================================


# ======================== VOICE COMMAND MAP ================================
# Each entry maps a compiled regex (word-boundary, so "back" won't match
# inside an unrelated word) to a handler function receiving the transcribed
# text. Entries are checked in order -- most specific first -- and the
# first match wins.
#
# To add a new voice command later, add an entry to VOICE_COMMANDS below.
# ---------------------------------------------------------------------------

def _debounced(key: str) -> bool:
    """Return True if this command key should run, False if it's a repeat
    of the same command inside COMMAND_DEBOUNCE_SEC (guards against a
    single utterance re-triggering itself)."""
    global _last_command_key, _last_command_time
    now = time.time()
    with _command_lock:
        if key == _last_command_key and (now - _last_command_time) < COMMAND_DEBOUNCE_SEC:
            return False
        _last_command_key = key
        _last_command_time = now
        return True


def _handle_describe(text: str) -> None:
    """Speak a summary of what the camera currently sees."""
    if not _debounced("describe"):
        return
    with _detections_lock:
        scene = _describe_scene(list(_latest_detections))
    print(f"[TTS] {scene}")
    say(scene)


def _handle_motion(text: str) -> None:
    """Parse a motion phrase and relay it to the Arduino."""
    parsed = parse_voice_motion(text)
    if parsed is None:
        say("Sorry, I didn't understand the motion command.")
        return
    command, duration, speed = parsed

    if not _debounced(f"motion:{command}:{duration}"):
        return

    if duration:
        response = f"Moving {command} for {duration} seconds."
    else:
        response = "Stopping." if command == "stop" else f"Moving {command}."
    print(f"[TTS] {response}")

    # Motion itself stays on the high-priority general queue so it's applied
    # immediately; speech goes through the dedicated TTS queue so it never
    # competes with (or blocks) another motion command.
    submit_task(1, apply_motion, command, duration, speed)
    say(response)


def _handle_say(text: str) -> None:
    """Echo arbitrary text through TTS (e.g. 'say hello world')."""
    match = re.search(r"\b(?:say|speak)\b\s*(.*)", text)
    payload = match.group(1).strip() if match and match.group(1).strip() else text
    say(payload)


# ---- Trigger pattern -> handler mapping ----------------------------------
# Word-boundary regexes avoid false hits (e.g. "back" no longer matches
# inside "backpack"). Listed most-specific-first so "say" / "describe"
# style commands aren't swallowed by the broader motion patterns.
# >>>  ADD NEW VOICE COMMANDS HERE  <<<
VOICE_COMMANDS: list[tuple[re.Pattern, callable]] = [
    # Scene description
    (re.compile(r"\b(describe|what do you see|look around|what's there)\b"),
     _handle_describe),

    # TTS echo
    (re.compile(r"\b(say|speak)\b"),
     _handle_say),

    # Motion / navigation (keep last -- broadest keyword set)
    (re.compile(r"\b(forward|move|backward|back|left|right|stop)\b"),
     _handle_motion),

    # >>>  Plug additional commands above this line  <<<
]
# ===========================================================================


# ======================== STT CALLBACK =====================================
def _build_audio_callback(recognizer: sr.Recognizer):
    """Return the callback invoked by the background listener thread."""

    def _on_audio(_recognizer: sr.Recognizer, audio: sr.AudioData) -> None:
        if _shutdown_event.is_set():
            return
        _stt_queue.put((recognizer, audio))

    return _on_audio
# ===========================================================================


# =================== CAMERA + DETECTION THREAD =============================
def _camera_loop(camera, cam_type: str, session, input_name: str) -> None:
    """Capture frames, run YOLO, draw overlays, and display in a window.

    Runs in its own thread so the main thread stays responsive and the STT
    background listener is never starved of CPU time.
    """
    last_yolo_time = 0.0

    while not _shutdown_event.is_set():
        try:
            frame = _grab_frame(camera, cam_type)
        except RuntimeError as exc:
            print(f"[CAM] {exc}")
            break

        display_frame = frame.copy() if cam_type == "opencv" else frame

        current_time = time.time()
        if current_time - last_yolo_time >= YOLO_INTERVAL_SEC:
            # Run inference on a smaller resized copy for speed; overlay
            # coordinates are scaled back up to the full display resolution.
            small = cv2.resize(frame, YOLO_INFER_SIZE)
            rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB) if cam_type == "opencv" else small

            raw_detections = detect_frame(session, input_name, rgb_small)

            scale_x = display_frame.shape[1] / YOLO_INFER_SIZE[0]
            scale_y = display_frame.shape[0] / YOLO_INFER_SIZE[1]
            for det in raw_detections:
                x1, y1, x2, y2 = det["box"]
                det["box"] = (
                    int(x1 * scale_x), int(y1 * scale_y),
                    int(x2 * scale_x), int(y2 * scale_y),
                )

            smoothed = _smooth_detections(raw_detections)
            with _detections_lock:
                _latest_detections[:] = smoothed

            last_yolo_time = current_time

        with _detections_lock:
            current_dets = list(_latest_detections)

        for det in current_dets:
            x1, y1, x2, y2 = det["box"]
            label = f"{det['label']} {det['confidence']:.2f}"
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(display_frame, label,
                        (x1, max(20, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow(WINDOW_TITLE, display_frame)

        if cv2.waitKey(1) & 0xFF == 27:
            _shutdown_event.set()
            break

        time.sleep(0.005)

    cv2.destroyAllWindows()
# ===========================================================================


# ============================== MAIN =======================================
def main() -> int:
    model_path = PROJECT_ROOT / MODEL_FILENAME
    if not model_path.exists():
        print(f"YOLO model not found at {model_path}")
        return 1

    print(f"Loading YOLO model from {model_path} …")
    session, input_name = load_onnx_model(str(model_path))

    arduino_api.start_heartbeat()
    try:
        arduino_api.connect()
        print("Arduino connected.")
    except ArduinoAPIError as exc:
        print(f"[Arduino] {exc}  — heartbeat will keep retrying.")

    try:
        camera, cam_type = _load_camera()
    except RuntimeError as exc:
        print(f"Camera error: {exc}")
        return 1
    print(f"Camera ready ({cam_type}).")

    # ---- Microphone / STT --------------------------------------------------
    # Shorter pause/non-speaking thresholds cut end-of-utterance latency;
    # phrase_time_limit stops a single utterance from stalling recognition.
    recognizer = sr.Recognizer()
    recognizer.energy_threshold                  = 850
    recognizer.dynamic_energy_threshold          = True
    recognizer.dynamic_energy_adjustment_damping = 0.15
    recognizer.dynamic_energy_ratio              = 1.5
    recognizer.pause_threshold                   = 0.5
    recognizer.non_speaking_duration             = 0.3

    stop_listening = None
    try:
        print("Initialising microphone …")
        with _suppress_stderr():
            mic = sr.Microphone()

        print("Calibrating ambient noise …")
        with mic as source:
            recognizer.adjust_for_ambient_noise(source, duration=MIC_CALIBRATE_SEC)

        stop_listening = recognizer.listen_in_background(
            mic, _build_audio_callback(recognizer), phrase_time_limit=6,
        )
        print(f"STT listener active (baseline energy {int(recognizer.energy_threshold)}).")
    except Exception as exc:
        print(f"[STT] Microphone init failed: {exc}  — running without voice.")

    cam_thread = threading.Thread(
        target=_camera_loop,
        args=(camera, cam_type, session, input_name),
        daemon=True,
    )
    cam_thread.start()

    NUM_WORKERS = 3
    worker_threads = []
    for _ in range(NUM_WORKERS):
        t = threading.Thread(target=_worker_loop, daemon=True)
        t.start()
        worker_threads.append(t)

    tts_thread = threading.Thread(target=_tts_worker_loop, daemon=True)
    tts_thread.start()

    stt_thread = threading.Thread(target=_stt_worker_loop, daemon=True)
    stt_thread.start()

    print("=" * 60)
    print("  Voice-Controlled Robot Interface")
    print("  Say: 'forward', 'left 3 seconds', 'stop', 'describe' …")
    print("  Press ESC in the camera window or Ctrl-C to quit.")
    print("=" * 60)

    try:
        while not _shutdown_event.is_set():
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\nCtrl-C received — shutting down …")
        _shutdown_event.set()

    if stop_listening:
        stop_listening(wait_for_stop=False)

    _shutdown_event.set()
    _stt_queue.join()
    _task_queue.join()
    _tts_queue.join()

    cam_thread.join(timeout=3.0)
    for t in worker_threads:
        t.join(timeout=3.0)
    stt_thread.join(timeout=3.0)
    tts_thread.join(timeout=3.0)

    if cam_type == "picamera2":
        camera.stop()
    else:
        camera.release()

    try:
        arduino_api.set_motion("stop")
    except Exception:
        pass
    arduino_api.close()

    print("Terminated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())