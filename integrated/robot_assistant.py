#!/usr/bin/env python3
"""Fast YOLO preview with a grounded local-assistant "what do you see?" action.

Controls
--------
v  Print a spoken answer based on the objects currently detected by YOLO.
d  Print the raw YOLO scene summary without asking Ollama.
q  Quit.

YOLO owns visual facts such as counts.  Llama 3.2 1B is text-only and may
silently change a count when paraphrasing, so it is deliberately not allowed
to generate the final vision answer.  It can still be used for later general
conversation once the factual vision reply has been handled.
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import queue
import os
import shutil
import subprocess
import threading
import time
import tempfile
import sys
import urllib.error
import urllib.request
import wave
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import inflect
from libcamera import controls
from picamera2 import Picamera2
import speech_recognition as sr
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from arduinoAPI import ArduinoAPI, ArduinoAPIError  # noqa: E402

ROBOT_IDENTITY = (
    "You are an interactive robotic car running on a Raspberry Pi. "
    "You were built by the team Rudra, Cormac, John, Oliver, and Akhil at the "
    "UMass Amherst Summer Engineering Institute. "
)


@dataclass(frozen=True)
class Scene:
    """A compact, immutable snapshot of the latest YOLO result."""

    counts: dict[str, int]
    captured_at: float
    _inflector = inflect.engine()

    @staticmethod
    def _object_phrase(name: str, count: int) -> str:
        """Format a YOLO class name for speech; counts always come from YOLO."""
        if count == 1:
            return f"1 {name}"
        # inflect handles English singular/plural grammar (person -> people,
        # mouse -> mice, etc.). It does not decide or alter the YOLO count.
        plural = Scene._inflector.plural_noun(name, count) or name
        return f"{count} {plural}"

    def summary(self) -> str:
        if not self.counts:
            return "YOLO currently detects no known objects."
        objects = ", ".join(
            self._object_phrase(name, count)
            for name, count in sorted(self.counts.items())
        )
        return f"YOLO currently detects: {objects}."

    def spoken_summary(self) -> str:
        """A dependable answer when the text model is unavailable or unhelpful."""
        if not self.counts:
            return "I cannot identify a known object right now."
        objects = [
            self._object_phrase(name, count)
            for name, count in sorted(self.counts.items())
        ]
        if len(objects) == 1:
            object_text = objects[0]
        elif len(objects) == 2:
            object_text = " and ".join(objects)
        else:
            object_text = ", ".join(objects[:-1]) + ", and " + objects[-1]
        return f"I think I can see {object_text}."


def scene_from_result(result) -> Scene:
    """Convert Ultralytics boxes into counts; this is the factual vision data."""
    labels = (result.names[int(class_id)] for class_id in result.boxes.cls.tolist())
    return Scene(dict(Counter(labels)), time.monotonic())


class SceneMemory:
    """Keep a few recent detections and use their median count to reduce flicker."""

    def __init__(self, max_age_seconds: float = 1.0) -> None:
        self.max_age_seconds = max_age_seconds
        self._scenes: deque[Scene] = deque()
        self._lock = threading.Lock()

    def update(self, scene: Scene) -> None:
        with self._lock:
            self._scenes.append(scene)
            self._remove_old(scene.captured_at)

    def current(self) -> Scene:
        with self._lock:
            now = time.monotonic()
            self._remove_old(now)
            if not self._scenes:
                return Scene({}, now)
            labels = set().union(*(scene.counts for scene in self._scenes))
            # Median is robust if a box briefly appears or disappears on one frame.
            counts = {
                label: sorted(scene.counts.get(label, 0) for scene in self._scenes)[len(self._scenes) // 2]
                for label in labels
            }
            return Scene({label: count for label, count in counts.items() if count}, now)

    def _remove_old(self, now: float) -> None:
        while self._scenes and now - self._scenes[0].captured_at > self.max_age_seconds:
            self._scenes.popleft()


class VisionResponder:
    """Produce exact answers from current YOLO results, never from Llama text."""

    def __init__(self, memory: SceneMemory) -> None:
        self.memory = memory

    def summary(self) -> str:
        return self.memory.current().spoken_summary()

    def count(self, object_name: str) -> str:
        scene = self.memory.current()
        count = scene.counts.get(object_name, 0)
        if count == 0:
            return f"I cannot see any {Scene._object_phrase(object_name, 2).split(' ', 1)[1]} right now."
        return f"I can see {Scene._object_phrase(object_name, count)} right now."


class AmySpeaker:
    """A non-blocking local Piper TTS worker using the installed Amy voice."""

    def __init__(self) -> None:
        cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        self.model_path = cache_root / "text-to-speech" / "piper" / "en_US-amy-medium.onnx"
        self.config_path = self.model_path.with_suffix(".onnx.json")
        self.audio_device = os.environ.get("ROBOT_AUDIO_DEVICE") or self._detect_usb_speaker()
        # A short response may have two sentences; preserve them while Amy is
        # already speaking the first sentence.
        self.jobs: queue.Queue[str | None] = queue.Queue(maxsize=4)
        self.speaking = threading.Event()
        self._speech_lock = threading.Lock()
        self._speech_started = 0.0
        self._mute_until = 0.0
        self.thread = threading.Thread(target=self._run, name="amy-tts", daemon=True)
        self.thread.start()

    @staticmethod
    def _detect_usb_speaker() -> str | None:
        """Choose USB audio by its stable ALSA card name, never its card number."""
        cards_file = Path("/proc/asound/cards")
        try:
            cards = cards_file.read_text()
        except OSError:
            return None
        # The card number may change after a reboot; this name is stable.
        if "UACDemoV10" in cards:
            device = "plughw:CARD=UACDemoV10,DEV=0"
            print(f"[tts] auto-selected USB speaker: {device}")
            return device
        return None

    def say(self, text: str) -> None:
        """Keep only the newest reply, so TTS never creates a stale backlog."""
        try:
            self.jobs.put_nowait(text)
        except queue.Full:
            try:
                self.jobs.get_nowait()
            except queue.Empty:
                pass
            self.jobs.put_nowait(text)

    def close(self) -> None:
        self.say_stop()
        self.thread.join(timeout=1)

    def say_stop(self) -> None:
        try:
            self.jobs.put_nowait(None)
        except queue.Full:
            try:
                self.jobs.get_nowait()
            except queue.Empty:
                pass
            self.jobs.put_nowait(None)

    def should_ignore_microphone_audio(self, audio: sr.AudioData) -> bool:
        """Reject phrases recorded during (or just after) this robot's speech."""
        duration = len(audio.frame_data) / (audio.sample_rate * audio.sample_width)
        # SpeechRecognition calls us after the phrase has been recorded; allow
        # for its silence tail when estimating the beginning of that phrase.
        phrase_started = time.monotonic() - duration - 0.8
        with self._speech_lock:
            return self.speaking.is_set() or phrase_started <= self._mute_until

    def _run(self) -> None:
        if not self.model_path.exists() or not self.config_path.exists():
            print(f"[tts] Amy voice files not found at {self.model_path}")
            return
        try:
            from piper.voice import PiperVoice
            voice = PiperVoice.load(self.model_path, config_path=self.config_path)
            print("[tts] Amy voice ready")
        except Exception as exc:
            print(f"[tts] Could not load Amy voice: {exc}")
            return
        while (text := self.jobs.get()) is not None:
            self.speaking.set()
            with self._speech_lock:
                self._speech_started = time.monotonic()
            try:
                self._speak(voice, text)
            finally:
                # Keep the mic muted until a complete phrase cannot contain
                # Amy's playback. This prevents TTS-to-STT feedback loops.
                with self._speech_lock:
                    self._mute_until = time.monotonic() + 1.8
                time.sleep(1.8)
                self.speaking.clear()

    def _speak(self, voice, text: str) -> None:
        wav_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temporary:
                wav_path = Path(temporary.name)
            with wave.open(str(wav_path), "wb") as wav_file:
                wrote_header = False
                for chunk in voice.synthesize(text):
                    if not wrote_header:
                        wav_file.setnchannels(chunk.sample_channels)
                        wav_file.setsampwidth(chunk.sample_width)
                        wav_file.setframerate(chunk.sample_rate)
                        wrote_header = True
                    wav_file.writeframes(chunk.audio_int16_bytes)
            if not wrote_header:
                return
            player = shutil.which("aplay")
            if not player:
                print("[tts] aplay is not installed")
                return
            command = [player, "-q"]
            if self.audio_device:
                command.extend(["-D", self.audio_device])
            result = subprocess.run(command + [str(wav_path)], check=False, capture_output=True, text=True)
            if result.returncode:
                detail = result.stderr.strip() or "unknown ALSA playback error"
                print(f"[tts] Amy audio playback failed: {detail}")
        except Exception as exc:
            print(f"[tts] Amy speech failed: {exc}")
        finally:
            if wav_path:
                wav_path.unlink(missing_ok=True)


class OllamaClient:
    """Small local client for classification and ordinary conversation."""

    def __init__(self, model: str = "llama3.2:1b") -> None:
        self.model = model
        self._server_process: subprocess.Popen | None = None
        self._server_lock = threading.Lock()

    @staticmethod
    def _ready() -> bool:
        try:
            with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=1):
                return True
        except (urllib.error.URLError, OSError):
            return False

    def ensure_server(self) -> None:
        """Use an existing Ollama service, or start one only when it is absent."""
        with self._server_lock:
            if self._ready():
                return
            if self._server_process and self._server_process.poll() is None:
                return
            executable = shutil.which("ollama")
            if not executable:
                raise RuntimeError("the `ollama` executable was not found")
            try:
                self._server_process = subprocess.Popen([executable, "serve"], stdout=subprocess.DEVNULL,
                                                        stderr=subprocess.DEVNULL)
            except OSError as exc:
                raise RuntimeError(f"could not start Ollama: {exc}") from exc
            deadline = time.monotonic() + 12
            while time.monotonic() < deadline:
                if self._ready():
                    print("[ollama] local server ready")
                    return
                if self._server_process.poll() is not None:
                    break
                time.sleep(0.2)
            raise RuntimeError("Ollama server did not become ready")

    def complete(self, messages: list[dict[str, str]], max_tokens: int = 80) -> str:
        self.ensure_server()
        body = json.dumps({"model": self.model, "stream": False, "messages": messages,
                           "options": {"temperature": 0, "num_predict": max_tokens, "num_ctx": 768}}).encode()
        request = urllib.request.Request("http://127.0.0.1:11434/api/chat", body,
                                         {"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=35) as response:
                return json.loads(response.read())["message"]["content"].strip()
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
            raise RuntimeError("Ollama is unavailable. Start it with `ollama serve`.") from exc

    def stream(self, messages: list[dict[str, str]], max_tokens: int = 80):
        """Yield tokens as Ollama produces them, rather than waiting for its full reply."""
        self.ensure_server()
        body = json.dumps({"model": self.model, "stream": True, "messages": messages,
                           "options": {"temperature": 0, "num_predict": max_tokens, "num_ctx": 768}}).encode()
        request = urllib.request.Request("http://127.0.0.1:11434/api/chat", body,
                                         {"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                for line in response:
                    event = json.loads(line)
                    token = event.get("message", {}).get("content", "")
                    if token:
                        yield str(token)
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
            raise RuntimeError("Ollama streaming failed. Check `ollama serve`.") from exc


class IntentRouter:
    """Classify flexible speech while accepting movement only from local rules."""

    def __init__(self, ollama: OllamaClient, object_names: set[str]) -> None:
        self.ollama = ollama
        self.object_names = object_names

    def route(self, text: str) -> dict[str, str]:
        normalized = text.lower().strip()
        motion = self._explicit_motion(normalized)
        if motion:
            return {"intent": "motion", "object": motion}
        direct = self._direct_intent(normalized)
        if direct:
            return direct
        # Ordinary conversation does not need an intent-classification pass.
        # This prevents prompts such as "where are you?" from failing before
        # they reach the chat handler.
        if not any(word in normalized for word in ("see", "look", "camera", "front", "around", "many", "count")):
            return {"intent": "chat", "object": "any"}
        try:
            answer = self.ollama.complete([{"role": "user", "content": self._router_prompt(normalized)}], 48)
            parsed = json.loads(answer)
            intent = parsed.get("intent")
            object_name = str(parsed.get("object", "any")).lower()
            if intent == "vision_count" and object_name in self.object_names:
                return {"intent": intent, "object": object_name}
            if intent in {"vision_summary", "time", "date", "chat"}:
                return {"intent": intent, "object": "any"}
        except (RuntimeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            print(f"[router] Llama classification unavailable: {exc}")
        # A safe fallback for unfamiliar vision wording; unknown requests become chat.
        if any(word in normalized for word in ("see", "look", "camera", "front", "around")):
            return {"intent": "vision_summary", "object": "any"}
        return {"intent": "chat", "object": "any"}

    def _direct_intent(self, text: str) -> dict[str, str] | None:
        if re.search(r"\b(?:time|clock)\b", text):
            return {"intent": "time", "object": "any"}
        if re.search(r"\b(?:date|day|today)\b", text):
            return {"intent": "date", "object": "any"}
        if re.search(r"\b(?:what|can|do).{0,30}\b(?:see|look|front|camera|around)\b", text):
            return {"intent": "vision_summary", "object": "any"}
        count_match = re.search(r"\b(?:how many|count)\s+(.+?)(?:\s+(?:do you|can you|are|right now|in front).*)?$", text)
        if count_match:
            requested = count_match.group(1).strip().rstrip("?.,!")
            singular = Scene._inflector.singular_noun(requested) or requested
            if singular in self.object_names:
                return {"intent": "vision_count", "object": singular}
        return None

    @staticmethod
    def _explicit_motion(text: str) -> str | None:
        if re.search(r"^(?:please\s+)?(?:robot\s+)?(?:stop|halt|brake)\b", text):
            return "stop"
        match = re.search(
            r"\b(?:move|go|drive|turn|rotate)\s+(?:the\s+robot\s+)?(?:to\s+)?"
            r"(forward|forwards|back|backward|backwards|reverse|left|right)\b",
            text,
        )
        if not match:
            match = re.match(r"^(?:please\s+)?(forward|forwards|back|backward|backwards|reverse|left|right)\b", text)
        if not match:
            return None
        direction = match.group(1)
        if direction in {"back", "backward", "backwards", "reverse"}:
            return "backward"
        return "forward" if direction in {"forward", "forwards"} else direction

    def _router_prompt(self, text: str) -> str:
        classes = ", ".join(sorted(self.object_names))
        return (
            "Classify this robot request. Return ONLY JSON: "
            '{"intent":"vision_summary|vision_count|time|date|chat","object":"COCO object or any"}. '
            "Use vision_count only when the user asks for the number of a specific object. "
            "Never return motion. Available object names: " + classes + ". User: " + text
        )


class MotionController:
    """The sole Arduino gateway. Only IntentRouter's local parser can reach it."""

    def __init__(self) -> None:
        configured_port = os.environ.get("ROBOT_ARDUINO_PORT")
        if configured_port:
            ports = (configured_port,)
        else:
            # Preserve the API defaults and also support an Arduino that is
            # assigned ACM1/USB1 after another USB device is connected.
            discovered = tuple(str(path) for pattern in ("ttyACM*", "ttyUSB*") for path in Path("/dev").glob(pattern))
            ports = tuple(dict.fromkeys(("/dev/ttyACM0", "/dev/ttyUSB0", *discovered)))
        self.arduino = ArduinoAPI(ports=ports)

    def start(self) -> None:
        """Match command.py: start heartbeat, then attempt the first handshake."""
        print(f"[arduino] Connecting; ports: {', '.join(self.arduino.ports)}", flush=True)
        self.arduino.start_heartbeat()
        try:
            self.arduino.connect()
            print("[arduino] ONLINE: READY/HB handshake complete", flush=True)
        except ArduinoAPIError as exc:
            self.arduino.last_error = str(exc)
            print(f"[arduino] OFFLINE: {exc}", flush=True)
            print("[arduino] Heartbeat will keep retrying in the background.", flush=True)

    def status(self) -> str:
        return "ONLINE" if self.arduino.connected else "OFFLINE"

    def status_detail(self) -> str:
        return self.arduino.last_error or "Connected"

    def execute(self, command: str) -> str:
        try:
            # This is the same command path used by command.py. The heartbeat
            # loop owns serial writes and carries the latest desired packet.
            self.arduino.set_motion(command)
            self.arduino.start_heartbeat()
            if not self.arduino.connected:
                return f"The {command} command is queued. I am waiting for the Arduino connection."
            return "Stopping." if command == "stop" else f"Moving {command}. Say stop when you want me to stop."
        except (ArduinoAPIError, ValueError) as exc:
            return f"I could not send the {command} command: {exc}"

    def close(self) -> None:
        if self.arduino.connected:
            try:
                self.arduino.command_motion("stop")
            except ArduinoAPIError:
                pass
        self.arduino.close()


class VoiceCommandService:
    """Google STT listener plus a worker so STT, Llama, and Arduino never block the camera."""

    def __init__(self, router: IntentRouter, vision: VisionResponder, speaker: AmySpeaker, motion: MotionController) -> None:
        self.router, self.vision, self.speaker, self.motion = router, vision, speaker, motion
        self.recognizer = sr.Recognizer()
        self.recognizer.energy_threshold = 850
        self.recognizer.dynamic_energy_threshold = True
        self.recognizer.dynamic_energy_adjustment_damping = 0.15
        self.recognizer.dynamic_energy_ratio = 1.5
        self.recognizer.pause_threshold = 0.8
        self.jobs: queue.Queue[str | None] = queue.Queue(maxsize=2)
        self.worker = threading.Thread(target=self._run, name="voice-commands", daemon=True)
        self.stop_listening = None

    def start(self) -> None:
        print("[voice] Initializing microphone and calibrating ambient noise...")
        mic = sr.Microphone()
        with mic as source:
            self.recognizer.adjust_for_ambient_noise(source, duration=2.0)
        self.worker.start()
        self.stop_listening = self.recognizer.listen_in_background(mic, self._audio_callback)
        print("[voice] Ready. Ask about vision, time/date, chat, or say 'move forward' / 'stop'.")

    def close(self) -> None:
        if self.stop_listening:
            self.stop_listening(wait_for_stop=False)
        try:
            self.jobs.put_nowait(None)
        except queue.Full:
            try:
                self.jobs.get_nowait()
            except queue.Empty:
                pass
            self.jobs.put_nowait(None)
        self.worker.join(timeout=1)

    def _audio_callback(self, recognizer: sr.Recognizer, audio: sr.AudioData) -> None:
        if self.speaker.should_ignore_microphone_audio(audio):
            print("[voice] Ignored audio captured during robot speech.")
            return
        try:
            text = recognizer.recognize_google(audio).lower()
            print(f"\n[voice] Heard: {text}")
            try:
                self.jobs.put_nowait(text)
            except queue.Full:
                print("[voice] Busy handling the previous request.")
        except sr.UnknownValueError:
            pass
        except sr.RequestError as exc:
            print(f"[voice] Speech recognition unavailable: {exc}")

    def _run(self) -> None:
        while (text := self.jobs.get()) is not None:
            route = self.router.route(text)
            print(f"[router] {route}")
            intent = route["intent"]
            if intent == "motion":
                reply = self.motion.execute(route["object"])
            elif intent == "vision_count":
                reply = self.vision.count(route["object"])
            elif intent == "vision_summary":
                reply = self.vision.summary()
            elif intent == "time":
                reply = datetime.datetime.now().strftime("It is %-I:%M %p.")
            elif intent == "date":
                reply = datetime.datetime.now().strftime("Today is %A, %B %-d, %Y.")
            else:
                reply = ""
                streamed_chat = True
                try:
                    messages = [
                        {"role": "system", "content": ROBOT_IDENTITY + "You are a concise helpful robot assistant with vision and motion capabilities. Reply in raw text, without any formatting or markdown. If asked about your capabilities, mention being able to move in different directions and see objects and identify them."},
                        {"role": "user", "content": text},
                    ]
                    # Start Amy on each complete sentence while Ollama is still
                    # generating the rest of the response.
                    for sentence in self._sentences(self.router.ollama.stream(messages, 80)):
                        reply = f"{reply} {sentence}".strip()
                        print(f"[robot] {sentence}")
                        self.speaker.say(sentence)
                except RuntimeError as exc:
                    reply = f"I cannot reach my brain right now: {exc}"
                    streamed_chat = False
                if not reply:
                    reply = "My brain does not work, I am scared!."
                    streamed_chat = False
            if intent != "chat" or not streamed_chat:
                print(f"[robot] {reply}")
                self.speaker.say(reply)

    @staticmethod
    def _sentences(tokens):
        """Turn streamed tokens into speakable sentences without waiting for EOF."""
        buffer = ""
        for token in tokens:
            buffer += token
            while True:
                match = re.search(r"^\s*(.+?[.!?])(?=\s|$)", buffer, flags=re.DOTALL)
                if not match:
                    break
                sentence = match.group(1).strip()
                buffer = buffer[match.end():]
                if sentence:
                    yield sentence
            # Avoid waiting forever if a model omits punctuation.
            if len(buffer) > 160:
                sentence, buffer = buffer.strip(), ""
                if sentence:
                    yield sentence
        if buffer.strip():
            yield buffer.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Voice-controlled YOLO robot assistant")
    parser.add_argument("--no-voice", action="store_true", help="Run camera preview without microphone/STT")
    args = parser.parse_args()
    model = YOLO("yolov8n.pt")
    picam2 = Picamera2()
    picam2.preview_configuration.main.size = (640, 640)
    picam2.preview_configuration.main.format = "RGB888"
    picam2.preview_configuration.align()
    picam2.configure("preview")
    picam2.set_controls({"AfMode": controls.AfModeEnum.Continuous, "AfSpeed": controls.AfSpeedEnum.Fast})

    memory = SceneMemory()
    speaker = AmySpeaker()
    vision = VisionResponder(memory)
    object_names = set(model.names.values())
    router = IntentRouter(OllamaClient(), object_names)
    motion = MotionController()
    voice = VoiceCommandService(router, vision, speaker, motion)
    motion.start()
    picam2.start()
    if not args.no_voice:
        voice.start()
    print("Camera started. Press v for vision, d for YOLO evidence, q to exit.")
    try:
        while True:
            frame = picam2.capture_array()
            result = model(frame, imgsz=320, verbose=False)[0]
            memory.update(scene_from_result(result))
            preview = result.plot()
            connected = motion.arduino.connected
            cv2.putText(preview, f"Arduino: {motion.status()}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, .7,
                        (40, 220, 40) if connected else (40, 40, 255), 2)
            if not connected:
                detail = motion.status_detail()[:72]
                cv2.putText(preview, detail, (12, 56), cv2.FONT_HERSHEY_SIMPLEX, .45, (40, 40, 255), 1)
            cv2.imshow("YOLO Live Preview", preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("v"):
                reply = vision.summary()
                print(f"[vision] {reply}")
                speaker.say(reply)
            elif key == ord("d"):
                print(f"[vision evidence] {memory.current().summary()}")
            elif key == ord("q"):
                break
    finally:
        voice.close()
        motion.close()
        speaker.close()
        cv2.destroyAllWindows()
        picam2.stop()
        print("Camera stopped successfully.")


if __name__ == "__main__":
    main()
