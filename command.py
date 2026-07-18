import os
import re
import threading
import time
from contextlib import contextmanager

import speech_recognition as sr

from arduinoAPI import ArduinoAPI, ArduinoAPIError


recognizer = sr.Recognizer()
recognizer.energy_threshold = 850
recognizer.dynamic_energy_threshold = True
recognizer.dynamic_energy_adjustment_damping = 0.15
recognizer.dynamic_energy_ratio = 1.5
recognizer.pause_threshold = 0.8

arduino_api = ArduinoAPI()


@contextmanager
def no_stderr():
    """Suppresses C-level library logging during initialization blocks."""
    devnull = os.open(os.devnull, os.O_WRONLY)
    stderr_back = os.dup(2)
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(stderr_back, 2)
        os.close(devnull)
        os.close(stderr_back)


def parse_voice_motion(text: str):
    """Convert voice text into a command, optional duration, and optional speed."""
    lowered = text.lower().replace("-", " ")

    if "stop" in lowered:
        return "stop", None, None

    command = None
    if "back" in lowered:
        command = "backward"
    elif "left" in lowered:
        command = "left"
    elif "right" in lowered:
        command = "right"
    elif "forward" in lowered or "move" in lowered:
        command = "forward"

    if command is None:
        return None

    speed = None
    speed_match = re.search(r"\b(?:speed|at)\s+(\d+(?:\.\d+)?)\b", lowered)
    if speed_match:
        speed = int(float(speed_match.group(1)))

    duration = None
    duration_match = re.search(
        r"\b(?:for\s+)?(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)\b",
        lowered,
    )
    if duration_match:
        duration = float(duration_match.group(1))
    else:
        bare_numbers = re.findall(r"\b(\d+(?:\.\d+)?)\b", lowered)
        if bare_numbers and speed is None:
            duration = float(bare_numbers[0])

    return command, duration, speed


def apply_motion(command: str, duration: float | None, speed: int | None) -> None:
    """Dispatch parsed voice commands to the shared Arduino API."""
    if command == "stop":
        arduino_api.set_motion("stop")
        print("--> ACTION: Robot stopped!")
        return

    if duration is not None:
        print(f"--> ACTION: {command} for {duration} seconds")
        worker = threading.Thread(
            target=arduino_api.move_for,
            args=(command, duration, speed),
            daemon=True,
        )
        worker.start()
        return

    print(f"--> ACTION: {command}")
    arduino_api.set_motion(command, speed)


def audio_callback(recognizer_instance, audio_data):
    """Callback triggered on speech isolation. Non-blocking."""
    try:
        command_text = recognizer_instance.recognize_google(audio_data).lower()
        print(f"\n[Thread Process] I heard: '{command_text}'")

        parsed = parse_voice_motion(command_text)
        if not parsed:
            print("--> Command not recognized.")
            return

        command, duration, speed = parsed
        apply_motion(command, duration, speed)

    except sr.UnknownValueError:
        pass
    except sr.RequestError as e:
        print(f"\n[Thread Error] Cloud service unreachable: {e}")
    except ArduinoAPIError as e:
        print(f"\n[Thread Error] Arduino control failed: {e}")


def main():
    print("Starting Arduino API heartbeat...")
    arduino_api.start_heartbeat()
    try:
        arduino_api.connect()
    except ArduinoAPIError as exc:
        print(f"[Warning] {exc}")
        print("The API will keep retrying in the background.")

    print("Initializing microphone hardware...")
    with no_stderr():
        mic = sr.Microphone()

    print("Calibrating ambient sound floor...")
    with mic as source:
        recognizer.adjust_for_ambient_noise(source, duration=2.0)

    print(f"Starting background listener. Baseline energy: {int(recognizer.energy_threshold)}")
    print("System operational. Say 'forward 3 seconds', 'left 2s', or 'stop'.")
    print("------------------------------------------------------------")

    stop_listening = recognizer.listen_in_background(mic, audio_callback)

    try:
        while True:
            time.sleep(1.0)
            status = "ONLINE" if arduino_api.connected else "OFFLINE"
            print(f" [Link Status: {status}]", end="\r", flush=True)

    except KeyboardInterrupt:
        print("\nShutting down robot systems cleanly...")
        stop_listening(wait_for_stop=False)
        arduino_api.close()
        print("Terminated.")


if __name__ == "__main__":
    main()
