import os
import sys
import time
from contextlib import contextmanager
import speech_recognition as sr

# Initialize the speech recognizer
recognizer = sr.Recognizer()

# Threshold Tuning
recognizer.energy_threshold = 850  # Matches your working hardware calibration
recognizer.dynamic_energy_threshold = True
recognizer.dynamic_energy_adjustment_damping = 0.15
recognizer.dynamic_energy_ratio = 1.5
recognizer.pause_threshold = 0.8  # Seconds of silence before finalizing a phrase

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


def audio_callback(recognizer_instance, audio_data):
    """
    This function is executed automatically in a background thread 
    whenever a complete phrase is isolated. It will NOT block the mic.
    """
    try:
        # Ground truth network processing happens here over the internet
        command = recognizer_instance.recognize_google(audio_data).lower()
        print(f"\n[Thread Process] I heard: '{command}'")
        
        if "move" in command:
            print("--> ACTION: Robot is moving forward!")
        elif "stop" in command:
            print("--> ACTION: Robot stopped!")
        else:
            print("--> Command not recognized.")

    except sr.UnknownValueError:
        # Kept quiet to avoid terminal noise during random room clicks/static
        pass
    except sr.RequestError as e:
        print(f"\n[Thread Error] Cloud service unreachable: {e}")


def main():
    print("Initializing microphone hardware...")
    with no_stderr():
        mic = sr.Microphone()

    print("Calibrating ambient sound floor...")
    with mic as source:
        recognizer.adjust_for_ambient_noise(source, duration=2.0)
    
    print(f"Starting background listener daemon. Baseline energy: {int(recognizer.energy_threshold)}")
    print("System operational. Say 'move' or 'stop' at any time.")
    print("------------------------------------------------------------")

    # Start the background thread. This returns a function pointer to stop it later.
    # It manages its own internal PyAudio streams safely without log leaks.
    stop_listening = recognizer.listen_in_background(mic, audio_callback)

    try:
        # This simulates your robot's primary control sequence loop
        while True:
            # Your main robot tasks go here (e.g., LiDAR processing, path planning)
            # We use a sleep here just to keep the CPU idle while waiting
            time.sleep(0.1)
            
    except KeyboardInterrupt:
        print("\nShutting down robot systems cleanly...")
        # Call the function pointer to safely teardown the background thread
        stop_listening(wait_for_stop=False)
        print("Terminated.")


if __name__ == "__main__":
    main()
