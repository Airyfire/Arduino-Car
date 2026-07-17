import os
import sys
import time
import threading
from contextlib import contextmanager
import serial
import serial.tools.list_ports
import speech_recognition as sr

# Initialize the speech recognizer
recognizer = sr.Recognizer()

# Sensitivity Parameters
recognizer.energy_threshold = 850  
recognizer.dynamic_energy_threshold = True
recognizer.dynamic_energy_adjustment_damping = 0.15
recognizer.dynamic_energy_ratio = 1.5  
recognizer.pause_threshold = 0.8  

# Shared Global Variables
serial_lock = threading.Lock()
arduino_serial = None
arduino_connected = False
current_move_cmd = "STOP"
current_left_speed = 0
current_right_speed = 0
missed_heartbeats = 0

# Serial Settings
BAUDRATE = 115200
POSSIBLE_PORTS = ['/dev/ttyACM0', '/dev/ttyUSB0']


def read_ack_response(timeout_seconds=2.0, poll_interval=0.05):
    """Read serial lines until an ACK arrives or the deadline expires."""
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        if arduino_serial.in_waiting:
            response = arduino_serial.readline().decode('utf-8', errors='ignore').strip()
            if response and "ACK" in response:
                return response
        time.sleep(poll_interval)
    return ""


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


def try_serial_connect():
    """
    Establishes a connection to `/dev/ttyUSB0` or `/dev/ttyACM0` and safely
    waits for the Arduino Uno bootloader to finish before validating the handshake.
    """
    global arduino_serial, arduino_connected
    with serial_lock:
        if arduino_serial and arduino_serial.is_open:
            print("Reusing open serial port for handshake retry...")
        else:
            ports = [p.device for p in serial.tools.list_ports.comports()]
            for port in POSSIBLE_PORTS:
                if port in ports:
                    try:
                        print(f"Opening port {port}...")
                        # Use a short timeout so ACK polling stays responsive.
                        arduino_serial = serial.Serial(port, BAUDRATE, timeout=0.1)
                        
                        # 1. ALLOW ARDUINO UNO TO COMPLETE DTR RESET
                        print("Waiting 2.5s for Arduino Uno to finish bootloader cycle...")
                        time.sleep(2.5)
                        
                        # 2. CLEAR OUT PRE-BOOT AND BOOTLOADER SERIAL NOISE
                        arduino_serial.reset_input_buffer()
                        arduino_serial.reset_output_buffer()
                        break
                    except serial.SerialException as e:
                        print(f"Failed to bind port: {e}")
            else:
                arduino_connected = False
                return False

        # 3. WAIT FOR THE ARDUINO TO ANNOUNCE IT IS READY
        print("Waiting for Arduino READY banner...")
        ready_seen = False
        for _ in range(30):
            banner = arduino_serial.readline().decode('utf-8', errors='ignore').strip()
            if banner == "READY":
                ready_seen = True
                break

        if not ready_seen:
            print("READY banner not received; trying heartbeat handshake anyway.")

        # 4. HANDSHAKE RETRY LOOP (Max 5 attempts to catch the Uno as it comes online)
        print("Initiating verification handshake...")
        for attempt in range(5):
            print(f"  Handshake attempt {attempt + 1}/5...")
            arduino_serial.write("HB,0,0,0\n".encode('utf-8'))
            arduino_serial.flush()

            # Wait until the Uno replies or the short deadline expires.
            response = read_ack_response(timeout_seconds=2.0)
            if "ACK" in response:
                arduino_connected = True
                print(f"--> Handshake verified successfully! Received: '{response}'")
                return True

            # Small delay between retries
            time.sleep(0.2)

        # If we reach here, handshake failed; keep the port open and retry later.
        print("Handshake timed out. Keeping port open for the next retry cycle.")
        return False

def serial_monitoring_thread():
    """Maintains link and streams heartbeats at a stable 100ms interval."""
    global arduino_connected, arduino_serial, current_move_cmd, current_left_speed, current_right_speed, missed_heartbeats
    
    while True:
        if not arduino_connected:
            try_serial_connect()
            time.sleep(1.0)  # Calm retry interval
            continue

        with serial_lock:
            try:
                # Format our packet based on active motion state
                if current_move_cmd == "STOP":
                    packet = "HB,0,0,0\n"
                else:
                    packet = f"{current_move_cmd},{current_left_speed},{current_right_speed},0\n"
                
                arduino_serial.write(packet.encode('utf-8'))
                arduino_serial.flush()
                
                # Check for ACK response
                response = read_ack_response(timeout_seconds=1.0)
                if not response or "ACK" not in response:
                    missed_heartbeats += 1
                    print(f"[Warning] Missed heartbeat ACK ({missed_heartbeats}/3).")
                    if missed_heartbeats < 3:
                        continue
                    raise serial.SerialException("Missed 3 consecutive heartbeat ACKs.")

                missed_heartbeats = 0

            except (serial.SerialException, AttributeError) as e:
                print(f"\n[ALERT] Connection to Arduino lost: {e}")
                arduino_connected = False
                if arduino_serial:
                    try:
                        arduino_serial.close()
                    except Exception:
                        pass
                    arduino_serial = None

        time.sleep(0.1)  # Send heartbeat every 100ms


def queue_movement(cmd, left_speed, right_speed):
    """Safely updates target motor commands for transmission."""
    global current_move_cmd, current_left_speed, current_right_speed
    current_move_cmd = cmd
    current_left_speed = left_speed
    current_right_speed = right_speed


def audio_callback(recognizer_instance, audio_data):
    """Callback triggered on speech isolation. Non-blocking."""
    try:
        command = recognizer_instance.recognize_google(audio_data).lower()
        print(f"\n[Thread Process] I heard: '{command}'")
        
        if not arduino_connected:
            print("[Warning] Command received, but Arduino is offline.")
            return

        if "move" in command:
            print("--> ACTION: Robot is moving forward!")
            queue_movement("MOVE", 200, 200)
        elif "stop" in command:
            print("--> ACTION: Robot stopped!")
            queue_movement("STOP", 0, 0)
        else:
            print("--> Command not recognized.")

    except sr.UnknownValueError:
        pass
    except sr.RequestError as e:
        print(f"\n[Thread Error] Cloud service unreachable: {e}")


def main():
    # 1. Start background serial monitor
    monitor = threading.Thread(target=serial_monitoring_thread, daemon=True)
    monitor.start()

    # 2. Setup audio hardware
    print("Initializing microphone hardware...")
    with no_stderr():
        mic = sr.Microphone()

    print("Calibrating ambient sound floor...")
    with mic as source:
        recognizer.adjust_for_ambient_noise(source, duration=2.0)
    
    print(f"Starting background listener. Baseline energy: {int(recognizer.energy_threshold)}")
    print("System operational. Say 'move' or 'stop' at any time.")
    print("------------------------------------------------------------")

    # 3. Spawn the listener background thread
    stop_listening = recognizer.listen_in_background(mic, audio_callback)

    try:
        while True:
            time.sleep(1.0)
            status = "ONLINE" if arduino_connected else "OFFLINE"
            print(f" [Link Status: {status}]", end="\r", flush=True)
            
    except KeyboardInterrupt:
        print("\nShutting down robot systems cleanly...")
        stop_listening(wait_for_stop=False)
        print("Terminated.")


if __name__ == "__main__":
    main()

