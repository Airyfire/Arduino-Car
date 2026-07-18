"""Reusable serial API for the Arduino robot controller.

The current Arduino sketch treats any command other than STOP as a drive
packet and uses the signed left/right speeds to decide direction. This module
maps semantic commands like forward, backward, left, right, and stop into the
serial packets the sketch already understands.
"""

from __future__ import annotations

import argparse
import threading
import time
from dataclasses import dataclass

import serial
import serial.tools.list_ports


BAUDRATE = 115200
DEFAULT_PORTS = ("/dev/ttyACM0", "/dev/ttyUSB0")


@dataclass(frozen=True)
class MotionPacket:
    label: str
    left_speed: int
    right_speed: int
    duration_ms: int = 0


class ArduinoAPIError(RuntimeError):
    """Raised when the serial link cannot be opened or a command fails."""


class ArduinoAPI:
    def __init__(
        self,
        ports: tuple[str, ...] = DEFAULT_PORTS,
        baudrate: int = BAUDRATE,
        boot_wait_seconds: float = 2.5,
        ready_timeout_seconds: float = 3.0,
        ack_timeout_seconds: float = 2.0,
        heartbeat_interval_seconds: float = 0.1,
        reconnect_delay_seconds: float = 1.0,
    ) -> None:
        self.ports = ports
        self.baudrate = baudrate
        self.boot_wait_seconds = boot_wait_seconds
        self.ready_timeout_seconds = ready_timeout_seconds
        self.ack_timeout_seconds = ack_timeout_seconds
        self.heartbeat_interval_seconds = heartbeat_interval_seconds
        self.reconnect_delay_seconds = reconnect_delay_seconds
        self.serial_port: serial.Serial | None = None
        self.connected = False
        self.current_motion = MotionPacket("STOP", 0, 0, 0)
        self.missed_heartbeats = 0
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._monitor_thread: threading.Thread | None = None

    def connect(self) -> bool:
        """Open the Arduino serial port and perform the READY/HB handshake."""
        with self._lock:
            if self.serial_port and self.serial_port.is_open:
                self.connected = True
                return True

            available_ports = {port.device for port in serial.tools.list_ports.comports()}
            selected_port = next((port for port in self.ports if port in available_ports), None)
            if selected_port is None:
                raise ArduinoAPIError(f"No Arduino port found. Tried: {', '.join(self.ports)}")

            try:
                self.serial_port = serial.Serial(selected_port, self.baudrate, timeout=0.1)
            except serial.SerialException as exc:
                raise ArduinoAPIError(f"Failed to open {selected_port}: {exc}") from exc

            time.sleep(self.boot_wait_seconds)
            self.serial_port.reset_input_buffer()
            self.serial_port.reset_output_buffer()

            self._wait_for_ready_banner()
            self._handshake()
            self.connected = True
            return True

    def close(self) -> None:
        self.stop_heartbeat()
        if self.serial_port and self.serial_port.is_open:
            self.serial_port.close()
        self.serial_port = None
        self.connected = False

    def start_heartbeat(self) -> None:
        """Start the persistent reconnecting heartbeat loop in a background thread."""
        if self._monitor_thread and self._monitor_thread.is_alive():
            return

        self._stop_event.clear()
        self._monitor_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        self._monitor_thread.start()

    def stop_heartbeat(self) -> None:
        self._stop_event.set()

    def connect_with_retry(self, retry_delay_seconds: float | None = None) -> None:
        """Keep retrying until the Arduino responds or the caller interrupts."""
        delay = self.reconnect_delay_seconds if retry_delay_seconds is None else retry_delay_seconds
        while not self.connected:
            try:
                self.connect()
            except ArduinoAPIError as exc:
                print(f"[Warning] {exc}")
                print("Retrying connection...")
                time.sleep(delay)

    def _heartbeat_loop(self) -> None:
        while not self._stop_event.is_set():
            if not self.connected:
                try:
                    self.connect()
                except ArduinoAPIError:
                    time.sleep(self.reconnect_delay_seconds)
                    continue

            try:
                response = self.send_packet(self.current_motion, expect_ack=True)
                if not response:
                    self.missed_heartbeats += 1
                    if self.missed_heartbeats >= 3:
                        raise ArduinoAPIError("Missed 3 consecutive heartbeat ACKs.")
                else:
                    self.missed_heartbeats = 0
            except (ArduinoAPIError, serial.SerialException, AttributeError):
                self.connected = False
                self.missed_heartbeats = 0
                if self.serial_port:
                    try:
                        self.serial_port.close()
                    except Exception:
                        pass
                    self.serial_port = None

            time.sleep(self.heartbeat_interval_seconds)

    def set_motion(self, command: str, speed: int | None = None) -> MotionPacket:
        """Update the current motion packet used by the heartbeat loop."""
        packet = self._build_packet(command, speed)
        with self._lock:
            self.current_motion = packet
        return packet

    def _wait_for_ready_banner(self) -> None:
        if not self.serial_port:
            raise ArduinoAPIError("Serial port is not open")

        deadline = time.time() + self.ready_timeout_seconds
        while time.time() < deadline:
            banner = self.serial_port.readline().decode("utf-8", errors="ignore").strip()
            if banner == "READY":
                return

    def _read_ack_response(self, timeout_seconds: float | None = None) -> str:
        if not self.serial_port:
            return ""

        deadline = time.time() + (timeout_seconds or self.ack_timeout_seconds)
        while time.time() < deadline:
            if self.serial_port.in_waiting:
                response = self.serial_port.readline().decode("utf-8", errors="ignore").strip()
                if response and "ACK" in response:
                    return response
            time.sleep(0.05)
        return ""

    def _handshake(self) -> None:
        if not self.serial_port:
            raise ArduinoAPIError("Serial port is not open")

        for _ in range(5):
            self.serial_port.write(b"HB,0,0,0\n")
            self.serial_port.flush()
            response = self._read_ack_response()
            if "ACK" in response:
                return
            time.sleep(0.2)

        raise ArduinoAPIError("Handshake timed out waiting for Arduino ACK")

    def send_packet(self, packet: MotionPacket, expect_ack: bool = True) -> str:
        """Send a motion packet and optionally wait for the Arduino ACK."""
        with self._lock:
            if not self.serial_port or not self.serial_port.is_open:
                self.connect()

            assert self.serial_port is not None
            payload = f"{packet.label},{packet.left_speed},{packet.right_speed},{packet.duration_ms}\n"
            self.serial_port.write(payload.encode("utf-8"))
            self.serial_port.flush()

            if not expect_ack:
                return ""

            response = self._read_ack_response()
            if not response:
                raise ArduinoAPIError(f"No ACK received for packet: {payload.strip()}")
            return response

    def send_command(self, command: str, speed: int | None = None) -> str:
        """Map a semantic command to the serial format expected by Arduino."""
        packet = self._build_packet(command, speed)
        return self.send_packet(packet)

    def _build_packet(self, command: str, speed: int | None = None) -> MotionPacket:
        normalized = command.strip().lower()

        if normalized == "stop":
            return MotionPacket("STOP", 0, 0, 0)

        forward_speed = 200 if speed is None else abs(speed)
        turn_speed = 180 if speed is None else abs(speed)

        if normalized == "forward":
            return MotionPacket("FORWARD", forward_speed, forward_speed, 0)
        if normalized == "backward":
            return MotionPacket("BACKWARD", -forward_speed, -forward_speed, 0)
        if normalized == "left":
            return MotionPacket("LEFT", -turn_speed, turn_speed, 0)
        if normalized == "right":
            return MotionPacket("RIGHT", turn_speed, -turn_speed, 0)

        raise ValueError("Unknown command. Use forward, backward, left, right, or stop.")

    def command_motion(self, command: str, speed: int | None = None) -> str:
        """Send one explicit motion command and store it for the heartbeat loop."""
        packet = self.set_motion(command, speed)
        if not self.connected:
            try:
                self.connect()
            except ArduinoAPIError:
                return ""

        return self.send_packet(packet)

    def move_for(self, command: str, duration_seconds: float, speed: int | None = None) -> None:
        """Move in a direction for a fixed time using software timing.

        The Arduino sketch does not measure distance, so this is a timed motion:
        it keeps the requested motion active for the requested duration, then
        sends STOP.
        """
        if duration_seconds <= 0:
            raise ValueError("duration_seconds must be greater than 0")

        packet = self.set_motion(command, speed)

        if not self.connected:
            self.connect_with_retry()

        if not self._monitor_thread or not self._monitor_thread.is_alive():
            self.start_heartbeat()

        with self._lock:
            self.current_motion = packet

        time.sleep(duration_seconds)

        with self._lock:
            self.current_motion = MotionPacket("STOP", 0, 0, 0)

        if self.connected:
            try:
                self.send_packet(self.current_motion)
            except ArduinoAPIError:
                pass

    def parse_voice_command(self, text: str) -> MotionPacket | None:
        """Convert free-form voice text into one of the supported motion packets."""
        lowered = text.lower()
        if "stop" in lowered:
            return self.set_motion("stop")
        if "back" in lowered:
            return self.set_motion("backward")
        if "left" in lowered:
            return self.set_motion("left")
        if "right" in lowered:
            return self.set_motion("right")
        if "forward" in lowered or "move" in lowered:
            return self.set_motion("forward")
        return None


def run_cli() -> None:
    parser = argparse.ArgumentParser(description="Test the Arduino serial command API")
    parser.add_argument("command", nargs="?", help="forward, backward, left, right, or stop")
    parser.add_argument("duration", nargs="?", type=float, help="Optional duration in seconds")
    parser.add_argument("speed", nargs="?", type=int, help="Optional speed override")
    parser.add_argument("--listen", action="store_true", help="Keep running with heartbeat monitoring")
    args = parser.parse_args()

    api = ArduinoAPI()
    try:
        if args.command:
            if args.duration is not None:
                api.move_for(args.command, args.duration, args.speed)
                print(f"Completed timed motion: {args.command} for {args.duration} seconds")
            else:
                api.connect_with_retry()
                response = api.command_motion(args.command, args.speed)
                print(f"ACK: {response}")
            return

        api.start_heartbeat()
        try:
            api.connect()
        except ArduinoAPIError as exc:
            print(f"[Warning] {exc}")
            print("Waiting for the Arduino to appear; heartbeat loop will keep retrying.")

        print("Type forward, backward, left, right, stop, or quit.")
        print("The background heartbeat loop will keep retrying until the Arduino answers.")
        while True:
            try:
                user_input = input("> ").strip()
            except EOFError:
                break

            if not user_input:
                continue

            lowered = user_input.lower()
            if lowered in {"quit", "exit"}:
                break

            parts = user_input.split()
            command = parts[0]
            duration = None
            speed = None
            if len(parts) > 1:
                try:
                    duration = float(parts[1])
                except ValueError:
                    speed = int(parts[1])
            if len(parts) > 2:
                speed = int(parts[2])
            try:
                if duration is not None:
                    api.move_for(command, duration, speed)
                    print(f"Completed timed motion: {command} for {duration} seconds")
                    continue

                packet = api.set_motion(command, speed)
            except ValueError as exc:
                print(str(exc))
                continue

            if api.connected:
                print(f"Queued: {packet.label} {packet.left_speed},{packet.right_speed}")
            else:
                print("Command queued. Waiting for Arduino to come online.")
    finally:
        try:
            if api.connected:
                api.set_motion("stop")
        except Exception:
            pass
        api.close()


if __name__ == "__main__":
    run_cli()