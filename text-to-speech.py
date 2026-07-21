#!/usr/bin/env python3
"""Lightweight offline text-to-speech helper for Raspberry Pi.

It prefers a local system engine when available:
- `espeak-ng`
- `espeak`
- `pyttsx3` fallback

Usage:
  python3 text-to-speech.py --text "Hello world"
  echo "Hello world" | python3 text-to-speech.py
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Optional

DEFAULT_PIPER_VOICE = os.environ.get("TTS_PIPER_VOICE", "en_US-amy-medium")
DEFAULT_CACHE_DIR = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
PIPER_VOICES_DIR = DEFAULT_CACHE_DIR / "text-to-speech" / "piper"


def play_wav(path: Path) -> bool:
    """Play a WAV file with a local audio utility if one is available."""

    for player in ("aplay", "paplay", "ffplay"):
        executable = shutil.which(player)
        if not executable:
            continue

        if player == "aplay":
            command = [executable, "-q", str(path)]
        elif player == "ffplay":
            command = [executable, "-nodisp", "-autoexit", "-loglevel", "quiet", str(path)]
        else:
            command = [executable, str(path)]

        try:
            subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        except (subprocess.CalledProcessError, FileNotFoundError):
            continue

    return False


def speak_with_piper(text: str, voice: Optional[str], rate: int) -> bool:
    """Use Piper neural TTS when the package and voice model are available."""

    try:
        from piper import download_voices
        from piper.config import SynthesisConfig
        from piper.voice import PiperVoice
    except ImportError:
        return False

    voice_name = voice or DEFAULT_PIPER_VOICE
    model_path = PIPER_VOICES_DIR / f"{voice_name}.onnx"
    config_path = PIPER_VOICES_DIR / f"{voice_name}.onnx.json"

    PIPER_VOICES_DIR.mkdir(parents=True, exist_ok=True)
    if not model_path.exists() or not config_path.exists():
        download_voices.download_voice(voice_name, PIPER_VOICES_DIR)

    piper_voice = PiperVoice.load(model_path, config_path=config_path)

    speech_rate = max(60, min(rate, 260))
    length_scale = 175 / speech_rate
    synthesis_config = SynthesisConfig(length_scale=length_scale)

    temp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False, dir=PIPER_VOICES_DIR)
    try:
        with wave.open(temp_wav, "wb") as wav_file:
            wrote_header = False
            for chunk in piper_voice.synthesize(text, syn_config=synthesis_config):
                if not wrote_header:
                    wav_file.setnchannels(chunk.sample_channels)
                    wav_file.setsampwidth(chunk.sample_width)
                    wav_file.setframerate(chunk.sample_rate)
                    wrote_header = True

                wav_file.writeframes(chunk.audio_int16_bytes)

        temp_wav.close()
        return play_wav(Path(temp_wav.name))
    finally:
        try:
            temp_wav.close()
        except Exception:
            pass
        try:
            Path(temp_wav.name).unlink(missing_ok=True)
        except Exception:
            pass


def speak_with_system_engine(text: str, voice: Optional[str], rate: int) -> bool:
    """Use a tiny native speech engine if one is installed."""

    engine = shutil.which("espeak-ng") or shutil.which("espeak")
    if not engine:
        return False

    command = [engine, "-s", str(rate)]
    if voice:
        command.extend(["-v", voice])
    command.append(text)

    try:
        subprocess.run(command, check=True)
        return True
    except subprocess.CalledProcessError:
        return False


def speak_with_pyttsx3(text: str, voice: Optional[str], rate: int) -> bool:
    """Fallback TTS backend using pyttsx3."""

    try:
        import pyttsx3
    except ImportError:
        return False

    engine = pyttsx3.init()
    engine.setProperty("rate", rate)

    if voice:
        for available_voice in engine.getProperty("voices"):
            if voice.lower() in available_voice.id.lower() or voice.lower() in available_voice.name.lower():
                engine.setProperty("voice", available_voice.id)
                break

    engine.say(text)
    engine.runAndWait()
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Speak text aloud using a lightweight offline TTS engine.")
    parser.add_argument("--text", help="Text to speak. If omitted, read from standard input.")
    parser.add_argument("--voice", help="Optional voice name or locale, for example en, en-us, or en-gb.")
    parser.add_argument("--rate", type=int, default=175, help="Speech rate in words per minute.")
    args = parser.parse_args()

    text = args.text
    if text is None:
        text = sys.stdin.read().strip()

    if not text:
        parser.error("no text provided")

    if speak_with_piper(text, args.voice, args.rate):
        return 0

    if speak_with_system_engine(text, args.voice, args.rate):
        return 0

    if speak_with_pyttsx3(text, args.voice, args.rate):
        return 0

    print("No TTS backend found. Install `espeak-ng` or `pyttsx3`.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())