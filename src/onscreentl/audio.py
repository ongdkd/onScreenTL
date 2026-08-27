"""Lightweight WASAPI captions for voice-first dialogue zones.

The capture thread does only cheap WebRTC voice-activity checks.  Complete
utterances are handed to one transcription thread, so Whisper never competes
with the game while the soundtrack is silent and audio capture cannot block
screen OCR.
"""

from __future__ import annotations

import logging
import json
import queue
import os
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np


SAMPLE_RATE = 16_000
FRAME_DURATION_MS = 30
FRAME_SAMPLES = SAMPLE_RATE * FRAME_DURATION_MS // 1000
CAPTURE_FRAMES = FRAME_SAMPLES * 2
PRE_ROLL_FRAMES = 10
END_SILENCE_FRAMES = 12
MIN_UTTERANCE_FRAMES = 10
MAX_UTTERANCE_FRAMES = 267

WHISPER_LANGUAGE_CODES = {
    "japan": "ja",
    "ch": "zh",
    "chinese_cht": "zh",
}


@dataclass(frozen=True, slots=True)
class VoiceTranscript:
    text: str
    captured_at: float


class VoiceCaptionService:
    """Capture speaker loopback and expose final local transcripts.

    Third-party audio packages are imported only inside the worker threads.
    This keeps normal OCR-only use working even when the optional voice stack
    has not been installed yet.
    """

    def __init__(
        self,
        source_language: str,
        model_name: str = "base",
        *,
        status_callback: Callable[[str], None] | None = None,
        isolated: bool = True,
    ) -> None:
        self.source_language = WHISPER_LANGUAGE_CODES.get(source_language, "zh")
        self.model_name = model_name if model_name in {"tiny", "base", "small"} else "base"
        self._status_callback = status_callback or (lambda _message: None)
        self._isolated = isolated
        self._stop_event = threading.Event()
        self._utterances: queue.Queue[np.ndarray] = queue.Queue(maxsize=2)
        self._transcripts: queue.SimpleQueue[VoiceTranscript] = queue.SimpleQueue()
        self._threads: list[threading.Thread] = []
        self._process_lock = threading.Lock()
        self._capture_process: subprocess.Popen[bytes] | None = None
        self._model_ready_event = threading.Event()

    def start(self) -> None:
        if self._threads:
            return
        self._stop_event.clear()
        self._model_ready_event.clear()
        if self._isolated:
            self._threads = [
                threading.Thread(
                    target=self._voice_process_loop,
                    name="onscreentl-voice-process",
                    daemon=True,
                )
            ]
        else:
            self._threads = [
                threading.Thread(
                    target=self._capture_loop,
                    name="onscreentl-voice-capture",
                    daemon=True,
                ),
                threading.Thread(
                    target=self._transcribe_loop,
                    name="onscreentl-voice-transcribe",
                    daemon=True,
                ),
            ]
        for thread in self._threads:
            thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._model_ready_event.set()
        self._terminate_capture_process()
        for thread in self._threads:
            thread.join(timeout=2.0)
        self._threads = []

    def take_next(self) -> VoiceTranscript | None:
        try:
            return self._transcripts.get_nowait()
        except queue.Empty:
            return None

    def _status(self, message: str) -> None:
        logging.info("voice: %s", message)
        self._status_callback(message)

    def _capture_loop(self) -> None:
        while not self._stop_event.is_set():
            if self._model_ready_event.wait(0.1):
                break
        if self._stop_event.is_set():
            return
        try:
            import pyaudiowpatch as pyaudio
            import webrtcvad
        except ImportError:
            self._status(
                "Voice captions unavailable — install the voice dependencies; OCR is still active."
            )
            return

        try:
            with pyaudio.PyAudio() as audio:
                device = audio.get_default_wasapi_loopback()
                source_rate = int(device["defaultSampleRate"])
                channels = max(1, int(device["maxInputChannels"]))
                device_name = str(device.get("name", "default speakers"))
                with audio.open(
                    format=pyaudio.paInt16,
                    channels=channels,
                    rate=source_rate,
                    frames_per_buffer=max(512, round(source_rate * 0.06)),
                    input=True,
                    input_device_index=int(device["index"]),
                ) as stream:
                    self._status(
                        "Voice-first dialogue is listening through WASAPI "
                        f"({device_name})…"
                    )
                    self._collect_utterances(
                        _WasapiRecorder(
                            stream,
                            source_rate,
                            channels,
                            self._stop_event,
                        ),
                        webrtcvad.Vad(3),
                    )
        except Exception as exc:
            if not self._stop_event.is_set():
                logging.exception("Isolated voice capture failed")
                self._status(
                    f"Voice audio device unavailable ({exc}); restarting voice service. "
                    "OCR is still active."
                )
                self._stop_event.set()

    def _voice_process_loop(self) -> None:
        retry_count = 0
        while not self._stop_event.is_set():
            process: subprocess.Popen[bytes] | None = None
            try:
                process = self._start_voice_process()
                self._set_capture_process(process)
                output = process.stdout
                if output is None:
                    raise RuntimeError("voice helper has no output pipe")
                for raw_line in iter(output.readline, b""):
                    if self._stop_event.is_set():
                        return
                    event = json.loads(raw_line.decode("utf-8", errors="replace"))
                    event_type = str(event.get("type", ""))
                    text = str(event.get("text", "")).strip()
                    if event_type == "status" and text:
                        self._status(text)
                    elif event_type == "transcript" and text:
                        self._transcripts.put(
                            VoiceTranscript(text, time.monotonic())
                        )
                if self._stop_event.is_set():
                    return
                detail = _remaining_process_error(process)
                if detail:
                    logging.warning("Voice helper stderr:\n%s", detail)
                raise RuntimeError(_concise_process_error(detail))
            except Exception as exc:
                if self._stop_event.is_set():
                    return
                retry_count += 1
                delay = min(5.0, 0.5 * (2 ** min(retry_count - 1, 4)))
                logging.warning(
                    "Isolated voice service attempt %d failed",
                    retry_count,
                    exc_info=True,
                )
                self._status(
                    f"Voice service unavailable ({exc}); restarting in {delay:g}s. "
                    "OCR is still active."
                )
                self._stop_event.wait(delay)
            finally:
                if process is not None:
                    self._clear_capture_process(process)
                    _terminate_process(process)

    def _start_voice_process(self) -> subprocess.Popen[bytes]:
        executable = Path(sys.prefix) / "Scripts" / "python.exe"
        if not executable.exists():
            executable = Path(sys.executable)
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        environment = _clean_voice_environment(executable)
        return subprocess.Popen(
            [
                str(executable),
                "-m",
                "onscreentl.voice_process",
                self.source_language,
                self.model_name,
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=creationflags,
            env=environment,
        )

    def _set_capture_process(self, process: subprocess.Popen[bytes]) -> None:
        with self._process_lock:
            self._capture_process = process

    def _clear_capture_process(self, process: subprocess.Popen[bytes]) -> None:
        with self._process_lock:
            if self._capture_process is process:
                self._capture_process = None

    def _terminate_capture_process(self) -> None:
        with self._process_lock:
            process = self._capture_process
        if process is not None:
            _terminate_process(process)

    def _collect_utterances(self, recorder: object, vad: object) -> None:
        pre_roll: deque[np.ndarray] = deque(maxlen=PRE_ROLL_FRAMES)
        trigger_window: deque[bool] = deque(maxlen=6)
        utterance: list[np.ndarray] = []
        speaking = False
        silent_frames = 0

        while not self._stop_event.is_set():
            recorded = recorder.record(numframes=CAPTURE_FRAMES)  # type: ignore[attr-defined]
            mono = _mono_float32(recorded)
            for frame in _complete_frames(mono):
                if self._stop_event.is_set():
                    break
                voiced = _is_speech(vad, frame)
                trigger_window.append(voiced)
                if not speaking:
                    pre_roll.append(frame)
                    if len(trigger_window) >= 4 and sum(trigger_window) >= 3:
                        speaking = True
                        utterance = list(pre_roll)
                        pre_roll.clear()
                        silent_frames = 0
                    continue

                utterance.append(frame)
                silent_frames = 0 if voiced else silent_frames + 1
                finished = silent_frames >= END_SILENCE_FRAMES
                full = len(utterance) >= MAX_UTTERANCE_FRAMES
                if not (finished or full):
                    continue
                self._queue_utterance(utterance)
                carry = utterance[-PRE_ROLL_FRAMES:] if full else []
                pre_roll.extend(carry)
                utterance = []
                speaking = False
                silent_frames = 0
                trigger_window.clear()

    def _queue_utterance(self, frames: list[np.ndarray]) -> None:
        if len(frames) < MIN_UTTERANCE_FRAMES:
            return
        audio = np.concatenate(frames).astype(np.float32, copy=False)
        try:
            self._utterances.put_nowait(audio)
        except queue.Full:
            # Real-time captions care about the newest line. Discard one old
            # waiting utterance instead of building an ever-growing backlog.
            try:
                self._utterances.get_nowait()
            except queue.Empty:
                pass
            try:
                self._utterances.put_nowait(audio)
            except queue.Full:
                pass

    def _transcribe_loop(self) -> None:
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            self._status(
                "Voice model unavailable — install the voice dependencies; OCR is still active."
            )
            return

        try:
            self._status(f"Loading {self.model_name} voice model in the background…")
            model = WhisperModel(
                self.model_name,
                device="cpu",
                compute_type="int8",
                cpu_threads=2,
                num_workers=1,
            )
            self._status("Voice-first dialogue is ready.")
            self._model_ready_event.set()
        except Exception as exc:
            logging.exception("Voice transcription model failed to load")
            self._status(f"Voice model unavailable ({exc}); OCR is still active.")
            self._stop_event.set()
            self._model_ready_event.set()
            return

        while not self._stop_event.is_set():
            try:
                audio = self._utterances.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                segments, _info = model.transcribe(
                    audio,
                    language=self.source_language,
                    beam_size=1,
                    best_of=1,
                    condition_on_previous_text=False,
                    vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 180},
                )
                text = "".join(segment.text for segment in segments).strip()
            except Exception:
                logging.exception("Voice transcription failed")
                continue
            if text:
                self._transcripts.put(VoiceTranscript(text, time.monotonic()))


def _mono_float32(recorded: object) -> np.ndarray:
    audio = np.asarray(recorded, dtype=np.float32)
    if audio.ndim == 0:
        return np.empty(0, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return np.ascontiguousarray(audio.reshape(-1), dtype=np.float32)


class _WasapiRecorder:
    """Expose native-rate PCM loopback as the 16 kHz float API used by VAD."""

    def __init__(
        self,
        stream: object,
        source_rate: int,
        channels: int,
        stop_event: threading.Event | None = None,
    ) -> None:
        self.stream = stream
        self.source_rate = max(1, int(source_rate))
        self.channels = max(1, int(channels))
        self.stop_event = stop_event or threading.Event()

    def record(self, numframes: int) -> np.ndarray:
        target_frames = max(1, int(numframes))
        source_frames = max(
            1,
            round(target_frames * self.source_rate / SAMPLE_RATE),
        )
        # A blocking PortAudio read can wait forever when the playback device
        # is idle. Polling keeps Stop responsive and simply produces no VAD
        # frames until Windows has loopback audio available.
        deadline = time.monotonic() + max(0.12, target_frames / SAMPLE_RATE * 2.0)
        while not self.stop_event.is_set():
            available = int(self.stream.get_read_available())  # type: ignore[attr-defined]
            if available >= source_frames:
                break
            if time.monotonic() >= deadline:
                return np.empty(0, dtype=np.float32)
            self.stop_event.wait(0.01)
        if self.stop_event.is_set():
            return np.empty(0, dtype=np.float32)
        raw = self.stream.read(  # type: ignore[attr-defined]
            source_frames,
            exception_on_overflow=False,
        )
        mono = _pcm16_mono(raw, self.channels)
        return _resample_to_length(mono, target_frames)


def _remaining_process_error(process: subprocess.Popen[bytes]) -> str:
    errors = process.stderr
    if errors is None:
        return ""
    return errors.read().decode("utf-8", errors="replace").strip()


def _concise_process_error(detail: str) -> str:
    lines = [line.strip() for line in detail.splitlines() if line.strip()]
    if not lines:
        return "voice helper stopped"
    preferred = next(
        (
            line
            for line in reversed(lines)
            if "Error:" in line or "OSError:" in line
        ),
        lines[-1],
    )
    return preferred[-240:]


def _clean_voice_environment(executable: Path) -> dict[str, str]:
    """Keep Paddle/Qt DLL directories out of the isolated voice child."""

    environment = dict(os.environ)
    windows = Path(environment.get("WINDIR", r"C:\Windows"))
    python_root = Path(sys.base_prefix)
    path_entries = [
        executable.parent,
        python_root,
        windows / "System32",
        windows,
    ]
    environment["PATH"] = os.pathsep.join(str(path) for path in path_entries)
    environment["PYTHONUTF8"] = "1"
    environment["PYTHONIOENCODING"] = "utf-8"
    environment.pop("PYTHONHOME", None)
    environment.pop("PYTHONPATH", None)
    return environment


def _terminate_process(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=1.0)


def _pcm16_mono(raw: bytes, channels: int) -> np.ndarray:
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    channels = max(1, int(channels))
    usable = len(samples) - len(samples) % channels
    if usable <= 0:
        return np.empty(0, dtype=np.float32)
    samples = samples[:usable].reshape(-1, channels)
    return np.ascontiguousarray(samples.mean(axis=1) / 32768.0, dtype=np.float32)


def _resample_to_length(audio: np.ndarray, target_length: int) -> np.ndarray:
    target_length = max(0, int(target_length))
    if target_length == 0 or len(audio) == 0:
        return np.empty(target_length, dtype=np.float32)
    if len(audio) == target_length:
        return np.ascontiguousarray(audio, dtype=np.float32)
    source_positions = np.linspace(0.0, 1.0, len(audio), endpoint=False)
    target_positions = np.linspace(0.0, 1.0, target_length, endpoint=False)
    return np.ascontiguousarray(
        np.interp(target_positions, source_positions, audio),
        dtype=np.float32,
    )


def _complete_frames(audio: np.ndarray) -> list[np.ndarray]:
    usable = len(audio) - len(audio) % FRAME_SAMPLES
    return [
        np.ascontiguousarray(audio[offset : offset + FRAME_SAMPLES])
        for offset in range(0, usable, FRAME_SAMPLES)
    ]


def _is_speech(vad: object, frame: np.ndarray) -> bool:
    pcm = np.clip(frame, -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype(np.int16).tobytes()
    try:
        return bool(vad.is_speech(pcm16, SAMPLE_RATE))  # type: ignore[attr-defined]
    except Exception:
        return False
