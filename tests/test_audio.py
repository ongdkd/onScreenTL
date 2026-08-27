from __future__ import annotations

from io import BytesIO

import numpy as np

from onscreentl.audio import (
    FRAME_SAMPLES,
    VoiceCaptionService,
    VoiceTranscript,
    _WasapiRecorder,
    _complete_frames,
    _mono_float32,
    _pcm16_mono,
    _resample_to_length,
)
from onscreentl.models import CaptureRegion, TranslationZone
from onscreentl.pipeline.dialogue import (
    DialoguePriority,
    preferred_dialogue_zone,
    voice_overlay_box,
)


def _zone(
    mode: str = "dialogue",
    *,
    fixed: bool = True,
    enabled: bool = True,
) -> TranslationZone:
    return TranslationZone(
        CaptureRegion(10, 20, 600, 120, 0, 0, 1200, 240),
        mode,
        "Area",
        enabled,
        fixed,
    )


def test_fixed_dialogue_zone_wins_over_temporary_detection() -> None:
    zones = [_zone(fixed=False), _zone(mode="quest"), _zone(fixed=True)]

    assert preferred_dialogue_zone(zones) == 2
    assert preferred_dialogue_zone(zones, [True, True, False]) == 0


def test_disabled_or_non_dialogue_zones_do_not_receive_voice() -> None:
    assert preferred_dialogue_zone([_zone(enabled=False), _zone(mode="ui")]) is None


def test_voice_priority_temporarily_suppresses_ocr() -> None:
    priority = DialoguePriority(hold_seconds=4.0)
    priority.note_voice(1, 10.0)

    assert priority.ocr_allowed(1, 13.9) is False
    assert priority.voice_expired(1, 13.9) is False
    assert priority.ocr_allowed(1, 14.0) is True
    assert priority.voice_expired(1, 14.0) is True


def test_voice_overlay_uses_a_subtitle_height_anchor() -> None:
    assert voice_overlay_box(_zone()) == (0, 192, 1200, 240)


def test_audio_is_downmixed_and_split_into_complete_vad_frames() -> None:
    stereo = np.column_stack(
        (
            np.ones(FRAME_SAMPLES * 2 + 7, dtype=np.float32),
            np.zeros(FRAME_SAMPLES * 2 + 7, dtype=np.float32),
        )
    )

    mono = _mono_float32(stereo)
    frames = _complete_frames(mono)

    assert np.allclose(mono, 0.5)
    assert len(frames) == 2
    assert all(len(frame) == FRAME_SAMPLES for frame in frames)


def test_wasapi_pcm_is_downmixed_and_resampled_for_vad() -> None:
    stereo = np.column_stack(
        (
            np.full(480, 16384, dtype=np.int16),
            np.zeros(480, dtype=np.int16),
        )
    )

    mono = _pcm16_mono(stereo.tobytes(), 2)
    resampled = _resample_to_length(mono, 160)

    assert len(resampled) == 160
    assert np.allclose(resampled, 0.25, atol=0.001)


def test_wasapi_recorder_uses_only_available_loopback_frames() -> None:
    class Stream:
        def get_read_available(self) -> int:
            return 1_440

        def read(self, frames: int, *, exception_on_overflow: bool) -> bytes:
            assert frames == 1_440
            assert exception_on_overflow is False
            stereo = np.zeros((frames, 2), dtype=np.int16)
            return stereo.tobytes()

    recorder = _WasapiRecorder(Stream(), 48_000, 2)

    assert recorder.record(480).shape == (480,)


def test_voice_service_delivers_transcripts_in_order() -> None:
    service = VoiceCaptionService("ch", "base")
    service._transcripts.put(VoiceTranscript("第一句", 1.0))
    service._transcripts.put(VoiceTranscript("第二句", 2.0))

    assert service.take_next() == VoiceTranscript("第一句", 1.0)
    assert service.take_next() == VoiceTranscript("第二句", 2.0)
    assert service.take_next() is None


def test_voice_service_reconnects_after_stale_wasapi_device(
    monkeypatch,
) -> None:
    statuses: list[str] = []

    class StopEvent:
        stopped = False

        def is_set(self) -> bool:
            return self.stopped

        def set(self) -> None:
            self.stopped = True

        def wait(self, _seconds: float) -> bool:
            return self.stopped

    class Process:
        def __init__(self, output: bytes, error: bytes = b"") -> None:
            self.stderr = BytesIO(error)
            self.stdout = BytesIO(output)
            self.returncode: int | None = None

        def poll(self) -> int | None:
            return self.returncode

        def terminate(self) -> None:
            self.returncode = 0

        def kill(self) -> None:
            self.returncode = -1

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            self.returncode = self.returncode if self.returncode is not None else 0
            return self.returncode

    processes = [
        Process(b"", b"OSError: [Errno -9996] Invalid device\n"),
        Process(
            b'{"type":"status","text":"Voice-first dialogue is listening through WASAPI (Game [Loopback])"}\n'
        ),
    ]

    service = VoiceCaptionService("ch")
    service._stop_event = StopEvent()  # type: ignore[assignment]
    service._status_callback = lambda message: (
        statuses.append(message),
        service._stop_event.set()
        if "listening through WASAPI" in message
        else None,
    )
    monkeypatch.setattr(
        service,
        "_start_voice_process",
        lambda: processes.pop(0),
    )

    service._voice_process_loop()

    assert not processes
    assert any("restarting" in status for status in statuses)
    assert any("listening through WASAPI" in status for status in statuses)
