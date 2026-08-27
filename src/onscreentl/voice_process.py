"""Run WASAPI, VAD, and Whisper away from Qt/Paddle native libraries."""

from __future__ import annotations

import json
import sys
import time

from .audio import VoiceCaptionService


def _send(event_type: str, text: str) -> None:
    print(
        json.dumps({"type": event_type, "text": text}, ensure_ascii=True),
        flush=True,
    )


def main() -> int:
    language = sys.argv[1] if len(sys.argv) > 1 else "zh"
    model = sys.argv[2] if len(sys.argv) > 2 else "base"
    service = VoiceCaptionService(
        language,
        model,
        status_callback=lambda message: _send("status", message),
        isolated=False,
    )
    service.start()
    try:
        while not service._stop_event.is_set():
            transcript = service.take_next()
            if transcript is None:
                time.sleep(0.03)
                continue
            _send("transcript", transcript.text)
    finally:
        service.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
