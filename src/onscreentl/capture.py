from __future__ import annotations

from typing import Any

import numpy as np


class ScreenCapture:
    """Small DXcam wrapper that keeps version-specific calls in one place."""

    def __init__(self, monitor_index: int = 0) -> None:
        import dxcam

        self._camera: Any = dxcam.create(
            output_idx=monitor_index,
            output_color="BGR",
        )

    def grab(self, region: tuple[int, int, int, int]) -> np.ndarray | None:
        try:
            return self._camera.grab(region=region, new_frame_only=False)
        except TypeError:
            return self._camera.grab(region=region)

    def close(self) -> None:
        if self._camera is not None:
            self._camera.release()
            self._camera = None


def frame_difference(previous: np.ndarray | None, current: np.ndarray) -> float:
    """Return an inexpensive mean pixel difference on a small sampled grid."""

    if previous is None or previous.shape != current.shape:
        return float("inf")
    y_step = max(1, current.shape[0] // 48)
    x_step = max(1, current.shape[1] // 64)
    old = previous[::y_step, ::x_step].astype(np.int16, copy=False)
    new = current[::y_step, ::x_step].astype(np.int16, copy=False)
    return float(np.abs(new - old).mean())
