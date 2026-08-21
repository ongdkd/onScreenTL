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
    """Return a change score that notices both broad and localized updates."""

    if previous is None or previous.shape != current.shape:
        return float("inf")
    y_step = max(1, current.shape[0] // 96)
    x_step = max(1, current.shape[1] // 128)
    old = previous[::y_step, ::x_step].astype(np.int16, copy=False)
    new = current[::y_step, ::x_step].astype(np.int16, copy=False)
    difference = np.abs(new - old)
    if difference.ndim == 3:
        difference = difference.mean(axis=2)
    broad_score = float(difference.mean())

    # A subtitle can occupy only a tiny fraction of a large capture area. A
    # global mean can miss it completely, so also inspect compact screen tiles.
    height, width = difference.shape[:2]
    block_height = max(1, (height + 11) // 12)
    block_width = max(1, (width + 15) // 16)
    pad_height = (-height) % block_height
    pad_width = (-width) % block_width
    padded = np.pad(
        difference,
        ((0, pad_height), (0, pad_width)),
        mode="edge",
    )
    rows = padded.shape[0] // block_height
    columns = padded.shape[1] // block_width
    block_means = padded.reshape(
        rows,
        block_height,
        columns,
        block_width,
    ).mean(axis=(1, 3))
    localized_score = float(block_means.max()) * 0.25
    return max(broad_score, localized_score)
