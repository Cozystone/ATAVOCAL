"""Advance an arbitrary numeric motor trajectory on the body's real-time clock."""

import math
import numpy as np


class GestureClock:
    def __init__(self, drives):
        self.drives = np.asarray(drives, dtype=float).copy()
        if self.drives.ndim != 2 or self.drives.shape[1] != 8 or not len(self.drives):
            raise ValueError("expected a nonempty numeric motor trajectory")
        if not np.isfinite(self.drives).all():
            raise ValueError("nonfinite motor trajectory")
        self.position = 0.0

    @property
    def done(self):
        return self.position >= len(self.drives)

    def take(self, tempo=1.0, frames=20):
        """Changing tempo affects only future movement. Zero holds the current pose."""
        if (
            not math.isfinite(tempo)
            or tempo < 0
            or not isinstance(frames, int)
            or frames < 1
        ):
            raise ValueError(
                "expected finite nonnegative tempo and positive frame count"
            )
        positions = self.position + tempo * np.arange(frames)
        positions = positions[positions < len(self.drives)]
        left = positions.astype(int)
        right = np.minimum(left + 1, len(self.drives) - 1)
        part = (positions - left)[:, None]
        self.position = min(len(self.drives), self.position + len(positions) * tempo)
        return self.drives[left] * (1 - part) + self.drives[right] * part
