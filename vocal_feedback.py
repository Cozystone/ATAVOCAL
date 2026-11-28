"""Local sensorimotor correction for a sustained, externally desired vocal gesture."""

import numpy as np


def spectrum(y, rate):
    """Level-independent log energy in sixteen fixed auditory bands."""
    x = y[-(rate // 20) :]
    power = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    edges = np.unique(np.round(np.geomspace(3, min(len(power), 250), 17)).astype(int))
    bands = np.add.reduceat(power[: edges[-1]], edges[:-1]) / np.diff(edges)
    value = np.log(bands + max(np.max(bands) * 1e-5, 1e-12))
    return value - value.mean()


class LocalCorrection:
    """Use paired self-produced posture and sound changes near the current goal."""

    def __init__(self, posture_deltas, sound_deltas):
        # Ridge fit and damped inverse avoid amplifying weak control directions.
        x = np.asarray(posture_deltas)
        y = np.asarray(sound_deltas)
        jac = np.linalg.solve(x.T @ x + 0.0002 * np.eye(x.shape[1]), x.T @ y)
        self.inverse = np.linalg.solve(jac @ jac.T + 3 * np.eye(x.shape[1]), jac)

    def step(self, desired, heard, previous):
        increment = self.inverse @ (desired - heard)
        return np.clip(previous + 0.55 * np.clip(increment, -0.08, 0.08), -0.20, 0.20)
