"""Continuous, optional coordination over a caller's CHIMERA motor trajectory."""

import numpy as np


def phonation(base, *, pressure=0.0, contact=0.0, resonance=0.0):
    """Signed unit efforts relative to base. Zero is identity; gate and F0 stay free."""
    x = np.asarray(base, dtype=float)
    efforts = np.array([pressure, contact, resonance])
    if x.shape[-1:] != (30,) or not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
        raise ValueError("expected normalized 30-channel motor frame(s)")
    if not np.isfinite(efforts).all() or np.any(abs(efforts) > 1):
        raise ValueError("expected efforts in [-1,1]")
    y = x.copy()

    def move(axis, amount):
        v = x[..., axis]
        y[..., axis] = v + amount * ((1 - v) if amount >= 0 else v)

    move(19, 0.6 * pressure)
    move(20, -0.92 * contact)  # posterior leak
    move(21, 0.80 * contact)  # glottal tension
    move(28, 0.48 * contact)  # pulse closure edge
    move(13, 0.68 * resonance)  # epilaryngeal narrowing
    move(12, 0.28 * resonance)  # larynx position
    return y
