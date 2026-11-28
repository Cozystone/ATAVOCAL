"""Join simultaneous numeric drives on each spring, then unfold one 0.2 s beat."""

import numpy as np


def blend(targets, stiffness, activation, rest):
    """K x 8 goals/stiffness and K x 20 activations yield continuous 20 x 8 drives."""
    goals = np.asarray(targets, dtype=float)
    k = np.broadcast_to(stiffness, goals.shape)
    envelope = np.asarray(activation, dtype=float)
    if goals.ndim != 2 or goals.shape[1] != 8 or envelope.shape != (len(goals), 20):
        raise ValueError("incompatible gesture or envelope shape")
    weights = np.clip(envelope, 0, 1)[:, :, None] * np.clip(k, 0, 1)[:, None, :]
    total = weights.sum(0)
    weighted = (weights * goals.clip(0, 1)[:, None, :]).sum(0)
    out = np.broadcast_to(rest, (20, 8)).astype(float).copy()
    np.divide(weighted, total, out=out, where=total > 0)
    return out, total.clip(0, 1)
