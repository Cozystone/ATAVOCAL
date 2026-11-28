"""A single individual's bounded online auditory forward model."""

import numpy as np


class VocalMemory:
    def __init__(self, seed=1):
        self.proj = np.random.default_rng(seed).normal(0, 0.55, (39, 96))
        self.phase = np.random.default_rng(seed + 1).uniform(0, 2 * np.pi, 96)
        self.w = np.zeros((136, 22))
        self.precision = np.eye(136) * 12
        self.direct = 0
        self.heard = np.zeros(22)
        self.heard_count = 0

    def features(self, ear, posture, gestures):
        gs = np.atleast_2d(gestures)
        x = np.column_stack(
            (
                np.broadcast_to(ear, (len(gs), 22)),
                np.broadcast_to(posture, (len(gs), 9)),
                gs,
            )
        )
        return np.column_stack(
            (np.ones(len(gs)), x, np.cos(x @ self.proj + self.phase))
        )

    def predict(self, ear, posture, gestures):
        return self.features(ear, posture, gestures) @ self.w

    def record(self, ear, posture, executed, actual, cut=False):
        if cut:
            return
        f = self.features(ear, posture, executed)[0]
        pf = self.precision @ f
        gain = pf / (1 + f @ pf)
        self.w += np.outer(gain, actual - f @ self.w)
        self.precision -= np.outer(gain, pf)
        self.direct += 1

    def observe_other(self, heard):
        self.heard[:] = heard
        self.heard_count += 1

    def motor_candidate(
        self, pick, again, allowed, ear, posture, gestures, desired=None
    ):
        if not again or desired is None or not self.direct:
            return pick
        error = np.abs(self.predict(ear, posture, gestures) - desired).mean(1)
        if allowed is not None:
            error = np.where(allowed, error, np.inf)
        best = int(error.argmin())
        return best if error[best] < error[pick] else pick
