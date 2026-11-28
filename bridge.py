"""A per-body bridge. The mind owns the optional desired sound and all decisions."""

import numpy as np
from organ import Mouth, Ear
from memory import VocalMemory


class VocalBridge:
    def __init__(self, gestures, seed=1, *, backend="legacy", **body_options):
        self.gestures = np.array(gestures, dtype=float, copy=True)
        if (
            self.gestures.ndim != 2
            or self.gestures.shape[1] != 8
            or not len(self.gestures)
        ):
            raise ValueError(
                "expected one eight-value mouth drive per legal body action"
            )
        if not np.isfinite(self.gestures).all() or np.any(
            (self.gestures < 0) | (self.gestures > 1)
        ):
            raise ValueError("gesture outside [0,1]")
        if backend == "chimera":
            from chimera_native import ChimeraMouth

            self.mouth = ChimeraMouth(**body_options)
        elif backend == "legacy":
            self.mouth = Mouth(**body_options)
        else:
            raise ValueError("unknown vocal backend")
        self.ear = Ear(self.mouth.rate)
        self.memory = VocalMemory(seed)
        self.heard = np.zeros(22)

    def motor_candidate(self, pick, again, allowed, desired=None):
        return self.memory.motor_candidate(
            pick, again, allowed, self.heard, self.mouth.posture, self.gestures, desired
        )

    def step(self, executed, load=0.0, cut=False):
        if not 0 <= executed < len(self.gestures):
            raise ValueError("unknown executed body command")
        before = self.heard
        pose = self.mouth.posture
        action = self.gestures[executed]
        audio = self.mouth.speak(action, load=load)
        self.heard = self.ear.hear(audio)
        self.memory.record(before, pose, action, self.heard, cut=cut)
        return audio, self.heard.copy(), self.mouth.posture

    def listen(self, audio):
        other = self.ear.hear(audio)
        self.memory.observe_other(other)
        return other
