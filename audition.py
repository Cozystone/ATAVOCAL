"""Playable study: teacher, predicted gesture, fallback. Identical gain for all."""

import copy
import wave
import numpy as np
from threadpoolctl import threadpool_limits
from organ import Mouth, Ear
from memory import VocalMemory


def main():
    rng = np.random.default_rng(720)
    mouth = Mouth(shaped=True)
    teacher = Mouth(size=1.2, shaped=True)
    ear = Ear(mouth.rate)
    brain = VocalMemory()
    heard = np.zeros(22)
    for _ in range(1000):
        a = rng.random(8)
        pose = mouth.posture
        y = ear.hear(mouth.speak(a))
        brain.record(heard, pose, a, y)
        heard = y
    blocks = []
    for _ in range(8):
        inhale = np.full(8, 0.5)
        inhale[0] = 0
        for _ in range(3):
            heard = ear.hear(mouth.speak(inhale))
            teacher.speak(inhale)
        actions = rng.random((24, 8))
        target = rng.random(8)
        actions[:, 0] = 0.8 + 0.2 * actions[:, 0]
        target[0] = 0.9
        target[2] = 0.9
        example = teacher.speak(target)
        goal = ear.hear(example)
        fallback = copy.deepcopy(mouth).speak(actions[0])
        idx = brain.motor_candidate(0, True, None, heard, mouth.posture, actions, goal)
        reply = mouth.speak(actions[idx])
        heard = ear.hear(reply)
        silence = np.zeros(1600)
        blocks.extend([example, silence, reply, silence, fallback, np.zeros(5600)])
    with wave.open("imitation.wav", "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes((np.concatenate(blocks) * 30000).astype("<i2").tobytes())


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
