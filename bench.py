"""External CPU assessor. The oracle, demonstrations and files live here only."""

import copy
import hashlib
import json
import platform
import time
import wave
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from organ import Mouth, Ear
from memory import VocalMemory


def mae(a, b):
    return float(np.abs(a - b).mean())


def test_life(seed):
    rng = np.random.default_rng(seed)
    shuffled_rng = np.random.default_rng(seed + 1000)
    mouth = Mouth()
    ear = Ear(mouth.rate)
    learners = [VocalMemory(seed), VocalMemory(seed)]
    current = np.zeros(22)
    mean = np.zeros(22)
    errors = []
    for t in range(1100):
        a = rng.random(8)
        prior = mouth.posture
        y = ear.hear(mouth.speak(a))
        if t < 1000:
            for model, key in zip(learners, (a, shuffled_rng.random(8))):
                model.record(current, prior, key, y)
            mean += (y - mean) / (t + 1)
        else:
            errors.append(
                [mae(model.predict(current, prior, a)[0], y) for model in learners]
                + [mae(current, y), mae(mean, y)]
            )
        current = y
    trials = []
    for size in (1.0, 1.2):
        teacher = Mouth(size=size)
        for trial in range(24):
            # Independently sampled teacher gesture; do not reveal it to the observer.
            desired = ear.hear(teacher.speak(rng.random(8)))
            for model in learners:
                model.observe_other(desired)
            actions = rng.random((24, 8))
            indices = [
                model.motor_candidate(
                    0, True, None, current, mouth.posture, actions, desired
                )
                for model in learners
            ]
            distances = [
                mae(ear.hear(copy.deepcopy(mouth).speak(a)), desired) for a in actions
            ]
            trials.append(
                [size, distances[0], min(distances), *(distances[i] for i in indices)]
            )
            # Carry on from the actual chosen movement, without training on test outcomes.
            current = ear.hear(mouth.speak(actions[indices[0]]))
    return dict(
        seed=seed,
        errors=errors,
        trials=trials,
        own=learners[0].direct,
        heard=learners[0].heard_count,
    )


def resources():
    result = []
    rng = np.random.default_rng(12)
    controls = rng.random((120, 8))
    for rate, n in [(16000, 6), (16000, 8), (24000, 12), (48000, 24)]:
        m = Mouth(rate, sections=n)
        e = Ear(rate)
        m.speak(controls[0])  # warm compiler before timing
        times = []
        features = []
        for a in controls:
            start = time.perf_counter_ns()
            features.append(e.hear(m.speak(a)))
            times.append((time.perf_counter_ns() - start) * 1e-6)
        result.append(
            dict(
                rate=rate,
                sections=n,
                p95_ms=np.percentile(times, 95),
                mean_ms=np.mean(times),
                rms_feature=float(np.sqrt(np.mean(np.square(features)))),
                feature=np.mean(features, axis=0).tolist(),
            )
        )
    return result


def demo():
    m = Mouth(24000)
    audio = []
    for beat in range(25):
        t = (np.arange(20) + beat * 20) / 100
        goal = np.stack(
            (
                0.70 + 0.24 * np.sin(3 * t),
                0.48 + 0.36 * np.sin(4 * t),
                0.66 + 0.33 * np.sin(2 * t),
                0.45 + 0.4 * np.sin(7 * t),
                0.5 + 0.34 * np.sin(3 * t),
                0.62 + 0.3 * np.cos(5 * t),
                np.clip(0.45 + 0.64 * np.sin(15 * t), 0, 1),
                0.35 + 0.3 * np.cos(4 * t),
            ),
            1,
        )
        audio.append(m.speak(goal, stiffness=0.8))
    pcm = (np.concatenate(audio) * 30000).astype("<i2").tobytes()
    with wave.open("sample.wav", "wb") as wav:
        wav.setparams((1, 2, m.rate, 0, "NONE", ""))
        wav.writeframes(pcm)
    return hashlib.sha256(pcm).hexdigest()


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        lives = [test_life(s) for s in (511, 512, 513)]
        bench = resources()
        digest = demo()
    out = dict(
        cpu=platform.processor(),
        watts=None,
        lives=lives,
        resources=bench,
        demo_pcm_sha256=digest,
    )
    Path("results.json").write_text(json.dumps(out, separators=(",", ":")) + "\n")
    for life in lives:
        print(life["seed"], np.mean(life["errors"], axis=0))
        for size in (1, 1.2):
            rows = np.array([r for r in life["trials"] if r[0] == size]).mean(0)
            print(size, (rows[1] - rows[3:]) / (rows[1] - rows[2]))
    print([(r["rate"], r["sections"], round(r["p95_ms"], 3)) for r in bench])
