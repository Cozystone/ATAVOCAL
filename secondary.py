"""Secondary diagnostics registered after initial results."""

import copy
import json
import time
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from threadpoolctl import threadpool_limits
from organ import Ear, Mouth
from memory import VocalMemory


def shape(x):
    bands = x[..., :16]
    return bands - bands.mean(axis=-1, keepdims=True)


def life(seed, **mouth_options):
    rng = np.random.default_rng(seed)
    m = Mouth(**mouth_options)
    e = Ear(m.rate)
    models = [VocalMemory(seed), VocalMemory(seed)]
    heard = np.zeros(22)
    for _ in range(1000):
        a, other = rng.random((2, 8))
        p = m.posture
        y = e.hear(m.speak(a))
        for model, key in zip(models, [a, other]):
            model.record(heard, p, key, y)
        heard = y
    rows = []
    for size in (1.0, 1.2):
        teacher = Mouth(size=size, **mouth_options)
        for trial in range(32):
            inhale = np.full(8, 0.5)
            inhale[0] = 0
            for _ in range(3):
                heard = e.hear(m.speak(inhale))
                teacher.speak(inhale)
            actions = rng.random((24, 8))
            target = rng.random(8)
            for a in (actions, target[None, :]):
                a[:, 0] = 0.82 + 0.16 * a[:, 0]
                a[:, 2] = 0.7 + 0.28 * a[:, 2]
            desired = shape(e.hear(teacher.speak(target)))
            actual = np.array([e.hear(copy.deepcopy(m).speak(a)) for a in actions])
            distances = np.abs(shape(actual) - desired).mean(1)
            picks = []
            for model in models:
                predictions = model.predict(heard, m.posture, actions)
                picks.append(np.abs(shape(predictions) - desired).mean(1).argmin())
            matched = models[0].predict(heard, m.posture, actions[:1])[0]
            self_err = np.abs(matched - actual[0]).mean()
            other_err = np.abs(matched - actual[1]).mean()
            rows.append(
                [
                    size,
                    distances[0],
                    distances.min(),
                    *distances[picks],
                    self_err,
                    other_err,
                ]
            )
            heard = e.hear(m.speak(actions[picks[0]]))
    return rows


def cost():
    blocks = []
    rng = np.random.default_rng(731)
    gestures = rng.random((24, 8))
    schedule = rng.random((180, 8))
    for rate, n in [(16000, 6), (16000, 8), (24000, 12), (48000, 24)]:
        m = Mouth(rate, sections=n)
        e = Ear(rate)
        common = Ear(16000)
        model = VocalMemory()
        heard = np.zeros(22)
        features = []
        times = []
        for a in schedule:
            t = time.perf_counter_ns()
            p = m.posture
            model.motor_candidate(0, True, None, heard, p, gestures, heard)
            now = time.perf_counter_ns()
            samples = m.speak(a)
            y = e.hear(samples)
            mid = time.perf_counter_ns()
            model.record(heard, p, a, y)
            end = time.perf_counter_ns()
            heard = y
            times.append(
                [(now - t) / 1e6, (mid - now) / 1e6, (end - mid) / 1e6, (end - t) / 1e6]
            )
            features.append(common.hear(resample_poly(samples, 16000, rate)))
        blocks.append(
            (
                features,
                dict(
                    rate=rate,
                    sections=n,
                    p95_ms=np.percentile(times[10:], 95, axis=0).tolist(),
                ),
            )
        )
    return [
        dict(**info, common_ear_mae=float(np.abs(np.array(f) - blocks[-1][0]).mean()))
        for f, info in blocks
    ]


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        rows = {s: life(s) for s in (611, 612, 613)}
        costs = cost()
    Path("secondary.json").write_text(
        json.dumps(dict(rows=rows, cost=costs), separators=(",", ":")) + "\n"
    )
    for size in (1.0, 1.2):
        a = np.array([r for rr in rows.values() for r in rr if r[0] == size])
        v = a.mean(0)
        print(
            size,
            (v[1] - v[3:5]) / (v[1] - v[2]),
            np.mean((a[:, 5] < a[:, 6]) + 0.5 * (a[:, 5] == a[:, 6])),
        )
    print(costs)
