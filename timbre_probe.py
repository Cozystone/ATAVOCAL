"""External instrument checks. No language labels or score enters the organ."""

import hashlib
import json
import time
import wave
from pathlib import Path
import numpy as np
from scipy.linalg import solve_toeplitz
from scipy.signal import correlate, find_peaks, resample_poly, sosfilt, butter
from threadpoolctl import threadpool_limits
from organ import Mouth
from secondary import life

RATE = 24000
OUT = Path("timbre_samples")
NAMES = ("previous", "resonant")


def body(name):
    return Mouth(rate=RATE, shaped=True, resonant=name == "resonant")


def melody():
    t = np.arange(480) / 100
    # A single breath, from aperiodic airflow to three voiced plateaus.
    f = np.interp(
        t,
        [0, 1.1, 1.6, 2.1, 2.6, 3, 3.45, 4.1, 4.6],
        [146, 146, 154, 154, 205, 205, 262, 262, 235],
    )
    f += np.sin(2 * np.pi * 5.2 * t) * np.clip(t - 3.4, 0, 1) * 4
    return np.column_stack(
        (
            np.interp(
                t,
                [0, 0.1, 0.3, 1.1, 3.7, 4.45, 4.75],
                [0.5, 0.55, 0.79, 0.77, 0.77, 0.76, 0.43],
            ),
            np.sqrt((f - 85) / 245),
            np.interp(t, [0, 1, 1.6, 4.45, 4.75], [0, 0, 0.98, 0.98, 0.35]),
            0.53 + 0.26 * np.sin(2 * t),
            0.55 + 0.33 * np.sin(2.3 * t - 0.9),
            0.44 + 0.31 * np.cos(2 * t),
            0.31 + 0.22 * np.cos(3 * t),
            0.12 + 0.05 * np.sin(t),
        )
    )


def render(name, score, stiffness=0.76):
    b = body(name)
    return np.concatenate([b.speak(g, stiffness) for g in score.reshape(-1, 20, 8)])


def wav(name, y, gain):
    pcm = np.rint(np.clip(y * gain, -1, 1) * 32767).astype("<i2").tobytes()
    with wave.open(str(OUT / name), "wb") as f:
        f.setparams((1, 2, RATE, 0, "NONE", ""))
        f.writeframes(pcm)
    return hashlib.sha256(pcm).hexdigest()


def pitch(y):
    x = y.astype(float) - y.mean()
    c = correlate(x, x, method="fft")[len(x) - 1 :]
    lo, hi = RATE // 360, RATE // 90
    peaks = find_peaks(c[lo:hi])[0] + lo
    if not len(peaks) or c[0] < 1e-10:
        return 0.0, 0.0
    p = peaks[np.flatnonzero(c[peaks] >= 0.92 * np.max(c[peaks]))[0]]
    return float(RATE / p), float(c[p] / c[0])


def at(y, start, end):
    frames = [
        pitch(y[int(t * RATE) : int(t * RATE) + 1200])
        for t in np.arange(start, end, 0.02)
    ]
    return np.median(frames, axis=0).tolist()


def formants(y):
    x = resample_poly(y, 1, 3)
    x = np.r_[x[0], x[1:] - 0.94 * x[:-1]] * np.hamming(len(x))
    c = correlate(x, x, method="fft")[len(x) - 1 :][:13]
    roots = np.roots(np.r_[1, -solve_toeplitz(c[:-1], c[1:])])
    f = np.angle(roots) * 8000 / (2 * np.pi)
    bw = -np.log(np.abs(roots)) * 8000 / np.pi
    return sorted(f[(f > 160) & (f < 3900) & (bw < 550)].tolist())[:3]


def probes(name):
    vowels = []
    for jaw, front, height, lip in [
        (0.18, 0.95, 0.90, 0.05),
        (0.95, 0.42, 0.13, 0.05),
        (0.22, 0.10, 0.8, 0.83),
    ]:
        g = np.array([0.84, 0.37, 0.98, jaw, front, height, lip, 0.04])
        y = render(name, np.tile(g, (60, 1)))
        vowels.append(formants(y[-2400:]))
    stops = []
    clips = []
    for delay in [10, 80]:
        for tension in [0.39, 0.73]:
            g = np.tile([0.86, tension, 0.0, 0.57, 0.52, 0.35, 1.0, 0.02], (80, 1))
            g[30:, 6] = 0.08
            g[30 + delay // 10 :, 2] = 0.98
            y = render(name, g, 1.0)
            clips.extend([y, np.zeros(RATE // 8)])
            # Strongest high-frequency RMS rise in search window around lip release.
            hp = sosfilt(butter(3, 2500, fs=RATE, btype="high", output="sos"), y)
            energy = np.sqrt(np.mean(hp.reshape(-1, 120) ** 2, axis=1))
            release = (52 + np.argmax(np.diff(energy)[52:71]) + 1) * 5
            onset = None
            for ms in range(release, 550, 5):
                tones = [
                    pitch(y[(ms + i) * 24 : (ms + i + 30) * 24])[1] for i in (0, 5)
                ]
                if min(tones) > 0.52:
                    onset = ms
                    break
            stops.append(
                dict(
                    drive_delay=delay,
                    tension=tension,
                    release_ms=int(release),
                    acoustic_delay_ms=None if onset is None else int(onset - release),
                    stable_f0=at(y, 0.55, 0.64)[0],
                )
            )
    return vowels, stops, np.concatenate(clips)


def run():
    OUT.mkdir(exist_ok=True)
    score = melody()
    waves = [render(k, score) for k in NAMES]
    gain = 0.92 / max(float(np.max(np.abs(x))) for x in waves)
    data = {}
    rows = {}
    for name, y in zip(NAMES, waves):
        vowels, stops, clip = probes(name)
        data[name] = dict(
            digest=wav(name + ".wav", y, gain),
            whisper=at(y, 0.35, 0.9),
            voiced=[at(y, a, b) for a, b in [(1.75, 2.03), (2.73, 2.95), (3.62, 4.0)]],
            formants=vowels,
            stops=stops,
        )
        wav(name + "_stops.wav", clip, 1.0)
        rows[name] = [
            life(seed, shaped=True, resonant=name == "resonant")
            for seed in (811, 812, 813)
        ]
        for size in (1.0, 1.2):
            r = np.array(
                [t for block in rows[name] for t in block if t[0] == size]
            ).mean(0)
            data[name][f"shape_{size}"] = ((r[1] - r[3:5]) / (r[1] - r[2])).tolist()
    costs = {n: [] for n in NAMES}
    cpu = {n: [] for n in NAMES}
    for rep in range(8):
        for n in (NAMES if rep % 2 == 0 else NAMES[::-1]):
            m = body(n)
            a = score.reshape(-1, 20, 8)
            m.speak(a[0])
            t = time.process_time_ns()
            for _ in range(8):
                for g in a:
                    start = time.perf_counter_ns()
                    m.speak(g)
                    costs[n].append((time.perf_counter_ns() - start) / 1e6)
            cpu[n].append((time.process_time_ns() - t) / 1e6 / (8 * len(a) * 0.2))
    for n in NAMES:
        data[n]["block_ms"] = np.percentile(costs[n], [50, 95]).tolist()
        data[n]["cpu_ms_per_second"] = float(np.mean(cpu[n]))
    print(json.dumps(data, indent=2))
    Path("timbre_results.json").write_text(
        json.dumps(
            dict(summary=data, matched_gain=gain, shape_trials=rows, cpu=cpu),
            separators=(",", ":"),
        )
        + "\n"
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
