"""A/B performance and motor-clock checks. No text enters the body."""

import json
import time
from pathlib import Path
import numpy as np
from scipy.io.wavfile import write
from scipy.stats import qmc
from gesture_clock import GestureClock
from vowels import RATE, command, sentence_score, acoustics, pitch, level
from organ import Mouth

OUT = Path("tempo_samples")


def play(drives, tempo, new=True):
    mouth = Mouth(rate=RATE, clear=True, articulate=new)
    clock = GestureClock(drives)
    audio = []
    cost = []
    while not clock.done:
        speed = tempo(clock.position / len(drives)) if callable(tempo) else tempo
        t = time.perf_counter_ns()
        frames = clock.take(speed)
        wave = mouth.speak_frames(frames, 0.94 if new else 0.82)
        cost.append((time.perf_counter_ns() - t) / 1e6)
        audio.append(wave)
    return np.concatenate(audio), cost


def write_audio(name, y):
    y = level(y)
    if np.max(abs(y)) >= 1:
        raise ValueError("clipping")
    write(OUT / (name + ".wav"), RATE, np.rint(y * 32767).astype("<i2"))


def steady(p):
    mouth = Mouth(rate=RATE, articulate=True)
    g = command(p)
    mouth.speak(g)
    return np.r_[mouth.speak(g), mouth.speak(g)]


def main():
    OUT.mkdir(exist_ok=True)
    old = np.array(
        json.loads(Path("vowel_results.json").read_text(encoding="utf8"))["new_poses"]
    )
    poses = old.copy()
    # Only the test performer's motor score has vowel targets. Open the range
    # of the close back vowel and the mid back vowel while preserving pitch.
    candidates = (
        qmc.Sobol(4, scramble=True, seed=328).random_base2(10)
        * [0.88, 0.96, 0.83, 0.94]
        + 0.01
    )
    formants = np.array([acoustics(steady(p)) for p in candidates])
    for i, target in [(3, [430, 750]), (4, [285, 980])]:
        distance = np.linalg.norm(np.log(formants / target), axis=1)
        poses[i] = candidates[np.nanargmin(distance)]
    report = {"poses": poses.tolist()}
    for tag, new, pp in [("previous", False, old), ("new", True, poses)]:
        score = sentence_score(pp)
        for name, speed in [
            ("slow", 0.75),
            ("normal", 1.0),
            ("fast", 1.45),
            ("changing", lambda phase: 0.72 + 0.85 * phase),
        ]:
            y, _ = play(score, speed, new)
            write_audio(tag + "_" + name, y)
            report[tag + "_" + name + "_s"] = len(y) / RATE
        # Compare steady-vowel formants and pitch from the actual waveform.
        measurements = []
        for p in pp:
            y, _ = play(np.repeat(command(p)[None], 60, axis=0), 1.0, new)
            measurements.append([*acoustics(y), pitch(y[6000:8400])[0]])
        report[tag + "_F1_F2_F0"] = measurements
        # Same pitch drive at three rates; measure the body, not file metadata.
        report[tag + "_tempo_f0"] = [
            pitch(
                play(np.repeat(command(pp[0])[None], 60, axis=0), speed, new)[0][
                    4800:7200
                ]
            )[0]
            for speed in (0.75, 1.0, 1.45)
        ]
    counts = {k: [] for k in ("previous", "new")}
    for r in range(20):
        for tag in (("new", "previous") if r % 2 else ("previous", "new")):
            _, cost = play(
                sentence_score(poses if tag == "new" else old), 1.0, tag == "new"
            )
            counts[tag].extend(cost[:-1])
    report["p95_ms_per_200ms"] = {k: np.percentile(v, 95) for k, v in counts.items()}
    # Test-only blind order. New motor calibration, not new human results.
    order = np.random.default_rng(8062).permutation(5)
    report["blind_order"] = order.tolist()
    write_audio(
        "blind_vowels",
        np.concatenate([np.r_[level(steady(poses[i])), np.zeros(4800)] for i in order]),
    )
    Path("tempo_results.json").write_text(json.dumps(report, indent=2, default=float))
    print(report)


if __name__ == "__main__":
    main()
