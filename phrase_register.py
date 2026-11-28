"""Blind listening trial; the source and JSON report contain the answer key."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.io.wavfile import read, write
from pair_probe import gestures, motor
from phonation import phonation


def quiet_intervals(x, rate):
    step = rate // 100
    frames = x[: len(x) // step * step].reshape(-1, step)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    loud = np.flatnonzero(rms > rms.max() * 0.032)
    gaps = np.diff(loud) - 1
    return [int(n * 10) for n in gaps if n >= 3]


def run(cli):
    text = "마당에 작은 의자가 있다"
    notes = [55, 57, 55, 59, 57, 55, 54, 55, 52, 50]
    assert len(text.replace(" ", "")) == len(notes)
    with tempfile.TemporaryDirectory() as folder:
        d = Path(folder)
        score = d / "score.json"
        ref = d / "original.wav"
        tele = d / "track.tele"
        score.write_text(
            json.dumps(
                dict(
                    lyrics=text,
                    notes=[[p, 1] for p in notes],
                    bpm=205,
                    vibrato=0,
                    t0=0.12,
                )
            ),
            encoding="utf8",
        )
        subprocess.run(
            [cli, "render", "notes", str(score), str(ref), "male", "--tele", str(tele)],
            check=True,
            capture_output=True,
        )
        rate, original = read(ref)
        base, hop = gestures(tele)
    active = np.flatnonzero(base[:, -1] > 0.15)
    u = np.clip((np.arange(len(base)) - active[0]) / (active[-1] - active[0]), 0, 1)
    # Smoothstep across the entire utterance, independent of Hangul or boundaries.
    weight = 0.72 * (2 * u * u * (3 - 2 * u) - 1)
    swept = np.stack([phonation(frame, contact=w) for frame, w in zip(base, weight)])
    unchanged = [j for j in range(30) if j not in (20, 21, 28)]
    np.testing.assert_array_equal(base[:, unchanged], swept[:, unchanged])
    signals = {
        "reference": original.astype(float) / 32768,
        "neutral": motor(base, hop, len(original)),
        "sweep": motor(swept, hop, len(original)),
    }
    records = {}
    for name, route in zip(
        "ABC", np.random.default_rng(74203).permutation(list(signals))
    ):
        y = signals[route]
        y = 0.07 * y / np.sqrt(np.mean(y * y))
        assert np.isfinite(y).all() and np.max(np.abs(y)) < 1
        write(
            Path("tempo_samples") / f"phrase_register_{name}.wav",
            rate,
            np.rint(y * 32767).astype("<i2"),
        )
        records[name] = dict(route=route, quiet_ms=quiet_intervals(y, rate))
    Path("phrase_register_results.json").write_text(
        json.dumps(
            dict(seconds=len(original) / rate, answer=text, clips=records),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf8",
    )
    print(len(original) / rate, records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cli")
    run(p.parse_args().cli)
