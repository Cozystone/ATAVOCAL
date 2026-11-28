"""Matched-duration phrasing experiment. All edits are performer-side motor drives."""

import json
from pathlib import Path
import numpy as np
from scipy.io.wavfile import read
from tempo_probe import play, write_audio, OUT
from vowels import sentence_score, RATE


def phrased_score(poses):
    score = sentence_score(poses)
    # Split at authored gesture boundaries, ignoring continuous pitch.
    boundaries = np.where(np.any(np.diff(score[:, 2:], axis=0) != 0, axis=1))[0] + 1
    groups = np.split(score, boundaries)
    if len(groups) != 20:
        raise ValueError("reference performance score has changed")
    parts = [g[0].copy() for g in groups]
    lengths = np.array([len(g) for g in groups])

    # Carry tongue closure/release into the following vowel before rounding its lips.
    parts[3][2:8] = [0.54, 0.035, 0.46, 1.0, 0.025, 0.01]
    # Make the two rounded vowels continuous through the brief tongue-front glide.
    parts[7][6] = 0.51
    # A short apical contact, an unrounded nucleus, then a longer final contact.
    parts[9][3:8] = [0.05, 0.94, 1.0, 0.04, 0.025]
    parts[10][3:8] = [0.15, 0.38, 0.51, 0.03, 0.045]
    parts[11][3:8] = [0.09, 0.87, 0.995, 0.03, 0.06]
    # Let the fricated transition flow directly into the following vowel.
    parts[14][3:8] = [0.12, 0.80, 0.984, 0.07, 0.02]
    lengths[[6, 7, 8]] += [3, -6, 3]
    lengths[[9, 10, 11]] += [-1, 0, 1]
    lengths[[14, 15, 16]] += [0, -5, 5]
    lengths[[17, 18]] += [-5, 5]
    result = np.repeat(np.array(parts), lengths, axis=0)
    # Preserve the original absolute pitch trajectory across the entire sentence.
    result[:, 1] = score[:, 1]
    start = sum(lengths[:4])
    result[start : start + 4, 6] = np.linspace(0.05, parts[4][6], 4)
    return result


if __name__ == "__main__":
    poses = np.array(json.loads(Path("tempo_results.json").read_text())["poses"])
    prev = sentence_score(poses)
    now = phrased_score(poses)
    np.testing.assert_array_equal(prev[:, 1], now[:, 1])
    for name, speed in [("normal", 1.0), ("fast", 1.45)]:
        baseline, _ = play(prev, speed)
        revised, _ = play(now, speed)
        write_audio("phrased_" + name, revised)
        rate, existing = read(OUT / ("new_" + name + ".wav"))
        from vowels import level

        np.testing.assert_array_equal(
            existing, np.rint(level(baseline) * 32767).astype("<i2")
        )
        assert (
            rate == RATE
            and len(baseline) == len(revised)
            and np.isfinite(revised).all()
        )
        print(name, len(revised) / rate, "s")
