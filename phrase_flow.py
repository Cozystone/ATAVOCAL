"""Phrase a continuous motor track. No transcript or boundary labels enter the transform."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.io.wavfile import read, write
from pair_probe import gestures, motor


def connected(track, heard_rms):
    result = track.copy()
    active = np.flatnonzero(track[:, -1] > 0.15)
    if len(active) < 4:
        return result
    start, end = active[0], active[-1] + 1
    x = track[start:end]
    # Retain short closures and transitions, take time from static note holds.
    change = np.sqrt(
        np.mean(np.diff(x[:, :17], axis=0, prepend=x[:1, :17]) ** 2, axis=1)
    )
    cost = 0.82 + np.minimum(0.8, 6 * gaussian_filter1d(change, 1))
    # Quiet intervals measured on the previous rendition can consume too
    # much time under the movement-only rule; shorten them without deleting them.
    relative = heard_rms[start:end] / max(1e-8, heard_rms.max())
    cost *= 0.42 + 0.58 * np.clip(relative / 0.18, 0, 1)
    axis = np.cumsum(cost) - cost / 2
    at = np.interp(np.linspace(axis[0], axis[-1], len(x)), axis, np.arange(len(x)))
    # Keep discrete voicing decisions discrete. All other drives may overlap.
    for k in range(30):
        result[start:end, k] = np.interp(at, np.arange(len(x)), x[:, k])
    result[start:end, 27] = x[np.rint(at).astype(int), 27]
    f = result[start:end, 17]
    f[:] = np.median(f) + 0.58 * (gaussian_filter1d(f, 2.5) - np.median(f))
    return result


def main(cli):
    reports = []
    for idx, (text, notes) in enumerate(
        [
            ("고래가 노래를 부른다", [55, 57, 55, 59, 57, 55, 54, 52, 50]),
            ("바람이 구름을 민다", [55, 57, 55, 59, 57, 55, 54, 52]),
        ]
    ):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            score = d / "s.json"
            audio = d / "ref.wav"
            tele = d / "t.bin"
            score.write_text(
                json.dumps(
                    dict(
                        lyrics=text,
                        notes=[[n, 1] for n in notes],
                        bpm=205,
                        t0=0.12,
                        vibrato=0,
                    )
                )
            )
            subprocess.run(
                [
                    cli,
                    "render",
                    "notes",
                    str(score),
                    str(audio),
                    "male",
                    "--tele",
                    str(tele),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            rate, ref = read(audio)
            track, hop = gestures(tele)
            active = np.flatnonzero(track[:, -1] > 0.15)
            inner = track[active[0] : active[-1] + 1, -1]
            previous = motor(track, hop, len(ref))
            levels = np.array(
                [
                    np.sqrt(np.mean(w * w))
                    for w in np.array_split(
                        np.pad(previous, (0, (-len(previous)) % hop)),
                        (len(previous) + hop - 1) // hop,
                    )
                ]
            )
            for mode, g in [("before", track), ("after", connected(track, levels))]:
                y = motor(g, hop, len(ref))
                y *= 0.07 / np.sqrt(np.mean(y * y))
                assert np.isfinite(y).all() and np.max(abs(y)) < 1
                write(
                    f"tempo_samples/flow_{idx}_{mode}.wav",
                    rate,
                    np.rint(y * 32767).astype("<i2"),
                )
                f = g[active, 17] * 1060 + 40
                reports.append(
                    dict(
                        example=idx,
                        mode=mode,
                        duration=len(y) / rate,
                        interior_gate_below_point15=int(np.sum(inner <= 0.15)),
                        max_pitch_step_hz=float(max(abs(np.diff(f)))),
                    )
                )
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cli")
    main(p.parse_args().cli)
