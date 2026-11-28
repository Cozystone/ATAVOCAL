"""Paired held-vowel perturbation assay. Calibration only touches the unperturbed mouth."""

import json
from pathlib import Path
import numpy as np
from vowels import command, RATE, acoustics
from organ import Mouth
from vocal_feedback import LocalCorrection, spectrum


def frame(m, p):
    return m.speak_frames(np.tile(command(np.clip(p, 0, 1)), (10, 1)), 0.94)


def sample(p):
    m = Mouth(rate=RATE, articulate=True)
    for _ in range(3):
        y = frame(m, p)
    return m.posture[3:7].copy(), spectrum(y, RATE), acoustics(y)


def main():
    poses = json.loads(Path("tempo_results.json").read_text())["poses"]
    rng = np.random.default_rng(32928)
    rows = []
    for i, p in enumerate(np.array(poses)):
        _, desired, reference = sample(p)
        xs = []
        ys = []
        for d in np.eye(4) * 0.04:
            lo = sample(p - d)
            hi = sample(p + d)
            xs.append(hi[0] - lo[0])
            ys.append(hi[1] - lo[1])
        model = LocalCorrection(xs, ys)
        for j in range(8):
            shift = rng.uniform(-0.12, 0.12, 4)
            for state in ("off", "on"):
                m = Mouth(rate=RATE, articulate=True)
                change = np.zeros(4)
                for _ in range(2):
                    frame(m, p)
                for tick in range(6):
                    y = frame(m, p + change + shift)
                    heard = spectrum(y, RATE)
                    if state == "on":
                        change = model.step(desired, heard, change)
                ff = acoustics(y)
                rows.append(
                    dict(
                        vowel=i,
                        trial=j,
                        state=state,
                        spectrum_rmse=float(np.mean((heard - desired) ** 2) ** 0.5),
                        formant_log_error=float(np.linalg.norm(np.log(ff / reference))),
                    )
                )
    Path("feedback_results.json").write_text(json.dumps(rows, indent=2))
    for metric in ("spectrum_rmse", "formant_log_error"):
        scores = np.array([r[metric] for r in rows]).reshape(-1, 2)
        print(
            metric,
            scores.mean(0),
            sum(scores[:, 1] < scores[:, 0]),
            "finite",
            np.isfinite(scores).all(),
        )


if __name__ == "__main__":
    main()
