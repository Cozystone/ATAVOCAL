"""Contact, nasal vent and acoustic controls using identical eight-drive inputs."""

import json
from pathlib import Path
import numpy as np
from organ import Mouth
from tempo_probe import write_audio
from vowels import RATE, command
from connected import trajectory


def render(drives, contact):
    m = Mouth(rate=RATE, articulate=True, contact=contact)
    frames = []
    traces = []
    for g in drives:
        frames.append(m.speak_frames(g[None], 0.94))
        if contact:
            traces.append(m.tract[17:25].copy())
    return np.concatenate(frames), np.array(traces)


def main():
    poses = np.array(json.loads(Path("tempo_results.json").read_text())["poses"])
    base = command(poses[0])
    results = {}
    for label, idx, value in [("lip", 6, 1.0), ("tip", 4, 0.94), ("back", 4, 0.45)]:
        g = base.copy()
        g[3:7] = [0.05, 0.45, 1.0, 0.02] if label != "lip" else [0.35, 0.45, 0.3, 1.0]
        g[idx] = value
        rows = []
        for vent in (0.02, 0.90):
            target = g.copy()
            target[7] = vent
            drives = np.repeat([base, target, base], [20, 20, 16], axis=0)
            y, t = render(drives, True)
            old, _ = render(drives, False)
            end = t[39]

            def rms(signal):
                return float(np.sqrt(np.mean(signal**2)))

            row = dict(
                vent=vent,
                gaps=end[1:4].tolist(),
                pressure=end[0],
                oral=end[4],
                nasal=end[5],
                peak_oral_after=float(max(t[40:47, 4])),
                open_pressure=t[19, 0],
                closure_rms=rms(y[35 * 240 : 40 * 240]),
                old_closure_rms=rms(old[35 * 240 : 40 * 240]),
            )
            assert end[1 + ["lip", "tip", "back"].index(label)] == 0 and end[4] == 0
            assert t[-1, 4] > 0 and np.isfinite(y).all()
            rows.append(row)
        assert (
            rows[0]["pressure"] > rows[1]["pressure"] > 0
            and rows[1]["nasal"] > 0
            and rows[0]["nasal"] == 0
        )
        results[label] = rows
    rng = np.random.default_rng(81924)
    words = rng.permutation(["아바", "아다", "아가", "아마", "아나", "아라"])
    order = rng.permutation([False, True])
    for name, contact in zip(["A", "B"], order):
        waves = []
        for word in words:
            g = trajectory(word, poses)
            g[:, 1] = np.sqrt((125 - 85) / 245)
            y, _ = render(g, contact)
            waves.extend([y, np.zeros(RATE // 3)])
        write_audio("contact_" + name, np.concatenate(waves))
    results["key"] = [words.tolist(), order.tolist()]
    Path("contact_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf8"
    )
    for k in ("lip", "tip", "back"):
        print(k, results[k][0], results[k][1]["pressure"])


if __name__ == "__main__":
    main()
