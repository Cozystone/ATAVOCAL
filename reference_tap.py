"""CSD kr001a (15.6923-16.6154): two MIDI 59 notes, one short medial tap."""

import json, sys, tempfile
from pathlib import Path
import numpy as np
from scipy.io.wavfile import read, write
from connected import trajectory
from context_probe import phrasing
from contact_probe import render
from tempo_probe import write_audio
from vowels import RATE

p = np.array(json.loads(Path("tempo_results.json").read_text())["poses"])
tag = sys.argv[1]
# Hold each nucleus to match the score. Keep the previous performer's 40 ms tap.
g = trajectory("우리", p)
g = np.concatenate(
    [
        np.repeat(g[:1], 32, axis=0),
        g[:14],
        g[14:18],
        g[18:],
        np.repeat(g[-1:], 24, axis=0),
    ]
)
g[:, 1] = np.sqrt((440 * 2 ** ((59 - 69) / 12) - 85) / 245)
y, t = render(g, True)
write_audio("uri_" + tag, y)


def metric(x, s, b):
    centers = np.arange(-100, 101, 5)
    rms = np.array(
        [
            np.mean(
                x[int((b + i / 1000 - 0.006) * s) : int((b + i / 1000 + 0.006) * s)]
                ** 2
            )
            for i in centers
        ]
    )
    db = 10 * np.log10((rms + 1e-15) / (np.median(rms[abs(centers) >= 75]) + 1e-15))
    return [round(db.min(), 1), int(centers[db.argmin()])]


def load(path):
    sr, x = read(path)
    return sr, x.astype(float)


sr, h = load(Path(tempfile.gettempdir()) / "kr001a.wav")
if h.ndim == 2:
    h = h.mean(axis=1)
excerpt = h[round(15.6923 * sr) : round(16.6154 * sr)]
write(
    Path(tempfile.gettempdir()) / "human_uri.wav",
    sr,
    np.int16(excerpt / np.max(abs(excerpt)) * 22000),
)
sc, c = load("tempo_samples/chimera_uri.wav")
print(
    "relative RMS dip dB and ms from second note",
    metric(h, sr, 16.1538),
    metric(c, sc, 0.18 + 60 / 130),
    metric(y, RATE, 0.46),
    "min tip aperture",
    t[46:50, 2].min(),
)
if tag == "after":
    # New phrase; no phrase-specific edits.
    seq = phrasing("오리가 나비를 본다", p)
    out, _ = render(seq, True)
    write_audio("tap_unseen", out)
