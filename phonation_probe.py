"""Matched F0, mouth, body and clock; independent breath/contact perturbations."""

from pathlib import Path
import json
import numpy as np
from scipy.io.wavfile import write
from scipy.signal import correlate
from chimera_native import ChimeraMouth, ARTIC_LIMITS, SOURCE_LIMITS
from phonation import phonation


def run():
    m = ChimeraMouth()
    a, _ = m.sense()
    m.close()
    a[[0, 1, 2]] = [1.8, 2.6, 6.0]
    s = np.array([196, 0.02, 9, 0.24, 0.55, 0, 0.05, 0, 6, 0, 1, 0.3])
    norm = lambda x, l: np.clip((x - l[:, 0]) / (l[:, 1] - l[:, 0]), 0, 1)
    base = np.r_[norm(a, ARTIC_LIMITS), norm(s, SOURCE_LIMITS), 0.9]
    assert np.array_equal(base, phonation(base))
    rows = []
    sounds = []
    for pressure, contact in [
        (-0.45, -0.72),
        (-0.45, 0.72),
        (0.45, -0.72),
        (0.45, 0.72),
    ]:
        m = ChimeraMouth()
        try:
            m.motor(phonation(base, pressure=pressure, contact=contact))
            y = np.empty(48000, np.float32)
            m.render_into(y)
            x = y[24000:36000].astype(float)
            x -= x.mean()
            ac = correlate(x, x, method="fft")[len(x) - 1 :]
            f = 48000 / (160 + np.argmax(ac[160:331]))
            spec = abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
            hz = np.fft.rfftfreq(len(x), 1 / 48000)
            rows.append(
                dict(
                    pressure=pressure,
                    contact=contact,
                    f0=f,
                    lung=m.sense()[1][1],
                    rms=float(np.sqrt(np.mean(x * x))),
                    upper_lower_db=10
                    * np.log10(
                        spec[(hz >= 1500) & (hz < 4000)].sum()
                        / spec[(hz >= 150) & (hz < 1500)].sum()
                    ),
                )
            )
            sounds.extend([y, np.zeros(9600)])
        finally:
            m.close()

    def save(name, x):
        assert np.isfinite(x).all() and abs(x).max() > 0
        write(
            Path("tempo_samples") / (name + ".wav"),
            48000,
            np.rint(x / abs(x).max() * 26000).astype("<i2"),
        )

    save("phonation_grid", np.concatenate(sounds))
    equal = [
        z * (0.09 / np.sqrt(np.mean(z[24000:36000] ** 2))) if i % 2 == 0 else z
        for i, z in enumerate(sounds)
    ]
    save("phonation_equal", np.concatenate(equal))
    m = ChimeraMouth()
    blocks = []
    for t in np.linspace(0, 1, 180):
        m.motor(
            phonation(
                base,
                contact=-0.85 * np.cos(2 * np.pi * t),
                resonance=0.6 * np.sin(2 * np.pi * t),
            )
        )
        block = np.empty(960, np.float32)
        m.render_into(block)
        blocks.append(block)
    m.close()
    save("phonation_sweep", np.concatenate(blocks))
    Path("phonation_metrics.json").write_text(json.dumps(rows, indent=2))
    print(rows)


if __name__ == "__main__":
    run()
