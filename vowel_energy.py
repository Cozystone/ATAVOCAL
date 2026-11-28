"""Bracket sustained rendering with idle Windows RAPL package measurements."""

import json
import time
from pathlib import Path
import numpy as np
import win32pdh as pdh
from vowels import Mouth, RATE


def run(native=False):
    query = pdh.OpenQuery()
    counter = pdh.AddCounter(query, r"\Energy Meter(RAPL_Package0_PKG)\Energy")

    def joules():
        pdh.CollectQueryData(query)
        return pdh.GetFormattedCounterValue(counter, pdh.PDH_FMT_DOUBLE)[1] * 3.6e-9

    seq = np.random.default_rng(42).random((100, 8))
    mouths = [Mouth(rate=RATE, resonant=True, clear=flag) for flag in (False, True)]
    output_rate = RATE
    if native:
        from chimera_native import ChimeraMouth

        mouths = [ChimeraMouth(), ChimeraMouth()]
        output_rate = mouths[0].rate
    for m in mouths:
        m.speak(seq[0])

    def window(mode):
        start = time.perf_counter()
        j = joules()
        samples = 0
        if mode is None:
            time.sleep(2)
        else:
            while time.perf_counter() - start < 2:
                for g in seq:
                    samples += len(mouths[mode].speak(g))
        return dict(
            mode=mode,
            seconds=time.perf_counter() - start,
            package_J=joules() - j,
            audio_s=samples / output_rate,
        )

    rows = [window(None)]
    for mode in (0, 1, 1, 0, 0, 1, 1, 0):
        rows.extend([window(mode), window(None)])
    for i in range(1, len(rows), 2):
        row = rows[i]
        neighbors = [rows[i - 1], rows[i + 1]]
        base = np.mean([n["package_J"] / n["seconds"] for n in neighbors])
        row["incremental_J_per_audio_s"] = (
            row["package_J"] - base * row["seconds"]
        ) / row["audio_s"]
    Path("chimera_energy.json" if native else "vowel_energy.json").write_text(
        json.dumps(rows, indent=2)
    )
    pdh.CloseQuery(query)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--chimera", action="store_true")
    run(parser.parse_args().chimera)
