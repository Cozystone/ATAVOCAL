"""Matched reference/performance probe. Answer key in source; no audio enters motor()."""

import argparse
import ctypes as C
import json
import os
import struct
import subprocess
import tempfile
import time
from pathlib import Path
import numpy as np
from scipy.io.wavfile import read, write
from chimera_native import ARTIC_LIMITS, SOURCE_LIMITS, ChimeraMouth


def gestures(path):
    data = path.read_bytes()
    magic, version, rate, hop, n, width, na, *_ = struct.unpack_from("<4s9I2f", data)
    assert (magic, version, rate, na) == (b"CHTL", 1, 48000, 17)
    t = np.frombuffer(data, offset=48, dtype="<f4").reshape(n, width)
    a = t[:, 11:28]
    s = np.tile([140, 0.01, 9, 0.15, 0.55, 0, 0.1, 0, 6, 0, 1, 0.25], (n, 1))
    s[:, 0] = np.clip(t[:, 3], 40, 1100)
    s[:, 2] = np.where(t[:, 9] > 0.05, t[:, 5] / np.maximum(0.05, t[:, 9]), 9)
    s[:, 10] = t[:, 4] > 0.35
    s[:, 3] = np.clip(1 - t[:, 4], 0.05, 0.95)
    # The reference gives attained posture, not underlying muscle targets.
    # One-hop lead partially compensates the second body's actuator lag.
    target = a + 0.8 * np.diff(a, axis=0, prepend=a[:1])

    def norm(x, limits):
        return np.clip((x - limits[:, 0]) / (limits[:, 1] - limits[:, 0]), 0, 1)

    return (
        np.column_stack(
            [norm(target, ARTIC_LIMITS), norm(s, SOURCE_LIMITS), np.clip(t[:, 9], 0, 1)]
        ),
        hop,
    )


def motor(track, hop, length):
    m = ChimeraMouth()
    out = np.empty(length, np.float32)
    try:
        for i in range(0, length, hop):
            m.motor(track[min(i // hop, len(track) - 1)])
            m.render_into(out[i : i + hop])
    finally:
        m.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cli")
    ap.add_argument("--energy", action="store_true")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        score = d / "score.json"
        ref = d / "ref.wav"
        tele = d / "body.tele"
        text = "고래가 노래를 부른다"
        score.write_text(
            json.dumps(
                dict(
                    lyrics=text,
                    notes=[[n, 1] for n in (55, 57, 55, 59, 57, 55, 54, 52, 50)],
                    bpm=205,
                    vibrato=0,
                    t0=0.12,
                )
            ),
            encoding="utf8",
        )
        cmd = [args.cli, "render", "notes", str(score), str(ref), "male"]
        subprocess.run(
            cmd + ["--tele", str(tele)], check=True, stdout=subprocess.DEVNULL
        )
        rate, h = read(ref)
        h = h.astype(float) / 32768
        track, hop = gestures(tele)
        y = motor(track, hop, len(h))
        for name, x in [("Q", y), ("R", h)]:
            assert np.isfinite(x).all() and np.max(abs(x)) > 0.001
            x = x * 0.07 / np.sqrt(np.mean(x * x))
            if np.max(abs(x)) >= 1:
                raise ValueError("output clipping")
            write(
                Path("tempo_samples") / ("pair_" + name + ".wav"),
                rate,
                np.rint(x * 32767).astype("<i2"),
            )
        rows = []
        if args.energy:
            import win32pdh as pdh

            q = pdh.OpenQuery()
            c = pdh.AddCounter(q, r"\Energy Meter(RAPL_Package0_PKG)\Energy")

            def energy():
                pdh.CollectQueryData(q)
                return pdh.GetFormattedCounterValue(c, pdh.PDH_FMT_DOUBLE)[1] * 3.6e-9

            def idle():
                j = energy()
                t = time.perf_counter()
                time.sleep(1)
                return (energy() - j) / (time.perf_counter() - t)

            idle_w = idle()
            for route in (
                "reference",
                "motor",
                "motor",
                "reference",
                "reference",
                "motor",
            ):
                cpu = 0.0
                start = time.perf_counter()
                j = energy()
                for _ in range(4):
                    if route == "reference":
                        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL)
                        assert proc.wait() == 0
                        ft = [C.c_uint64() for _ in range(4)]
                        assert C.windll.kernel32.GetProcessTimes(
                            C.c_void_p(int(proc._handle)), *[C.byref(f) for f in ft]
                        )
                        cpu += (ft[2].value + ft[3].value) * 1e-7
                    else:
                        t = time.process_time()
                        motor(track, hop, len(h))
                        cpu += time.process_time() - t
                elapsed = time.perf_counter() - start
                gross = energy() - j
                after = idle()
                audio = 4 * len(h) / rate
                rows.append(
                    dict(
                        route=route,
                        cpu_ms_per_audio_s=1000 * cpu / audio,
                        package_j=gross,
                        elapsed=elapsed,
                        idle_before_w=idle_w,
                        idle_after_w=after,
                        incremental_j_per_audio_s=(
                            gross - elapsed * (idle_w + after) / 2
                        )
                        / audio,
                    )
                )
                idle_w = after
            pdh.CloseQuery(q)
        Path("pair_measurements.json").write_text(
            json.dumps(dict(audio_seconds=len(h) / rate, rows=rows), indent=2)
        )
        print(rows)


if __name__ == "__main__":
    main()
