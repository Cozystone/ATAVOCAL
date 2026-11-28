"""Compare 10 and 120 ms output blocks on the same motor timeline."""

import time
import json
import numpy as np
from chimera_native import ChimeraMouth


def run():
    records = []
    signals = []
    for sparse in [False, True, True, False]:
        m = ChimeraMouth()
        a = np.full(17, np.nan)
        s = np.full(12, np.nan)
        s[[0, 2, 10]] = [140, 8, 1]
        out = np.empty((240, 480), np.float32)
        timings = []
        writes = 0
        start = time.process_time_ns()
        for i in range(0, len(out), 12 if sparse else 1):
            tick = time.perf_counter_ns()
            if i % 12 == 0:
                a[[0, 3, 4]] = [0.65, 5.2 + (i // 12) % 2, 8.1]
                m.set_targets(a, s, 0.8)
                writes += 1
            m.render_into(out[i : i + (12 if sparse else 1)].reshape(-1))
            timings.append((time.perf_counter_ns() - tick) / 1e6)
        cpu = (time.process_time_ns() - start) / 1e6
        realized, source = m.sense()
        assert np.isfinite(realized).all() and np.isfinite(source).all()
        m.close()
        signals.append(out)
        records.append(
            dict(
                sparse=sparse,
                writes=writes,
                cpu_ms=cpu,
                p95_ms=float(np.percentile(timings, 95)),
            )
        )
    assert np.max(np.abs(signals[0])) > 0.01 and all(
        np.array_equal(signals[0], x) for x in signals
    )
    return records


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
