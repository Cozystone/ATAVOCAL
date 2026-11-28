"""Check a target-CPU build against the portable build with an identical motor stream."""

import sys
import time
import json
import numpy as np
from chimera_native import ChimeraMouth


def compare(reference, candidate):
    outputs = []
    rows = []
    for lib in (reference, candidate, candidate, reference):
        m = ChimeraMouth(library=lib)
        rng = np.random.default_rng(221)
        cmds = rng.uniform(0.2, 0.9, (40, 8))
        samples = []
        times = []
        for cmd in cmds:
            start = time.perf_counter_ns()
            samples.append(m.speak(cmd))
            times.append((time.perf_counter_ns() - start) / 1e6)
        m.close()
        outputs.append(np.concatenate(samples))
        rows.append(
            dict(
                build="portable" if lib == reference else "native",
                median_ms=float(np.median(times)),
                p95_ms=float(np.percentile(times, 95)),
            )
        )
    assert all(np.isfinite(x).all() for x in outputs)
    return dict(
        measurements=rows,
        identical=all(np.array_equal(outputs[0], x) for x in outputs),
        max_delta=max(float(np.max(abs(outputs[0] - x))) for x in outputs),
    )


if __name__ == "__main__":
    print(json.dumps(compare(*sys.argv[1:]), indent=2))
