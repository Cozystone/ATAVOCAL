"""ATANOR's numeric motor port on the pinned, unmodified CHIMERA native engine.

One instance belongs to one body and must be used from a single thread.
"""

import ctypes as C
import os
import sys
import weakref
from pathlib import Path

import numpy as np

ARTIC_LIMITS = np.array(
    (
        (-0.1, 2.6),
        (1, 4.8),
        (4.8, 9.2),
        (3.5, 8),
        (5, 10.8),
        (0, 1),
        (-1, 1),
        (-0.4, 2.4),
        (-0.2, 1.5),
        (0, 1),
        (0, 1),
        (-0.25, 1.4),
        (-1.6, 1.6),
        (0, 1),
        (0, 1),
        (0, 1),
        (0, 1),
    )
)
# Normalized learner port; the raw physical-unit port remains independently available.
SOURCE_LIMITS = np.array(
    [
        (40, 1100),
        (0.005, 0.60),
        (0, 22),
        (0, 1),
        (0, 1),
        (0, 1),
        (0, 1),
        (0, 120),
        (0.5, 12),
        (0, 30),
        (0, 1),
        (0, 1),
    ]
)


class ChimeraMouth:
    def __init__(self, rate=48000, library=None, *, female=0.0, child=0.0):
        if not (0 <= female <= 1 and 0 <= child <= 1):
            raise ValueError("body mixture outside [0,1]")
        if rate != 48000:
            raise ValueError("the verified CHIMERA body uses 48 kHz")
        root = Path(__file__).resolve().parent / "upstream/chimera/target/release"
        name = {"win32": "chimera_wasm.dll", "darwin": "libchimera_wasm.dylib"}.get(
            sys.platform, "libchimera_wasm.so"
        )
        self.lib = C.CDLL(
            str(library or os.environ.get("ATAVOCAL_CHIMERA_LIB") or root / name)
        )
        handle = C.c_void_p
        doubles = C.POINTER(C.c_double)
        for fn, rest, args in [
            ("chimera_layout_version", C.c_uint, []),
            ("engine_new", handle, [C.c_double]),
            ("engine_set_body", None, [handle, C.c_double, C.c_double]),
            ("engine_free", None, [handle]),
            ("engine_values", doubles, [handle]),
            ("engine_set_artic", None, [handle, C.c_uint]),
            ("engine_set_source", None, [handle]),
            ("engine_set_gate", None, [handle, C.c_double]),
            ("engine_render", C.POINTER(C.c_float), [handle, C.c_size_t]),
            ("engine_telemetry", doubles, [handle]),
        ]:
            f = getattr(self.lib, fn)
            f.restype = rest
            f.argtypes = args
        if self.lib.chimera_layout_version() != 1:
            raise ValueError("incompatible CHIMERA ABI")
        self.rate = rate
        self.h = self.lib.engine_new(rate)
        self.release = weakref.finalize(self, self.lib.engine_free, self.h)
        if female or child:
            self.lib.engine_set_body(self.h, female, child)

    def close(self):
        self.release()

    def _live(self):
        if not self.release.alive:
            raise RuntimeError("closed vocal body")

    @property
    def posture(self):
        self._live()
        t = self.lib.engine_telemetry(self.h)
        a = t[16:33]
        return np.clip(
            [
                t[9],
                (t[3] - 85) / 245,
                t[4],
                (a[0] + 0.1) / 2.7,
                (a[1] - 1) / 3.8,
                (a[2] - 4.8) / 4.4,
                (a[8] + 0.2) / 1.7,
                (a[11] + 0.25) / 1.65,
                t[5] / 12,
            ],
            0,
            1,
        )

    def sense(self):
        """Realized 17 native articulators, current F0, lung pressure and voicing."""
        self._live()
        t = self.lib.engine_telemetry(self.h)
        return np.array(t[16:33]), np.array([t[3], t[5], t[4]])

    def airway(self):
        """Snapshot of the pharyngeal/oral cross-sections and acoustic telemetry."""
        self._live()
        t = self.lib.engine_telemetry(self.h)
        n_art, n_ph, n_or = map(int, t[11:14])
        pos = 16 + n_art

        def take(n):
            nonlocal pos
            values = np.array(t[pos : pos + n])
            pos += n
            return values

        return dict(pharynx=take(n_ph), oral=take(n_or), velum=t[2], noise=t[7])

    def drive(self, articulators, source, gate, frames=480, *, tip_free=False):
        if not isinstance(frames, int) or frames < 1:
            raise ValueError("expected a positive sample count")
        self.set_targets(articulators, source, gate, tip_free=tip_free)
        return self._render(frames)

    def motor(self, drive):
        """30 unit-interval motor efferents. Last is breath gate; source 10 is voiced."""
        x = np.asarray(drive, dtype=float)
        if x.shape != (30,) or not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
            raise ValueError("expected 30 unit-interval motor signals")
        a = ARTIC_LIMITS[:, 0] + x[:17] * (ARTIC_LIMITS[:, 1] - ARTIC_LIMITS[:, 0])
        s = SOURCE_LIMITS[:, 0] + x[17:29] * (SOURCE_LIMITS[:, 1] - SOURCE_LIMITS[:, 0])
        s[10] = float(x[27] >= 0.5)
        self.set_targets(a, s, x[29])

    def set_targets(self, articulators, source, gate, *, tip_free=False):
        """Full independent native axes in upstream physical units; NaN holds a target."""
        self._live()
        a = np.asarray(articulators, dtype=float)
        s = np.asarray(source, dtype=float)
        if (
            a.shape != (17,)
            or s.shape != (12,)
            or np.isinf(a).any()
            or np.isinf(s).any()
            or not 0 <= gate <= 1
        ):
            raise ValueError("invalid native motor block")
        if any(v < lo or v > hi for v, (lo, hi) in zip(a, ARTIC_LIMITS)):
            raise ValueError("articulator outside body range")
        v = np.ctypeslib.as_array(self.lib.engine_values(self.h), shape=(32,))
        v[:17] = a
        self.lib.engine_set_artic(self.h, int(tip_free))
        v[:12] = s
        self.lib.engine_set_source(self.h)
        self.lib.engine_set_gate(self.h, float(gate))

    def speak(self, goal, load=0.0):
        self._live()
        g = np.asarray(goal, dtype=float)
        if (
            g.shape != (8,)
            or not np.isfinite(g).all()
            or np.any((g < 0) | (g > 1))
            or not np.isfinite(load)
        ):
            raise ValueError(
                "expected eight finite normalized motor drives and finite load"
            )
        air, pitch, voice, jaw, front, height, lip, nose = g
        v = np.ctypeslib.as_array(self.lib.engine_values(self.h), shape=(32,))
        v.fill(np.nan)
        v[[0, 1, 2, 7, 8, 11]] = [
            -0.1 + 2.7 * jaw,
            1 + 3.8 * front,
            4.8 + 4.4 * height,
            2.4 - 2.8 * lip,
            -0.2 + 1.7 * lip,
            -0.25 + 1.65 * nose,
        ]
        self.lib.engine_set_artic(self.h, 1)
        v.fill(np.nan)
        v[[0, 2, 3, 4, 10]] = [
            85 + 245 * pitch**2,
            12 * air,
            1 - voice,
            np.clip(0.5 + 0.25 * load, 0, 1),
            float(voice > 0.05),
        ]
        self.lib.engine_set_source(self.h)
        self.lib.engine_set_gate(self.h, float(air))
        return self._render(self.rate // 5)

    def _render(self, frames):
        out = np.empty(frames, np.float32)
        self.render_into(out)
        return out

    def render_into(self, out):
        """Advance the body on its sample clock without resending a motor target."""
        self._live()
        if (
            not isinstance(out, np.ndarray)
            or out.dtype != np.float32
            or out.ndim != 1
            or not out.flags.c_contiguous
            or not out.flags.writeable
        ):
            raise ValueError("expected writable contiguous float32 mono buffer")
        for i in range(0, len(out), 4096):
            part = out[i : i + 4096]
            part[:] = np.ctypeslib.as_array(
                self.lib.engine_render(self.h, len(part)), shape=(len(part),)
            )
        return out
