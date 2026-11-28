"""Numeric, deterministic vocal organ. The body never opens a device or a file."""

import math
import numpy as np
from numba import njit
from resonant import resonant_frame


@njit
def _pulse(phase, opening, skew, sharpness):
    """Adapted from CHIMERA glottis.rs shape(), see CHIMERA-LICENSE.txt."""
    if phase >= opening:
        return 0.0
    t = phase / opening
    if t < skew:
        return 0.5 - 0.5 * math.cos(math.pi * t / skew)
    u = (t - skew) / (1 - skew)
    soft = 0.5 + 0.5 * math.cos(math.pi * u)
    return soft + (math.cos(0.5 * math.pi * u) - soft) * sharpness


@njit
def _render(
    q,
    velocity,
    state,
    right,
    left,
    goal,
    stiffness,
    load,
    rate,
    out,
    shaped,
    resonant,
    tract,
    clear,
    articulate,
    contact,
):
    n = len(right)
    areas = np.empty(n)
    reflections = np.empty(n - 1)
    step = rate // 100
    for t in range(0, len(out), step):
        g = goal[t // step]
        k = stiffness[t // step]
        for j in range(8):
            # Exact critically damped spring under a constant drive over 10 ms.
            w = 10 + 74 * k[j]
            offset = q[j] - g[j]
            carry = velocity[j] + w * offset
            decay = math.exp(-0.01 * w)
            q[j] = g[j] + (offset + 0.01 * carry) * decay
            velocity[j] = (velocity[j] - 0.01 * w * carry) * decay
            q[j] = min(1.0, max(0.0, q[j]))
        drive, tension, voice, jaw, place, tongue, lip, velum = q
        flow = max(0.0, 2 * drive - 1) * state[0] ** 0.5
        state[0] = min(
            1.0,
            max(0.0, state[0] + 0.01 * (max(0.0, 1 - 2 * drive) * 0.85 - flow * 0.45)),
        )
        pitch = (85 + 245 * tension * tension + 22 * load) * (
            1 + 0.014 * load * math.sin(state[5])
        )
        state[5] = (state[5] + 0.01 * math.tau * 5.3) % math.tau
        if resonant:
            resonant_frame(
                out[t : t + step],
                q,
                flow,
                pitch,
                load,
                rate,
                n * 343 / (rate * 0.17),
                state,
                tract,
                clear,
                articulate,
                contact,
            )
            continue
        for j in range(n):
            x = (j + 0.5) / n
            area = (0.8 + 1.7 * jaw * x) * (
                1 - 0.96 * tongue * math.exp(-(((x - 0.25 - 0.52 * place) / 0.14) ** 2))
            )
            areas[j] = max(0.004, area * (1 - 0.996 * lip**3 * x**9))
        for j in range(n - 1):
            reflections[j] = (areas[j] - areas[j + 1]) / (areas[j] + areas[j + 1])
        aperture = min(1.0, areas[-1] * (1 - lip**8))
        trapped = flow * (1 - aperture)
        release = max(0.0, state[6] - trapped)
        state[6] += 0.38 * (trapped - state[6])
        for i in range(t, t + step):
            state[1] = (state[1] + pitch / rate) % 1.0
            phase = state[1]
            glottis = math.sin(math.pi * phase / 0.64) ** 2 if phase < 0.64 else 0.0
            state[2] = (1664525 * int(state[2]) + 1013904223) % 4294967296
            noise = state[2] / 2147483648.0 - 1.0
            if shaped:
                glottis = _pulse(
                    phase, 0.70 - 0.19 * flow, 0.54 + 0.2 * voice, 0.2 + 0.7 * load
                )
            source = flow * (
                voice * (glottis - 0.32)
                + (0.04 + 0.35 * (1 - voice) + 0.08 * load) * noise
            )
            old = right[0]
            right[0] = source + 0.72 * left[0]
            for j in range(n - 1):
                scattered = reflections[j] * (old + left[j + 1])
                arriving = right[j + 1]
                right[j + 1] = 0.994 * (old - scattered)
                left[j] = 0.994 * (left[j + 1] + scattered)
                old = arriving
            left[-1] = -(0.78 + 0.19 * (1 - aperture)) * old
            state[3] += (1 - math.exp(-math.tau * 350 / rate)) * (old - state[3])
            radiation = aperture * old + velum * 0.55 * state[3]
            out[i] = math.tanh(
                3 * (radiation - 0.91 * state[4])
                + noise * release * math.exp(-5 * (i - t) / step)
            )
            state[4] = radiation


class Mouth:
    def __init__(
        self,
        rate=16000,
        size=1.0,
        sections=None,
        shaped=False,
        resonant=False,
        clear=False,
        articulate=False,
        contact=False,
    ):
        if rate not in (16000, 24000, 48000) or not 0.7 <= size <= 1.5:
            raise ValueError("unsupported sample rate or tract scale")
        n = round(rate * 0.17 * size / 343) if sections is None else sections
        if not isinstance(n, int) or not 3 <= n <= 64:
            raise ValueError("invalid section count")
        self.rate = rate
        self.shaped = shaped
        self.contact = contact
        articulate = articulate or contact
        self.resonant = resonant or clear or articulate
        self.articulate = articulate
        self.clear = clear or articulate
        self.tract = np.zeros(
            25 if contact else 17 if articulate else 13 if self.resonant else 0
        )
        self.q = np.full(8, 0.5)
        self.velocity = np.zeros(8)
        self.state = np.array([1.0, 0.0, 123.0, 0.0, 0.0, 0.0, 0.0])
        self.right = np.zeros(n)
        self.left = np.zeros(n)

    @property
    def posture(self):
        return np.r_[self.q, self.state[0]]

    def speak(self, goal, stiffness=0.55, load=0.0):
        # One command or twenty overlapping-control frames per beat.
        shape = (20, 8)
        goal = np.broadcast_to(np.asarray(goal, dtype=float), shape)
        return self.speak_frames(goal, stiffness, load)

    def speak_frames(self, goal, stiffness=0.55, load=0.0):
        """Render successive 10 ms drives without padding or resetting the body."""
        goal = np.asarray(goal, dtype=float)
        if goal.ndim != 2 or goal.shape[1] != 8 or len(goal) == 0:
            raise ValueError("expected nonempty frames of eight drives")
        k = np.broadcast_to(np.asarray(stiffness, dtype=float), goal.shape)
        if not (np.isfinite(goal).all() and np.isfinite(k).all() and np.isfinite(load)):
            raise ValueError("nonfinite drive")
        out = np.empty(len(goal) * (self.rate // 100), np.float32)
        _render(
            self.q,
            self.velocity,
            self.state,
            self.right,
            self.left,
            goal.clip(0, 1),
            k.clip(0, 1),
            float(np.clip(load, 0, 1)),
            self.rate,
            out,
            self.shaped,
            self.resonant,
            self.tract,
            self.clear,
            self.articulate,
            self.contact,
        )
        return out


class Ear:
    def __init__(self, rate):
        self.rate = rate
        n = rate // 20
        self.window = np.hanning(n)
        self.bands = np.maximum.accumulate(
            np.round(np.geomspace(2, n // 2, 17)).astype(int)
        )

    def hear(self, samples):
        frames = samples.reshape(4, -1)
        spectrum = np.abs(np.fft.rfft(frames * self.window)) / self.window.sum()
        bands = [
            np.log1p(180 * spectrum[:, a : max(a + 1, b)].mean())
            for a, b in zip(self.bands[:-1], self.bands[1:])
        ]
        envelope = np.log1p(10 * np.sqrt((frames**2).mean(1)))
        # Periodicity cue from the observed waveform, never the glottal setting.
        corr = np.fft.irfft(
            np.abs(np.fft.rfft(frames[-1] * self.window, n=2 * len(self.window))) ** 2
        )
        lo, hi = self.rate // 400, self.rate // 65
        lag = lo + np.argmax(corr[lo:hi])
        strength = np.clip(corr[lag] / max(corr[0], 1e-12), 0, 1)
        return np.r_[bands, envelope, strength, strength * self.rate / (400 * lag)]
