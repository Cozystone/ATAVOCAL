"""Reduced source-filter realization of the same eight vocal actuators."""

import math
from numba import njit
import numpy as np


@njit
def resonant_frame(
    out,
    q,
    flow,
    pitch,
    load,
    rate,
    length_scale,
    state,
    tract,
    clear=False,
    articulate=False,
    contact=False,
):
    _, _, adduction, jaw, front, height, rounding, velum = q
    # Smooth resonances across *continuous* articulations; no vowel lookup.
    lip_open = max(0.0, 1.0 - rounding**8)
    open_space = jaw * (1.0 - 0.68 * height)
    f1 = (255.0 + 635.0 * open_space) / length_scale
    f2 = (
        940.0 + 1440.0 * front - 0.39 * rounding * 1000.0 + 220.0 * (1.0 - height)
    ) / length_scale
    if clear:
        # Lip protrusion lengthens the exit cavity; back constrictions can
        # bring the first two resonances closer together without crossing.
        f2 -= (200.0 * rounding + 90.0 * (1.0 - front)) / length_scale
    f2 = max(f1 + (220.0 if clear else 370.0), f2)
    f3 = (2480.0 + 640.0 * front - 340.0 * rounding) / length_scale
    f3 = max(f2 + 400.0, f3)
    freqs = (f1, f2, f3, (3700.0 + 280.0 * jaw) / length_scale)
    widths = (
        62.0 + 64.0 * (1.0 - adduction) + 45.0 * velum,
        90.0 + 65.0 * (1.0 - adduction),
        155.0,
        240.0,
    )
    poles = np.empty((4, 3))
    for j in range(4):
        r = math.exp(-math.pi * widths[j] / rate)
        a = 2 * r * math.cos(math.tau * freqs[j] / rate)
        poles[j, 0] = a
        poles[j, 1] = -r * r
        poles[j, 2] = 1 - a + r * r
    constriction = 0.0
    if clear:
        # Near-contact of tongue and roof. The same channel controls a vowel,
        # a small turbulent gap or a seal as the tongue rises.
        constriction = min(1.0, max(0.0, (height - 0.91) / 0.09)) * (1.0 - 0.35 * jaw)
        lip_open *= 1.0 - constriction**3
    if contact:
        # Positive overlap compresses soft tissue: area stays zero while
        # the underlying tongue or lip actuator continues moving.
        lip = min(1.0, max(0.0, (0.95 - rounding) / 0.14))
        tip = min(
            1.0,
            max(
                0.0,
                (
                    0.88
                    - height
                    + 0.12 * jaw
                    + 0.75 * max(0.0, 0.82 - front)
                    - 0.11 * max(0.0, min(1.0, (front - 0.65) / 0.20)) * (1.0 - jaw)
                )
                / 0.14,
            ),
        )
        dorsum = min(
            1.0,
            max(
                0.0, (0.88 - height + 0.12 * jaw + 0.70 * max(0.0, front - 0.57)) / 0.14
            ),
        )
        lip_open = lip * tip * dorsum
        tract[18:21] = lip, tip, dorsum
        if min(lip, tip, dorsum) < 0.7:
            tract[24] = (
                0.05 if lip <= min(tip, dorsum) else 0.96 if tip < dorsum else 0.43
            )
        vent = max(0.0, (velum - 0.08) / 0.92)
        inlet = 0.4 + 0.2 * (1 - adduction)
        outlet = 4 * lip_open + 3 * vent
        equilibrium = inlet * flow / (inlet + outlet)
        relaxation = 1 - math.exp(-(inlet + outlet) / (rate * 0.011))
    trapped = flow * (1.0 - lip_open)
    release = max(0.0, tract[12] - trapped)
    tract[12] += 0.45 * (trapped - tract[12])
    source_mix = adduction * adduction * (3.0 - 2.0 * adduction)
    dc = math.exp(-math.tau * 55 / rate)
    if articulate:
        # Separate oral turbulence from the nasal outlet. The resonances
        # depend on articulation, and persist across control-frame boundaries.
        nasal_r = math.exp(-math.pi * 95 / rate)
        nasal_a = 2 * nasal_r * math.cos(math.tau * 280 / (length_scale * rate))
        jet_r = math.exp(-math.pi * 1250 / rate)
        jet_a = 2 * jet_r * math.cos(math.tau * (1550 + 2950 * front) / rate)
    if contact:
        jet_a = 2 * jet_r * math.cos(math.tau * (850 + 3600 * tract[24]) / rate)
    for i in range(len(out)):
        state[2] = (1664525 * int(state[2]) + 1013904223) % 4294967296
        noise = state[2] / 2147483648.0 - 1.0
        tract[9] += 0.16 * (noise - tract[9])
        state[1] = (state[1] + pitch * (1.0 + 0.0006 * tract[9]) / rate) % 1.0
        phase = state[1]
        # Derivative of two joined raised cosines, with a faster glottal closure.
        peak = 0.41
        end = 0.74 - 0.14 * source_mix
        pulse = 0.0
        if phase < peak:
            pulse = math.sin(math.pi * phase / peak)
        elif phase < end:
            pulse = (
                -peak / (end - peak) * math.sin(math.pi * (phase - peak) / (end - peak))
            )
        if clear and peak <= phase < end:
            # Rapid but finite glottal closure carries upper harmonics into F2/F3.
            u = (phase - peak) / (end - peak)
            pulse = -peak / (end - peak) * (math.pi / 2) * math.sin(math.pi * u / 2)
        if contact and peak <= phase < end:
            # Close continuously at both boundaries, preserving pulse integral.
            pulse = -1.5 * peak / (end - peak) * math.sin(math.pi * u) ** 3
        turbulence = (noise - 0.78 * tract[9]) * (
            0.68 * (1.0 - source_mix) + 0.016 + 0.05 * load
        )
        if contact:
            # Aspiration follows glottal opening and aerodynamic drive.
            turbulence *= (1.0 - source_mix) ** 2 + 0.025
        drive = flow
        if contact:
            # Compliant chamber with parallel oral and nasal outlets.
            tract[17] += relaxation * (equilibrium - tract[17])
            drive = max(0.0, flow - tract[17])
            tract[21] = 4 * lip_open * tract[17]
            tract[22] = 3 * vent * tract[17]
            tract[23] = drive * inlet
        v = drive * (pulse * source_mix * 0.7 + turbulence)
        for j in range(4):
            p = j * 2
            y = poles[j, 2] * v + poles[j, 0] * tract[p] + poles[j, 1] * tract[p + 1]
            tract[p + 1] = tract[p]
            tract[p] = y
            v = y
        tract[8] += (1.0 - math.exp(-math.tau * 420 / rate)) * (v - tract[8])
        oral = lip_open * (v - velum * 0.45 * tract[8])
        raw = (
            oral
            + velum * 0.30 * tract[8]
            + noise * release * math.exp(-4 * i / len(out))
        )
        if articulate:
            nasal = (
                (1 - nasal_a + nasal_r**2) * v
                + nasal_a * tract[13]
                - nasal_r**2 * tract[14]
            )
            tract[14], tract[13] = tract[13], nasal
            jet = (
                (1 - jet_r) * (noise - tract[9])
                + jet_a * tract[15]
                - jet_r**2 * tract[16]
            )
            tract[16], tract[15] = tract[15], jet
            raw = oral + 0.58 * velum * nasal
            if contact:
                # Excess pressure drives the transient as the oral aperture reopens.
                raw += jet * (
                    3.2 * tract[21] * max(0.0, tract[17] - equilibrium)
                    + drive * 2.8 * constriction**2 * lip_open * (1 - velum)
                )
            else:
                raw += jet * (
                    flow * 2.8 * constriction**2 * lip_open * (1 - velum)
                    + 5 * release * math.exp(-4 * i / len(out))
                )
        elif clear:
            raw += (
                flow
                * (noise - tract[9])
                * 0.48
                * constriction**2
                * (1.0 - velum)
                * lip_open
            )
        radiated = raw - tract[10] + dc * tract[11]
        tract[10], tract[11] = raw, radiated
        if clear:
            # Keep upper resonances out of the nonlinear regime during normal use.
            v = 0.19 * radiated
            out[i] = (
                v / (1.0 + 0.28 * abs(v))
                if abs(v) < 1.0
                else math.copysign(
                    0.78125 + 0.21875 * math.tanh((abs(v) - 1) * 2.79), v
                )
            )
        else:
            out[i] = math.tanh(0.72 * radiated)
