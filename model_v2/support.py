"""Decide whether a runner has enough history to compare two paces.

v1 also needed close matches on temperature, humidity and altitude for the same
runs, which hid the comparison for almost every plan. v2 asks for ten runs close
in pace and duration, and a temperature inside the range already seen.
The looser rule was chosen on development runs, where errors were lower inside it.
"""
import numpy as np

PACE_STEP = 0.5
MIN_MATCHES = 10
V1_FIELDS = ["pace_min_mile", "duration_minutes", "temperature_c", "humidity_percent", "mean_altitude_m"]
V1_LIMITS = [0.5, 10, 3, 10, 100]
V2_FIELDS = ["pace_min_mile", "duration_minutes"]
V2_LIMITS = [0.5, 15]


def both_paces(history, plans, fields, limits):
    """True where the planned pace and the slower pace each have enough close runs."""
    past = history[fields].to_numpy(float)
    result = []
    for plan in plans[fields].to_numpy(float):
        counts = []
        for step in (0, PACE_STEP):
            option = plan.copy()
            option[0] += step
            counts.append((np.abs(past - option) <= np.array(limits) + 1e-9).all(axis=1).sum())
        result.append(min(counts) >= MIN_MATCHES)
    return np.array(result, dtype=bool)


def v1_support(history, plans):
    return both_paces(history, plans, V1_FIELDS, V1_LIMITS)


def v2_support(history, plans):
    temperature = plans["temperature_c"]
    seen = temperature.between(history["temperature_c"].min(), history["temperature_c"].max())
    return both_paces(history, plans, V2_FIELDS, V2_LIMITS) & seen.to_numpy()
