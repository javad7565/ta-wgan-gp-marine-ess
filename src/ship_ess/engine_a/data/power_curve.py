"""Turbine power curve: convert wind speed (m/s) to electrical power (kW)."""

import numpy as np


def power_from_speed(v_ms, rated_kw, v_cut_in=3.0, v_rated=12.0, v_cut_out=25.0):
    """Standard piecewise-cubic wind-turbine power curve.

    Parameters
    ----------
    v_ms : float or np.ndarray   wind speed(s) in m/s (>= 0)
    rated_kw : float             turbine rated electrical power (kW)
    v_cut_in, v_rated, v_cut_out : float   curve breakpoints (m/s)

    Returns
    -------
    np.ndarray (same shape as v_ms, float) power in kW.
    """
    v = np.asarray(v_ms, dtype=float)

    cubic_num = v**3 - v_cut_in**3
    cubic_den = v_rated**3 - v_cut_in**3
    cubic_power = rated_kw * cubic_num / cubic_den

    in_cubic = (v >= v_cut_in) & (v < v_rated)
    in_rated = (v >= v_rated) & (v <= v_cut_out)

    power = np.where(in_cubic, cubic_power, np.where(in_rated, rated_kw, 0.0))
    return power
