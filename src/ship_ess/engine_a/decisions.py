"""Phase 5 decision suite (Section "Storage and reserve decisions" of the paper).

All quantities are per unit of mean load (mean load = 1 kW, so energies are in kWh per kW of mean load).
Windows are wind power in p.u. of installed capacity, shape (N, T) at time step dt (hours).

D1  storage energy to firm a constant power (sequent-peak recursion, Eq. eq:sequentpeak); design value = P95 over windows
D2  down-ramp reserve R_h = Q_0.99 of C (x_t - x_{t+h}), h = 1, 3 h
D4  sizing regret (Eq. eq:regret): storage size chosen on generated windows, evaluated on the real test windows, using the
    rule-based dispatch below (battery first, then diesel with minimum load and minimum up/down times).

The load shapes, genset model and cost values are stylized assumptions, listed in PARAMS so they are logged with the results.
"""
import numpy as np

PARAMS = dict(
    eta=0.9,                  # battery round-trip efficiency (applied on charge)
    soc0=0.5,                 # initial state of charge, fraction of E
    e_over_p=4.0,             # battery energy-to-power ratio (h)
    diesel_rating=1.3,        # genset rating, multiple of mean load (covers the load peak of L2/L3)
    diesel_min=0.3,           # minimum loading, fraction of rating
    min_up=2, min_down=2,     # minimum up and down times (h)
    fuel_a=0.08145, fuel_b=0.246,   # L/h per kW rated, L/kWh output (HOMER linear fuel-curve form; values as in Dufo-Lopez et al. 2024, REE&PQJ, no primary source)
    c_fuel=1.0,               # $/L marine gas oil
    c_ens=10.0,               # $/kWh value of lost load
    c_E=300.0, c_P=150.0,     # $/kWh, $/kW (as in the companion project)
    crf=0.149,                # capital recovery factor, 8 %, 10 years
    e_grid=np.arange(0.0, 24.01, 0.25),  # candidate storage sizes, hours of mean load
)
PHI = (0.3, 0.5, 0.7)
PENETRATION = (0.3, 0.6, 1.0)
LOADS = ("L1", "L2", "L3")


def load_profile(kind, t_start, T, dt=1.0):
    """(N, T) load with mean ~1. t_start: numpy datetime64 window starts (for hour of day and day of week)."""
    t0 = np.asarray(t_start, dtype="datetime64[h]")
    hours = t0[:, None] + (np.arange(T) * dt).astype("timedelta64[h]")
    hod = (hours - hours.astype("datetime64[D]")).astype(int)
    dow = ((hours.astype("datetime64[D]").astype(int) + 3) % 7)          # 0 = Monday
    if kind == "L1":                                                      # offshore platform: constant critical load
        return np.ones(hours.shape)
    # vessel hotel/auxiliary load: low at night, morning and evening peaks
    diurnal = 0.85 + 0.15 * np.exp(-0.5 * ((hod - 8) / 2.0) ** 2) + 0.3 * np.exp(-0.5 * ((hod - 19) / 2.5) ** 2)
    if kind == "L2":
        return diurnal / diurnal.mean()
    if kind == "L3":                                                      # port microgrid: working-day shape, weekend 0.75
        work = 0.7 + 0.5 * ((hod >= 7) & (hod <= 18)) + 0.15 * np.exp(-0.5 * ((hod - 19) / 2.0) ** 2)
        work = work * np.where(dow >= 5, 0.75, 1.0)
        return work / work.mean()
    raise KeyError(kind)


def sequent_peak(x, C, phi, xbar, eta=PARAMS["eta"], dt=1.0):
    """D1: per-window required storage energy to firm P = phi*C*xbar (Eq. eq:sequentpeak)."""
    p = phi * C * xbar
    w = C * x
    K = np.zeros(len(x))
    E = np.zeros(len(x))
    for t in range(x.shape[1]):
        K = np.maximum(0.0, K + dt * np.maximum(p - w[:, t], 0) - eta * dt * np.maximum(w[:, t] - p, 0))
        E = np.maximum(E, K)
    return E


def reserve(x, C, h, q=0.99):
    """D2: Q_q of the h-step down-ramps C (x_t - x_{t+h}), pooled over windows."""
    return float(np.quantile(C * (x[:, :-h] - x[:, h:]), q))


def _min3(a, b, c):
    return np.minimum(np.minimum(a, b), c)


def dispatch(x, load, C, E, p=PARAMS, dt=1.0):
    """Rule-based dispatch for storage sizes E (shape (K,)). Returns per-window (N, K) fuel [L] and ENS [kWh].
    Battery serves the net load first, diesel second; diesel runs at >= min load, keeps min up/down times,
    and its output above the net load charges the battery (the rest is dumped)."""
    N, T = x.shape
    E = np.asarray(E, float)[None, :]
    P = E / p["e_over_p"]
    Dr = p["diesel_rating"]
    Dmin = p["diesel_min"] * Dr
    soc = np.broadcast_to(p["soc0"] * E, (N, E.shape[1])).copy()
    on = np.zeros_like(soc, dtype=bool)
    since = np.full(soc.shape, 10 ** 6)          # hours since last state change
    fuel = np.zeros_like(soc)
    ens = np.zeros_like(soc)
    for t in range(T):
        net = (load[:, t] - C * x[:, t])[:, None]
        surplus = np.maximum(-net, 0)
        need = np.maximum(net, 0)
        # charge from wind surplus
        ch = _min3(surplus, P, (E - soc) / (p["eta"] * dt))
        soc = soc + p["eta"] * ch * dt
        # discharge
        dis = _min3(need, P, soc / dt)
        soc = soc - dis * dt
        resid = need - dis
        # diesel state machine
        want = resid > 1e-9
        can_start = ~on & want & (since >= p["min_down"])
        can_stop = on & ~want & (since >= p["min_up"])
        new_on = (on | can_start) & ~can_stop
        since = np.where(new_on != on, 1, since + 1)
        on = new_on
        out = np.where(on, np.clip(resid, Dmin, Dr), 0.0)
        served = np.minimum(out, resid)
        extra = out - served                       # above the net load -> battery, rest dumped
        ch2 = _min3(extra, np.maximum(P - ch, 0), (E - soc) / (p["eta"] * dt))
        soc = soc + p["eta"] * ch2 * dt
        ens += (resid - served) * dt
        fuel += np.where(on, p["fuel_a"] * Dr + p["fuel_b"] * out, 0.0) * dt
    return fuel, ens


def cost_curve(x, load, C, p=PARAMS, dt=1.0):
    """J(E; X) of Eq. eq:cost on the candidate grid: capital (annualized to the window length) + mean operating cost."""
    E = p["e_grid"]
    fuel, ens = dispatch(x, load, C, E, p, dt)
    T_h = x.shape[1] * dt
    capex = p["crf"] * (p["c_E"] * E + p["c_P"] * E / p["e_over_p"]) * T_h / 8760.0
    return capex + (p["c_fuel"] * fuel + p["c_ens"] * ens).mean(axis=0)


def regret(J_gen, J_real):
    """Eq. eq:regret: relative extra cost on the real windows of the size chosen with the generated ones."""
    k_gen, k_real = int(np.argmin(J_gen)), int(np.argmin(J_real))
    return float((J_real[k_gen] - J_real[k_real]) / J_real[k_real]), k_gen, k_real
