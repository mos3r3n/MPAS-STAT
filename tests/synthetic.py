"""Synthetic MPAS and IODA inputs with known errors, for tests and the
documentation gallery (see ``tests/gallery.py``).

Every generator is deterministic (fixed seeds) and takes a ``scale`` that
multiplies the number of observations or mesh cells, so the same data can
be made small for the test suite or large for the gallery figures.

Observation space, cycling DA (:func:`write_obs_da`)
    *control*: deterministic; *test*: a 10-member ensemble with O−A in a
    separate ``_ana`` file, as MPAS–JEDI EnKF writes it. Observation and
    background errors vary with pressure, latitude and time; the analysis is
    optimal for the true errors, but the error the DA assumes
    (``EffectiveError2``) is mis-specified with height. *test* has a smaller
    background error in the mid-troposphere and an under-dispersive
    ensemble above 400 hPa. Sensors: radiosondes (00/12 UTC), aircraft and
    AMSU-A NOAA-18 channels 1–9.

Observation space, forecasts (:func:`write_obs_forecast`)
    ``hofx_forecast`` files for the same two experiments: the forecast
    error grows with lead, and *test* is about 10 % better.

Model space (:func:`write_mpas`)
    A small regional mesh: the verifying analysis is a smooth "truth" and
    each forecast adds an error that grows with height and lead; *test* is
    up to 25 % better around 5.5 km.
"""
import os
from datetime import datetime, timedelta

import h5py
import netCDF4 as nc4
import numpy as np

START = datetime(2024, 9, 13, 0)


def cycles(n, interval_hours=6, start=START):
    """``n`` cycle times from ``start`` every ``interval_hours``."""
    return [start + timedelta(hours=interval_hours * i) for i in range(n)]


# --------------------------------------------------------------------------
# Observation space
# --------------------------------------------------------------------------

def _p_shape(p_hpa):
    """0 at 1000 hPa, 1 at 100 hPa."""
    return np.clip((1000.0 - p_hpa) / 900.0, 0.0, 1.0)


def _true_so(var, p):
    s = _p_shape(p)
    return {"airTemperature": 0.9 + 0.6 * (s - 0.45) ** 2 * 4,
            "windEastward": 1.6 + 1.6 * s, "windNorthward": 1.6 + 1.6 * s,
            "specificHumidity": 1.0e-3 * (1.4 * (1 - s) + 0.1)}[var]


def _assumed_so(var, p):
    s = _p_shape(p)
    return {"airTemperature": np.full_like(p, 1.2),
            "windEastward": 2.6 + 0.4 * s, "windNorthward": 2.6 + 0.4 * s,
            "specificHumidity": 1.0e-3 * (1.2 * (1 - s) + 0.2)}[var]


def _true_sb(var, p, lat, t, exp):
    s = _p_shape(p)
    base = {"airTemperature": 0.7 + 0.5 * s, "windEastward": 1.8 + 1.2 * s,
            "windNorthward": 1.8 + 1.2 * s,
            "specificHumidity": 1.0e-3 * (1.2 * (1 - s) + 0.1)}[var]
    base = base * (1 + 0.35 * (np.abs(lat) / 90)) * (1 + 0.15 * np.sin(2 * np.pi * t / 8))
    if exp == "test":
        base = base * (1 - 0.18 * np.exp(-((p - 500) / 180) ** 2))
    return base


def _background_value(var, p):
    """A plausible observed value, so H(x) and O carry a real signal."""
    s = _p_shape(p)
    return {"airTemperature": 288.0 - 70.0 * s, "windEastward": 5.0 + 25.0 * s,
            "windNorthward": 2.0 + 3.0 * s,
            "specificHumidity": 1.2e-2 * (1 - s) ** 3 + 2.0e-6}[var]


def _write_h5(path, meta, groups):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with h5py.File(path, "w") as f:
        for name, data in [("MetaData", meta)] + list(groups.items()):
            grp = f.create_group(name)
            for k, v in data.items():
                grp[k] = v


def _split_ensemble(groups):
    """Background and analysis files of an ensemble run."""
    bg = {k: v for k, v in groups.items() if k not in ("oman", "EffectiveQC2")}
    an = {k: groups[k] for k in ("ObsValue", "oman", "EffectiveQC2", "EffectiveError2", "ObsError")}
    an.update({k: v for k, v in groups.items() if k.startswith("hofx0_") or k == "ObsType"})
    return bg, an


CONV_SENSORS = {
    "aircraft": (["windEastward", "windNorthward", "airTemperature"], 15000),
    "sondes": (["windEastward", "windNorthward", "airTemperature", "specificHumidity"], 25000),
}
AMSUA_SO = np.array([3, 2.5, 2, 0.6, 0.30, 0.25, 0.25, 0.30, 0.35])
AMSUA_ASSUMED = np.array([3, 2.5, 2, 0.5, 0.35, 0.35, 0.35, 0.35, 0.40])
AMSUA_SB = np.array([2, 1.5, 1, 0.4, 0.25, 0.22, 0.22, 0.28, 0.35])
AMSUA_TB = np.array([240, 230, 225, 250, 245, 235, 225, 218, 215], dtype=float)


def write_obs_da(root, n_cycles=12, scale=1.0, n_member=10, seed=42):
    """Cycling DA output of *control* (deterministic) and *test* (ensemble)
    under ``<root>/<exp>/CyclingDA/<cycle>/dbOut/``. Returns the cycles."""
    rng = np.random.default_rng(seed)
    times = cycles(n_cycles)
    for exp, nm in (("control", 1), ("test", n_member)):
        for it, c in enumerate(times):
            cyc = c.strftime("%Y%m%d%H")
            d = os.path.join(root, exp, "CyclingDA", cyc, "dbOut")
            srng = np.random.default_rng(int(cyc))      # same locations in both experiments
            sensors = ["aircraft"] + (["sondes"] if c.hour in (0, 12) else [])
            for sensor in sensors:
                vars_, n_full = CONV_SENSORS[sensor]
                n = max(200, int(n_full * scale))
                lat, lon = srng.uniform(-80, 80, n), srng.uniform(0, 360, n)
                p = srng.uniform(100 if sensor == "sondes" else 150, 1000, n)
                meta = {"latitude": lat, "longitude": lon, "pressure": p * 100.0}
                G = {k: {} for k in ("ObsValue", "ombg", "oman", "EffectiveQC0", "EffectiveQC2",
                                     "EffectiveError2", "ObsError")}
                G.update({f"hofx0_{k + 1}": {} for k in range(nm if nm > 1 else 0)})
                for v in vars_:
                    so, sb = _true_so(v, p), _true_sb(v, p, lat, it, exp)
                    bias = 0.25 * _p_shape(p) if v == "airTemperature" and exp == "control" else 0.0
                    xb = sb * rng.standard_normal(n) + bias
                    y = so * rng.standard_normal(n)
                    xa = xb + sb**2 / (sb**2 + so**2) * (y - xb)
                    qc = np.where(rng.random(n) < 0.04, 10, 0).astype("i4")
                    # signal + noise: the departures y - xb do not depend on the signal
                    sig = _background_value(v, p) + 0.5 * so * np.sin(np.radians(lat) * 3)
                    G["ObsValue"][v] = sig + y
                    G["ombg"][v], G["oman"][v] = y - xb, y - xa
                    G["EffectiveQC0"][v] = qc
                    G["EffectiveQC2"][v] = qc
                    G["EffectiveError2"][v] = _assumed_so(v, p)
                    G["ObsError"][v] = _assumed_so(v, p)
                    if nm > 1:
                        disp = np.where(p < 400, 0.7, 1.0)          # under-dispersive aloft
                        m = xb[None] + disp * sb * rng.standard_normal((nm, n))
                        m -= m.mean(0) - xb
                        for k in range(nm):
                            G[f"hofx0_{k + 1}"][v] = sig + m[k]
                if sensor == "sondes":
                    G["ObsType"] = {v: np.full(n, 120, "i4") for v in vars_}
                _write_sensor(d, sensor, meta, G, nm)

            n = max(200, int(12000 * scale))
            lat, lon = srng.uniform(-80, 80, n), srng.uniform(0, 360, n)
            sb = AMSUA_SB[None] * (1 + 0.4 * np.abs(lat)[:, None] / 90) * (0.85 if exp == "test" else 1.0)
            xb = sb * rng.standard_normal((n, 9))
            y = AMSUA_SO[None] * rng.standard_normal((n, 9))
            xa = xb + sb**2 / (sb**2 + AMSUA_SO**2) * (y - xb)
            sig = AMSUA_TB[None] + 8.0 * np.cos(np.radians(lat))[:, None]
            bt = "brightnessTemperature"
            G = {"ObsValue": {bt: sig + y}, "ombg": {bt: y - xb}, "oman": {bt: y - xa},
                 "EffectiveQC0": {bt: np.zeros((n, 9), "i4")},
                 "EffectiveQC2": {bt: np.zeros((n, 9), "i4")},
                 "EffectiveError2": {bt: np.tile(AMSUA_ASSUMED, (n, 1))},
                 "ObsError": {bt: np.tile(AMSUA_ASSUMED, (n, 1))}}
            for k in range(nm if nm > 1 else 0):
                G[f"hofx0_{k + 1}"] = {bt: sig + xb + sb * rng.standard_normal((n, 9))}
            _write_sensor(d, "amsua_n18", {"latitude": lat, "longitude": lon}, G, nm)
    return times


def _write_sensor(dbout, sensor, meta, groups, n_member):
    if n_member > 1:            # ensemble: O−A in a separate file
        bg, an = _split_ensemble(groups)
        _write_h5(os.path.join(dbout, f"obsout_da_{sensor}.h5"), meta, bg)
        _write_h5(os.path.join(dbout, f"obsout_da_{sensor}_ana.h5"), meta, an)
    else:
        _write_h5(os.path.join(dbout, f"obsout_da_{sensor}.h5"), meta, groups)


def write_obs_forecast(root, n_cycles=4, leads=(12, 24, 36, 48), scale=1.0, seed=7):
    """``hofx_forecast`` output of *control* and *test* under
    ``<root>/<exp>/HofX/<init>/f<HHH>/dbOut/``, for radiosondes, inits every
    12 h. The forecast error is sqrt(sb^2 (1 + lead/12)), *test* 10 %
    smaller. Returns the init times."""
    rng = np.random.default_rng(seed)
    inits = cycles(n_cycles, 12)
    vars_, n_full = CONV_SENSORS["sondes"]
    for exp in ("control", "test"):
        for it, c in enumerate(inits):
            for lead in leads:
                valid = c + timedelta(hours=lead)
                srng = np.random.default_rng(int(valid.strftime("%Y%m%d%H")))
                n = max(200, int(n_full * scale))
                lat, lon = srng.uniform(-80, 80, n), srng.uniform(0, 360, n)
                p = srng.uniform(100, 1000, n)
                meta = {"latitude": lat, "longitude": lon, "pressure": p * 100.0}
                G = {k: {} for k in ("ObsValue", "hofx", "EffectiveQC0", "ObsType")}
                for v in vars_:
                    so = _true_so(v, p)
                    sf = _true_sb(v, p, lat, it, "control") * np.sqrt(1 + lead / 12.0)
                    if exp == "test":
                        sf = sf * 0.9
                    sig = _background_value(v, p)
                    y = so * rng.standard_normal(n)
                    G["ObsValue"][v] = sig + y
                    G["hofx"][v] = sig + sf * rng.standard_normal(n)
                    G["EffectiveQC0"][v] = np.where(rng.random(n) < 0.03, 10, 0).astype("i4")
                    G["ObsType"][v] = np.full(n, 120, "i4")
                d = os.path.join(root, exp, "HofX", c.strftime("%Y%m%d%H"), f"f{lead:03d}", "dbOut")
                _write_h5(os.path.join(d, "obsout_hofx_sondes.h5"), meta, G)
    return inits


# --------------------------------------------------------------------------
# Model space
# --------------------------------------------------------------------------

NZ = 12


def _mesh(n_cells, seed=1234):
    rng = np.random.default_rng(seed)
    return rng.uniform(21.0, 44.0, n_cells), rng.uniform(101.0, 133.0, n_cells)


def _write_mpas_file(path, lat, lon, truth_rng, err_rng, err_scale, mid_gain=0.0):
    """One MPAS file: truth plus an error of relative size ``err_scale``
    (0 for the analysis), larger aloft except for humidity, and reduced by
    the fraction ``mid_gain`` around 5.5 km."""
    n = lat.size
    os.makedirs(os.path.dirname(path), exist_ok=True)
    z = np.linspace(0.0, 16000.0, NZ + 1)[None, :] + np.zeros((n, 1))
    zm = 0.5 * (z[:, :-1] + z[:, 1:])
    s = zm / 16000.0                                   # 0 at the ground, 1 at the top
    shape = (0.6 + 0.8 * s) * (1 - mid_gain * np.exp(-((zm - 5500.0) / 2500.0) ** 2))
    latw = np.sin(np.radians(lat))[:, None]
    noise = truth_rng.standard_normal                  # same truth in every experiment

    def err(size):
        return err_scale * err_rng.standard_normal(size)

    with nc4.Dataset(path, "w") as ds:
        ds.createDimension("Time", None)
        ds.createDimension("nCells", n)
        ds.createDimension("nVertLevels", NZ)
        ds.createDimension("nVertLevelsP1", NZ + 1)
        ds.createVariable("latCell", "f8", ("nCells",))[:] = np.radians(lat)
        ds.createVariable("lonCell", "f8", ("nCells",))[:] = np.radians(lon)
        ds.createVariable("zgrid", "f8", ("nCells", "nVertLevelsP1"))[:] = z
        dims = ("Time", "nCells", "nVertLevels")
        ds.createVariable("pressure", "f8", dims)[0] = 101325.0 * np.exp(-zm / 7500.0)
        ds.createVariable("theta", "f8", dims)[0] = (
            300.0 + zm / 250.0 - 6 * latw + 0.5 * noise((n, NZ)) + 0.8 * shape * err((n, NZ)))
        qv = 0.016 * np.exp(-zm / 2500.0) * (1 - 0.3 * latw) * (1 + 0.05 * noise((n, NZ)))
        ds.createVariable("qv", "f8", dims)[0] = np.clip(
            qv * (1 + 0.12 * (1 - s) * err((n, NZ))), 1e-7, None)
        ds.createVariable("uReconstructZonal", "f8", dims)[0] = (
            5.0 + 30.0 * np.exp(-((zm - 11000.0) / 3000.0) ** 2) * (0.5 + latw)
            + 2.0 * noise((n, NZ)) + 2.0 * shape * err((n, NZ)))
        ds.createVariable("uReconstructMeridional", "f8", dims)[0] = (
            1.0 + 2.0 * noise((n, NZ)) + 2.0 * shape * err((n, NZ)))
        for name, base, amp in (("u10", 3.0, 1.5), ("v10", 1.0, 1.5), ("t2m", 295.0, 1.0)):
            ds.createVariable(name, "f8", ("Time", "nCells"))[0] = base + amp * noise(n) + amp * err(n)
        ds.createVariable("q2", "f8", ("Time", "nCells"))[0] = 0.012 + 0.001 * noise(n) * (1 + err(n))
        ds.createVariable("surface_pressure", "f8", ("Time", "nCells"))[0] = (
            100500.0 + 300.0 * noise(n) + 80.0 * err(n))


def write_mpas(root, n_cycles=5, leads=(6, 12), n_cells=400, seed=11):
    """MPAS analyses and forecasts of *exp_control* and *exp_test* under
    ``<root>/<exp>/<cycle>/{init,fcst}.<date>.nc`` and ``.../f<HHH>/``.
    Returns a list of (exp, cycle, lead or None, init path, forecast path)."""
    lat, lon = _mesh(n_cells)
    runs = []
    for exp, mid_gain in (("exp_control", 0.0), ("exp_test", 0.25)):
        for ic, cyc in enumerate(cycles(n_cycles)):
            c = cyc.strftime("%Y%m%d%H")
            for lead in (None,) + tuple(leads):
                valid = cyc + timedelta(hours=lead or 0)
                vd = valid.strftime("%Y-%m-%d_%H.00.00")
                sub = os.path.join(root, exp, c, *(() if lead is None else (f"f{lead:03d}",)))
                tseed = int(valid.strftime("%Y%m%d%H"))
                eseed = seed + 1000 * ic + (lead or 0) + (0 if exp == "exp_control" else 7)
                err_scale = (1.0 + (lead or 6) / 12.0) / 1.5
                init = os.path.join(sub, f"init.{vd}.nc")
                fcst = os.path.join(sub, f"fcst.{vd}.nc")
                _write_mpas_file(init, lat, lon, np.random.default_rng(tseed),
                                 np.random.default_rng(eseed), 0.0)
                _write_mpas_file(fcst, lat, lon, np.random.default_rng(tseed),
                                 np.random.default_rng(eseed + 1), err_scale, mid_gain)
                runs.append((exp, c, lead, init, fcst))
    return runs
