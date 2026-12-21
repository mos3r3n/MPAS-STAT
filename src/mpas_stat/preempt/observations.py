"""Observations and member HofX for the preemptive update, read from the
ensemble-DA ``obsout`` files with the same reader and QC as the
observation-space statistics."""

import os
from dataclasses import dataclass
from typing import Optional

import h5py
import numpy as np

from ..obs.common import resolve_statistics_settings
from ..obs.matching import observation_keys
from ..obs.reader import _HOFX_IS_INNOVATION, _resolve_h5_path, load_observation_data
from ..obs.sensor_config import LATITUDE, get_obs_config, source_obs_name


@dataclass
class ObsVector:
    """Quality-controlled observations, all sensors and variables together."""

    lat: np.ndarray
    lon: np.ndarray
    lnp: np.ndarray             # ln(pressure in hPa); NaN = no vertical position (radiances)
    departure: np.ndarray       # observation minus ensemble-mean HofX
    error: np.ndarray           # observation-error standard deviation
    hofx_pert: np.ndarray       # (nobs, N)
    h_cutoff: np.ndarray        # km
    v_cutoff: np.ndarray        # ln(pressure)
    source: np.ndarray          # index into names
    names: list                 # "<sensor>:<variable>"
    hofx_analysis: Optional[np.ndarray] = None      # (nobs, N) analysis perturbations
    peak_level: Optional[np.ndarray] = None         # radiances: UFO's peak layer, 1 = top; NaN = unknown
    departure_background: Optional[np.ndarray] = None   # EFSO verification: see load_verifying


def standard_pressure(height_km):
    """Pressure (hPa) in the standard atmosphere, isothermal above 11 km."""
    z = np.asarray(height_km, dtype=np.float64) * 1000.0
    with np.errstate(invalid="ignore", over="ignore"):
        return np.where(z < 11000.0,
                        1013.25 * np.maximum(1.0 - 2.25577e-5 * z, 0.0) ** 5.25588,
                        226.32 * np.exp(-(z - 11000.0) / 6341.62))


def _ln_pressure(data, n_obs, surface=False):
    """ln(pressure) from the pressure, else the height, of each observation;
    for surface data also from the elevation of the station."""
    pres = np.full(n_obs, np.nan)
    if data["pres"] is not None:
        value = np.asarray(data["pres"], dtype=np.float64)
        pres = np.where((value > 0.0) & (value < 2000.0), value, np.nan)
    for name in ("hgt", "elevation") if surface else ("hgt",):
        if data.get(name) is None:
            continue
        height = np.asarray(data[name], dtype=np.float64)
        height = np.where(np.abs(height) < 100.0, height, np.nan)
        pres = np.where(np.isfinite(pres), pres, standard_pressure(height))
    return np.log(pres)


def _gnssro_values(members, value, logger, name):
    """Members' HofX as observation equivalents: hofx0_<i> holding the percent
    innovation 100 (O - H_i) / O instead (older files) are converted back."""
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.nanmedian(np.abs(members[0])) / np.nanmedian(np.abs(value))
    if 0.1 < ratio < 10.0:
        return members
    logger.info(f"{name}: hofx0_<i> look like percent innovations; converted to H = O (1 - p/100)")
    return value[None, :] * (1.0 - members / 100.0)


def _gnssro_members(path, variable, data, members, logger, name):
    """GNSS-RO members' HofX as observation equivalents, and the departure.

    MPAS-JEDI writes the simulated bending angle (refractivity) in hofx0_<i>;
    some older files hold the percent innovation 100 (O - H_i) / O there
    instead, which is converted back. The departure is ombg when the file has
    it, else ObsValue minus the members' mean."""
    with h5py.File(path, "r") as f:
        value = np.asarray(f["ObsValue"][variable][:], dtype=np.float64) if "ObsValue" in f else None
        has_ombg = "ombg" in f and variable in f["ombg"]
    if value is None:
        raise ValueError(f"{name}: GNSS-RO needs ObsValue in {path}")
    value = np.where(np.isfinite(value) & (np.abs(value) < 1.0e10), value, np.nan)
    members = _gnssro_values(members, value, logger, name)
    departure = data["innov"] if has_ombg else value - np.nanmean(members, axis=0)
    return members, np.asarray(departure, dtype=np.float64), value


def _analysis_members(path, sensor, variable, bin_method, data, n_member, settings):
    """Members' HofX of the analysis, for the locations of ``data``."""
    analysis = load_observation_data(path, sensor, variable, bin_method, 0, n_member, settings) if path else None
    if analysis is None or analysis["members"] is None:
        return None
    # The two files may store the observations in a different order.
    _, here, there = np.intersect1d(observation_keys(data), observation_keys(analysis),
                                    assume_unique=True, return_indices=True)
    members = np.full((n_member, len(data["lat"])), np.nan)
    members[:, here] = analysis["members"][:, there]
    return members


PEAK_LEVEL = "pressure_level_at_peak_of_weightingfunction"


def _peak_levels(path, channel, n_obs):
    """Layer of the weighting-function peak, UFO's 1-based index from the model
    top (see ``efso.driver.locate_radiances``); NaN where missing, None if the
    file has no such variable for ``channel``.

    MPAS-JEDI ydiags files keep it in the ObsDiag group, one variable per
    channel; the file root and a (location, channel) array are accepted too."""
    if path is None:
        return np.full(n_obs, np.nan)
    with h5py.File(path, "r") as f:
        peak = None
        for name in (f"ObsDiag/{PEAK_LEVEL}_{channel}", f"{PEAK_LEVEL}_{channel}"):
            if name in f:
                peak = np.asarray(f[name][...], dtype=np.float64).reshape(n_obs, -1)[:, 0]
                break
        if peak is None:
            for name in (f"ObsDiag/{PEAK_LEVEL}", PEAK_LEVEL):
                if name in f and f[name].ndim == 2:
                    numbers = (np.asarray(f["Channel"][...]).reshape(-1) if "Channel" in f
                               else np.arange(1, f[name].shape[1] + 1))
                    column = np.flatnonzero(numbers == int(channel))
                    if column.size:
                        peak = np.asarray(f[name][:, int(column[0])], dtype=np.float64)
                    break
    if peak is None:
        return None
    return np.where((peak >= 1) & (peak < 1000), peak, np.nan)


def load_observations(config, logger) -> ObsVector:
    """Read every configured sensor from every file in ``obs_files``.

    A configuration with ``analysis_obs_files`` or ``ydiag_files`` (EFSO)
    also gets the analysis members and the radiances' peak levels."""
    analysis_files = getattr(config, "analysis_obs_files", None)
    ydiag_files = getattr(config, "ydiag_files", None)
    settings = dict(resolve_statistics_settings({}), return_members=True, ensemble_diagnostics=False)
    parts = {key: [] for key in ("lat", "lon", "lnp", "departure", "error", "hofx_pert",
                                 "h_cutoff", "v_cutoff", "source", "hofx_analysis", "peak_level",
                                 "departure_background")}
    names = []
    for i_file, template in enumerate(config.obs_files):
        for sensor, options in config.sensor_options().items():
            sensor_config = get_obs_config(sensor)
            variables = options.get("variables") or sensor_config.variables
            path = _resolve_h5_path(template.replace("{obs}", source_obs_name(sensor)))
            if path is None:
                logger.warning(f"No file for {sensor}: {template}")
                continue
            for variable in variables:
                name = f"{sensor}:{variable}"
                data = load_observation_data(path, sensor, variable, sensor_config.bin_method, 0,
                                             config.n_member, settings)
                if (data is None or data["obserr"] is None or data["members"] is None
                        or (data["innov"] is None and variable not in _HOFX_IS_INNOVATION)):
                    logger.warning(f"{name} skipped: no usable innovation, error or members in {path}")
                    continue
                members = data["members"]
                if variable in _HOFX_IS_INNOVATION:                  # GNSS-RO
                    members, departure_ro, value_ro = _gnssro_members(path, variable, data, members,
                                                                      logger, name)
                    data = dict(data, innov=departure_ro)
                after = None
                if analysis_files:
                    path_analysis = _resolve_h5_path(
                        analysis_files[i_file].replace("{obs}", source_obs_name(sensor)))
                    after = _analysis_members(path_analysis, sensor, variable, sensor_config.bin_method,
                                              data, config.n_member, settings)
                    if after is None:
                        logger.warning(f"{name} skipped: no analysis HofX")
                        continue
                    if variable in _HOFX_IS_INNOVATION:
                        after = _gnssro_values(after, value_ro, logger, name + " (analysis)")
                peak = np.full(members.shape[1], np.nan)
                if ydiag_files and sensor_config.bin_method == LATITUDE:
                    path_ydiag = ydiag_files[i_file].replace("{obs}", source_obs_name(sensor))
                    if not os.path.exists(path_ydiag):
                        logger.warning(f"{name}: no {path_ydiag}, so no vertical localization")
                        path_ydiag = None
                    peak = _peak_levels(path_ydiag, variable, members.shape[1])
                    if peak is None:
                        logger.warning(f"{name}: no {PEAK_LEVEL} for channel {variable} in "
                                       f"{path_ydiag}, so no vertical localization")
                        peak = np.full(members.shape[1], np.nan)
                qc = np.zeros(members.shape[1]) if data["qc"] is None else data["qc"]
                lnp = (np.full(members.shape[1], np.nan) if sensor_config.bin_method == LATITUDE
                       else _ln_pressure(data, members.shape[1], surface=sensor.startswith("sfc")))
                v_cutoff = options.get("vertical_cutoff_lnp", config.vertical_cutoff_lnp)
                departure = np.asarray(data["innov"], dtype=np.float64)
                good = ((qc == 0) & np.all(np.isfinite(members), axis=0)
                        & np.isfinite(departure) & (np.abs(departure) < 1.0e30)
                        & np.isfinite(data["obserr"]))
                other = None
                if getattr(config, "paired_departure", None) is not None:
                    other = config.paired_departure(template, sensor, variable, data)
                    good &= np.isfinite(other)
                if after is not None:
                    good &= np.all(np.isfinite(after), axis=0)
                if sensor_config.bin_method != LATITUDE and v_cutoff:
                    lost = int(np.sum(good & ~np.isfinite(lnp)))
                    if lost:
                        logger.warning(f"{name}: {lost} observations without pressure or height dropped")
                    good &= np.isfinite(lnp)
                count = int(good.sum())
                logger.info(f"{name}: {count} of {good.size} observations used")
                if not count:
                    continue
                if name not in names:
                    names.append(name)
                members = members[:, good]
                for key, value in (
                    ("lat", data["lat"][good]), ("lon", data["lon"][good]), ("lnp", lnp[good]),
                    ("departure", departure[good]), ("error", data["obserr"][good]),
                    ("hofx_pert", (members - members.mean(axis=0)).T),
                    ("h_cutoff", np.full(count, float(options.get("horizontal_cutoff_km",
                                                                  config.horizontal_cutoff_km)))),
                    ("v_cutoff", np.full(count, float(v_cutoff))),
                    ("source", np.full(count, names.index(name))),
                    ("hofx_analysis", None if after is None else (after - after.mean(axis=0)).T[good]),
                    ("peak_level", peak[good]),
                    ("departure_background", None if other is None else other[good]),
                ):
                    if value is not None:
                        parts[key].append(np.asarray(value))
    if not names:
        raise RuntimeError("No usable observations: check obs_files, sensors and n_member")
    return ObsVector(names=names, **{key: np.concatenate(value) for key, value in parts.items() if value})
