"""Verifying observations for EFSO: the forecasts' HofX at the verification
time, on one common sample for the forecasts from the analysis and from the
background."""

from types import SimpleNamespace

import numpy as np

from ..obs.common import resolve_statistics_settings
from ..obs.matching import paired_indices
from ..obs.reader import _resolve_h5_path, load_observation_data
from ..obs.sensor_config import get_obs_config, source_obs_name
from ..preempt.config import sensor_options
from ..preempt.observations import ObsVector, load_observations


def load_verifying(config, logger) -> ObsVector:
    """Verifying observations with the members' HofX (``hofx_pert``) and their
    mean departure; for method "ensemble" also ``departure_background``, the
    departure of the forecast from the background.

    Observations are kept only where both forecasts passed QC."""
    sensors = config.verify_sensors or config.sensors
    pairs = None
    if config.method == "ensemble":
        pairs = _BackgroundDepartures(config.verify_obs_files, config.verify_background_files, config.n_member)
    view = SimpleNamespace(
        obs_files=config.verify_obs_files, n_member=config.n_member, horizontal_cutoff_km=0.0,
        # Any non-zero value: observations without a level cannot be verified,
        # because the weights depend on the level.
        vertical_cutoff_lnp=1.0, paired_departure=pairs,
        sensor_options=lambda: {name: {"variables": options.get("variables")}
                                for name, options in sensor_options(sensors).items()})
    logger.info("Verifying observations:")
    verifying = load_observations(view, logger)
    located = np.isfinite(verifying.lnp)
    if not located.all():
        dropped = sorted({verifying.names[i] for i in np.unique(verifying.source[~located])})
        logger.warning(f"Not used for verification, because they have no level: {', '.join(dropped)}")
        verifying = _subset(verifying, located)
    return verifying


def _subset(obs, keep):
    """The kept observations, with sources renumbered."""
    if not keep.any():
        raise RuntimeError("No verifying observation has a pressure or height")
    used, source = np.unique(obs.source[keep], return_inverse=True)
    values = {name: getattr(obs, name)[keep] for name in
              ("lat", "lon", "lnp", "departure", "error", "hofx_pert", "h_cutoff", "v_cutoff")}
    after = None if obs.departure_background is None else obs.departure_background[keep]
    return ObsVector(source=source.reshape(-1), names=[obs.names[i] for i in used], departure_background=after, **values)


class _BackgroundDepartures:
    """Departure of the forecast from the background for the observations of
    the members' file, NaN where it is missing or failed QC."""

    def __init__(self, files, background_files, n_member):
        self.background = dict(zip(files, background_files))
        self.n_member = n_member
        self.settings = resolve_statistics_settings({})

    def __call__(self, template, sensor, variable, data):
        out = np.full(len(data["lat"]), np.nan)
        path = _resolve_h5_path(self.background[template].replace("{obs}", source_obs_name(sensor)))
        if path is None:
            return out
        other = load_observation_data(path, sensor, variable, get_obs_config(sensor).bin_method, 0, 1, self.settings)
        if other is None or other["innov"] is None:
            return out
        here, there = paired_indices(data, other)
        out[here] = np.asarray(other["innov"], dtype=np.float64)[there]
        return np.where(np.abs(out) < 1.0e30, out, np.nan)      # fill values
