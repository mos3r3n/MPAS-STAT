"""Preemptive-forecast stage: update an existing ensemble forecast with
observations that arrived after it started, without running the model.

The weights an ensemble transform filter gives the members at the
observation time are applied to the members' forecasts at a later valid
time (Etherton 2007; Madaus and Hakim 2015; Brook et al. 2026). The result is written as MPAS files that the
model-space statistics read like any other forecast. Entry point:
:func:`run_preempt`.
"""

import csv
import logging
import os
import time
from contextlib import ExitStack
from typing import Dict, List, Optional

import netCDF4 as nc4
import numpy as np
from scipy.spatial import cKDTree

from ..model.driver import setup_logger
from ..model.variables import extract_mpas_variables_list
from .config import DEFAULT_VARIABLES, PreemptConfig
from .flow import MeshSmoother, normalize, smooth_observations, solve
from .observations import ObsVector, load_observations
from .weights import (
    WeightField,
    compute_weights,
    unit_vectors,
    upstream,
    weight_levels,
    weight_points,
)

# Mixing ratios and precipitation stay non-negative after the update.
_NON_NEGATIVE = {"qv", "qc", "qi", "qr", "qs", "qg", "qh", "q2", "rainc", "rainnc"}

# Written unchanged from the input file when present.
_COPIED = ["xtime", "initial_time", "latCell", "lonCell", "pressure_base"]

_SUB_BLOCK = 128        # cells whose full (level, N, N) weights are held at once


def select_variables(dataset, config: PreemptConfig) -> List[str]:
    """Fields to update: the configured ones (all must exist), or those of
    ``DEFAULT_VARIABLES`` that are in the file."""
    names = config.variables or [v for v in DEFAULT_VARIABLES if v in dataset.variables]
    for name in names:
        if name not in dataset.variables:
            raise ValueError(f"Variable {name} is not in {dataset.filepath()}")
        if dataset.variables[name].dimensions not in (("Time", "nCells"), ("Time", "nCells", "nVertLevels")):
            raise ValueError(f"Variable {name} is not a (Time, nCells[, nVertLevels]) field")
    if not names:
        raise ValueError(f"None of the default variables are in {dataset.filepath()}")
    return list(names)


def _create_output(path: str, source, variables: List[str], note: str):
    """New file with the updated variables (filled later) and the copied ones."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    out = nc4.Dataset(path, "w", format="NETCDF4")
    out.setncatts({name: source.getncattr(name) for name in source.ncattrs()})
    out.setncattr("preemptive_forecast", note)
    out.set_fill_off()
    for name in variables + [v for v in _COPIED if v in source.variables and v not in variables]:
        var = source.variables[name]
        for dim in var.dimensions:
            if dim not in out.dimensions:
                size = source.dimensions[dim]
                out.createDimension(dim, None if size.isunlimited() else len(size))
        attributes = {k: var.getncattr(k) for k in var.ncattrs()}
        new = out.createVariable(name, var.dtype, var.dimensions,
                                 fill_value=attributes.pop("_FillValue", None))
        new.setncatts(attributes)
        if name not in variables:
            new[:] = var[:]
    return out


def _read(dataset, name: str, cells: slice) -> np.ndarray:
    """One field at time 0 for a slice of cells, missing values as NaN."""
    return np.ma.filled(np.ma.asarray(dataset.variables[name][0, cells]).astype(np.float64), np.nan)


def _read_pressure(dataset, cells: slice) -> np.ndarray:
    """Pressure (hPa) for a slice of cells."""
    if "pressure" in dataset.variables:
        return _read(dataset, "pressure", cells) / 100.0
    base = np.ma.filled(dataset.variables["pressure_base"][0, cells].astype(np.float64), np.nan)
    return (base + _read(dataset, "pressure_p", cells)) / 100.0


def _mean_wind_at_points(config: PreemptConfig, cell_xyz, point_xyz, levels):
    """Ensemble-mean wind (u, v) at the weight points and levels, averaged
    over the cells nearest to each point."""
    total = None
    for member in range(1, config.n_member + 1):
        fields = extract_mpas_variables_list(config.forecast_file.format(member), ["U", "V", "P"])
        stack = np.stack([np.asarray(fields[name], dtype=np.float64) for name in ("U", "V", "P")])
        total = stack if total is None else total + stack
    u, v, p = total / config.n_member
    return wind_at_points(u, v, np.log(p / 100.0), cell_xyz, point_xyz, levels)


def wind_at_points(u, v, lnp, cell_xyz, point_xyz, levels):
    """Wind (2, npoint, nlevel) at points and levels in ln(pressure), averaged
    over the cells nearest to each point."""
    n_point = len(point_xyz)
    _, owner = cKDTree(point_xyz).query(cell_xyz)
    count = np.bincount(owner, minlength=n_point)
    empty = count == 0
    _, nearest = cKDTree(cell_xyz).query(point_xyz)
    out = np.empty((2, n_point, len(levels)))
    means = []
    for field in (u, v, lnp):
        mean = np.stack([np.bincount(owner, field[:, k], minlength=n_point) for k in range(field.shape[1])], axis=1)
        mean /= np.maximum(count, 1)[:, None]
        mean[empty] = field[nearest[empty]]
        means.append(mean)
    for i in range(n_point):
        order = np.argsort(means[2][i])
        for c in range(2):
            out[c, i] = np.interp(levels, means[2][i][order], means[c][i][order])
    return out


def build_weights(config: PreemptConfig, obs: ObsVector, cell_lat, cell_lon, logger,
                  advect: bool = True) -> WeightField:
    """Weight field for the mesh; ``advect=False`` ignores ``advection_factor``."""
    h_cutoffs = obs.h_cutoff[obs.h_cutoff > 0]
    levels = weight_levels(obs.lnp, obs.v_cutoff, config.weight_spacing_lnp)
    if h_cutoffs.size == 0:
        lat, lon, radius = cell_lat[:1], cell_lon[:1], 0.0      # same weights everywhere
    else:
        spacing = config.weight_spacing_km
        if spacing is None:
            spacing = 0.25 * float(h_cutoffs.min())
        lat, lon, radius = weight_points(cell_lat, cell_lon, spacing)
    centers = (None, None)
    if advect and config.advection_factor and h_cutoffs.size:
        u, v = _mean_wind_at_points(config, unit_vectors(cell_lat, cell_lon), unit_vectors(lat, lon), levels)
        shape = (len(lat), len(levels))
        centers = upstream(np.broadcast_to(lat[:, None], shape), np.broadcast_to(lon[:, None], shape),
                           u, v, config.advection_factor * config.hours_after_obs)
    mean_only = config.update == "mean"
    gigabytes = 4e-9 * len(lat) * len(levels) * config.n_member ** (1 if mean_only else 2)
    logger.info(f"Computing weights at {len(lat)} points x {len(levels)} levels ({gigabytes:.2f} GB)")
    return compute_weights(obs, lat, lon, levels, radius, rtpp=config.rtpp, mean_only=mean_only,
                           center_lat=centers[0], center_lon=centers[1], n_threads=config.n_processes)


class DistanceUpdate:
    """Member increments from local weights (``localization: distance``)."""

    def __init__(self, config, obs, cell_lat, cell_lon, logger, advect=True):
        self.factor = 1.0 - config.rtbf
        self.mean_only = config.update == "mean"
        self.lat, self.lon = cell_lat, cell_lon
        self.weights = build_weights(config, obs, cell_lat, cell_lon, logger, advect)
        self._matrix = None

    def prepare(self, read_perturbations, blocks, variables) -> None:
        """Nothing to read in advance."""

    def start_block(self, cells) -> None:
        """Interpolation weights for one block of cells."""
        self._matrix = self.weights.horizontal(self.lat[cells], self.lon[cells])

    def _apply(self, pert, d):
        if self.mean_only:
            return np.broadcast_to(np.einsum("czfn,czn->czf", pert, d)[..., None], pert.shape)
        return pert @ d

    def increments(self, names, pert, lnp) -> np.ndarray:
        """Increments for perturbations (cell, level, field, N)."""
        out = np.empty_like(pert)
        for lo in range(0, len(pert), _SUB_BLOCK):
            sub = slice(lo, lo + _SUB_BLOCK)
            out[sub] = self._apply(pert[sub], self.weights.at(self._matrix[sub], lnp[sub])) * self.factor
        return out

    def at_observations(self, obs) -> np.ndarray:
        """Increments of the members' HofX (nobs, N); NaN where the
        observation has no level to interpolate the weights to."""
        out = np.full(obs.hofx_pert.shape, np.nan)
        usable = np.flatnonzero(np.isfinite(obs.lnp) | (len(self.weights.levels) == 1))
        for lo in range(0, len(usable), _SUB_BLOCK):
            idx = usable[lo:lo + _SUB_BLOCK]
            d = self.weights.at(self.weights.horizontal(obs.lat[idx], obs.lon[idx]), obs.lnp[idx][:, None])
            out[idx] = self._apply(obs.hofx_pert[idx][:, None, None, :], d)[:, 0, 0]
        return out


def check_eigenproblem(n_mod, n_obs, logger, memory_bytes=None):
    """Stop before an eigenproblem that cannot fit in memory.

    ``solve`` holds a dense (n, n) matrix with n = min(modulated members,
    observations), its eigenvectors and a work copy: about 3 n^2 doubles.
    With 80 members that is 88,560 modulated members, ~190 GB."""
    n = min(n_mod, n_obs)
    need = 3.0 * 8.0 * n * n
    if memory_bytes is None:
        try:
            memory_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (AttributeError, ValueError, OSError):
            memory_bytes = None
    if memory_bytes and need > memory_bytes:
        raise MemoryError(
            f"localization 'flow' needs about {need / 1e9:.0f} GB for a {n} x {n} eigenproblem, "
            f"more than this node's {memory_bytes / 1e9:.0f} GB: use fewer members, thin the "
            "observations, or use localization 'distance'")
    if n > 15000:
        logger.warning(f"Large eigenproblem ({n} x {n}, about {need / 1e9:.0f} GB): "
                       "use fewer members or thin the observations")


class FlowUpdate:
    """Member increments with flow-dependent localization (``localization: flow``)."""

    def __init__(self, config, obs, cell_lat, cell_lon, logger, area=None):
        self.config = config
        self.factor = 1.0 - config.rtbf
        n = config.n_member
        n_mod = n * (n + 1) * (n + 2) // 6
        logger.info(f"Solving with {n_mod} modulated members and {len(obs.lat)} observations")
        check_eigenproblem(n_mod, len(obs.lat), logger)
        smoothed = smooth_observations(obs, config.smoothing_km)
        self._w_obs = np.empty_like(smoothed)
        for source in np.unique(obs.source):
            rows = obs.source == source
            self._w_obs[rows] = normalize(smoothed[rows], config.smoothing_epsilon)
        self._sigma_obs = obs.hofx_pert.std(axis=1, ddof=1)
        self.weights = solve(self._w_obs, self._sigma_obs, obs.hofx_pert, obs.departure, obs.error,
                             mean_only=config.update == "mean")
        self.smoother = (MeshSmoother(cell_lat, cell_lon, config.smoothing_km, area)
                         if config.smoothing_km else None)
        self._coarse, self._floor, self._matrix = {}, {}, None

    def prepare(self, read_perturbations, blocks, variables) -> None:
        """Smooth every member and field, and find the variance floors."""
        sums, variance, count = {}, {}, 0
        for cells in blocks:
            block = {name: read_perturbations(name, cells) for name in variables}   # (cell, level, N)
            count += cells.stop - cells.start
            if self.smoother is None:
                for name, pert in block.items():
                    variance[name] = variance.get(name, 0.0) + np.nansum(pert**2, axis=(0, 2))
                continue
            widths = np.cumsum([0] + [pert.shape[1] for pert in block.values()])
            stack = np.nan_to_num(np.concatenate(list(block.values()), axis=1))
            if not sums:
                sums["all"] = np.zeros((self.smoother.n_point,) + stack.shape[1:])
            self.smoother.accumulate(sums["all"], cells, stack)
        if self.smoother is None:
            self._floor = {name: v / count for name, v in variance.items()}
            return
        coarse = self.smoother.finish(sums["all"])
        for i, name in enumerate(variables):
            self._coarse[name] = coarse[:, widths[i]:widths[i + 1]]
            self._floor[name] = np.mean(np.sum(self._coarse[name] ** 2, axis=2), axis=0)

    def start_block(self, cells) -> None:
        """Interpolation weights for one block of cells."""
        self._matrix = self.smoother.matrix(cells) if self.smoother else None

    def increments(self, names, pert, lnp) -> np.ndarray:
        """Increments for perturbations (cell, level, field, N)."""
        n_cell, n_level, _, n = pert.shape
        out = np.empty_like(pert)
        for f, name in enumerate(names):
            if self._matrix is None:
                smoothed = np.nan_to_num(pert[:, :, f])
            else:
                coarse = self._coarse[name]
                smoothed = (self._matrix @ coarse.reshape(len(coarse), -1)).reshape(n_cell, n_level, n)
            variance = np.sum(smoothed**2, axis=2, keepdims=True)
            floor = self.config.smoothing_epsilon * self._floor[name][None, :, None] + np.finfo(np.float32).tiny
            w = (smoothed / np.sqrt(variance + floor)).astype(np.float32).reshape(-1, n)
            sigma = pert[:, :, f].std(axis=2, ddof=1).reshape(-1)
            out[:, :, f] = self._members(self.weights.increments(w, sigma)).reshape(n_cell, n_level, -1)
        return out * self.factor

    def _members(self, columns):
        mean = columns[:, :1]
        if columns.shape[1] == 1:
            return np.broadcast_to(mean, (len(columns), self.config.n_member))
        return mean + (1.0 - self.config.rtpp) * columns[:, 1:]

    def at_observations(self, obs) -> np.ndarray:
        """Increments of the members' HofX (nobs, N)."""
        return self._members(self.weights.increments(self._w_obs.astype(np.float32),
                                                     self._sigma_obs.astype(np.float32)))


def update_members(config: PreemptConfig, updater, cell_lat, cell_lon, logger) -> None:
    """Apply the update to every member file (and the control forecast)."""
    n = config.n_member
    targets = [(config.forecast_file.format(i), config.output_file.format(i)) for i in range(1, n + 1)]
    if config.control_file:
        targets.append((config.control_file, config.control_output_file))
    existing = [out for _, out in targets if os.path.exists(out)]
    if existing and not config.overwrite:
        raise FileExistsError(f"Output file already exists: {existing[0]}. Set overwrite: true to replace it.")

    note = f"{config.update} update with observations in " + ", ".join(config.obs_files)
    partial = [out + ".partial" for _, out in targets]
    try:
        with ExitStack() as stack:
            sources = [stack.enter_context(nc4.Dataset(src)) for src, _ in targets]
            for (path, _), source in zip(targets, sources):
                if len(source.dimensions["nCells"]) != len(cell_lat):
                    raise ValueError(f"{path} and grid_file have different numbers of cells")
            variables = select_variables(sources[0], config)
            logger.info(f"Updating {', '.join(variables)}")
            outputs = [stack.enter_context(_create_output(path, source, variables, note))
                       for path, source in zip(partial, sources)]
            fields = {3: [v for v in variables if sources[0].variables[v].ndim == 3],
                      2: [v for v in variables if sources[0].variables[v].ndim == 2]}
            blocks = [slice(start, min(start + config.cell_block, len(cell_lat)))
                      for start in range(0, len(cell_lat), config.cell_block)]

            def read_perturbations(name, cells):
                data = np.stack([_read(ds, name, cells).reshape(cells.stop - cells.start, -1)
                                 for ds in sources[:n]], axis=-1)
                return (data - data.mean(axis=-1, keepdims=True)).astype(np.float32)

            updater.prepare(read_perturbations, blocks, variables)
            for cells in blocks:
                _update_block(sources, outputs, fields, cells, updater, n)
                logger.info(f"Updated cells {cells.start}-{cells.stop} of {len(cell_lat)}")
        for path, (_, out) in zip(partial, targets):
            os.replace(path, out)
    finally:
        for path in partial:
            if os.path.exists(path):
                os.remove(path)


def _update_block(sources, outputs, fields: Dict[int, List[str]], cells: slice, updater, n: int) -> None:
    """Read, update and write one block of cells for all members."""
    n_cell = cells.stop - cells.start
    updater.start_block(cells)
    pressure = np.mean([_read_pressure(ds, cells) for ds in sources[:n]], axis=0)
    lnp = np.log(pressure)
    level_sets = {3: lnp, 2: np.nanmax(lnp, axis=1, keepdims=True)}     # 2-D fields: lowest level
    for ndim, names in fields.items():
        if not names:
            continue
        # (source, field, cell, level)
        data = np.stack([np.stack([_read(ds, name, cells).reshape(n_cell, -1) for name in names])
                         for ds in sources])
        members = np.moveaxis(data[:n], 0, -1)                          # (field, cell, level, N)
        pert = np.moveaxis(members - members.mean(axis=-1, keepdims=True), 0, 2).astype(np.float32)
        new = data.copy()
        # Missing values stay as they are.
        increment = np.nan_to_num(updater.increments(names, pert, level_sets[ndim]), nan=0.0)
        new[:n] += np.moveaxis(increment, (2, 3), (1, 0))
        if len(sources) > n:
            new[n] += np.moveaxis(increment.mean(axis=-1), 2, 0)
        for f, name in enumerate(names):
            if name in _NON_NEGATIVE:
                # Only where the update changed something.
                changed = new[:, f] != data[:, f]
                new[:, f] = np.where(changed, np.maximum(new[:, f], 0.0), new[:, f])
            for i, out in enumerate(outputs):
                shape = (n_cell, -1) if ndim == 3 else (n_cell,)
                fill = getattr(out.variables[name], "_FillValue", np.nan)
                values = new[i, f].reshape(shape)
                out.variables[name][0, cells] = np.where(np.isnan(values), fill, values)


def observation_fit(obs: ObsVector, increments: np.ndarray) -> List[Dict]:
    """Fit of the ensemble to the assimilated observations before and after
    the update, by sensor and variable, at the observation time.
    ``increments`` are those of the members' HofX (nobs, N)."""
    prior = -obs.departure
    posterior = prior + increments.mean(axis=1)
    spread = (obs.hofx_pert + increments).std(axis=1, ddof=1)
    rows = []
    for i, name in enumerate(obs.names):
        mask = (obs.source == i) & np.isfinite(posterior)
        row = {"observation": name, "count": int(np.sum(obs.source == i))}
        if mask.any():
            row.update({
                "rms_before": np.sqrt(np.mean(prior[mask] ** 2)),
                "rms_after": np.sqrt(np.mean(posterior[mask] ** 2)),
                "mean_before": -np.mean(prior[mask]),
                "mean_after": -np.mean(posterior[mask]),
                "spread_before": np.sqrt(np.mean(obs.hofx_pert[mask].var(axis=1, ddof=1))),
                "spread_after": np.sqrt(np.mean(spread[mask] ** 2)),
                "obs_error": np.sqrt(np.mean(obs.error[mask] ** 2)),
            })
        rows.append(row)
    return rows


def write_observation_fit(rows: List[Dict], path: Optional[str], logger: logging.Logger) -> None:
    """Log the observation fit and write it to ``path`` (CSV) if given."""
    for row in rows:
        if "rms_before" in row:
            logger.info("{observation}: n={count}, O-F rms {rms_before:.3g} -> {rms_after:.3g}, "
                        "spread {spread_before:.3g} -> {spread_after:.3g}".format(**row))
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "observation", "count", "rms_before", "rms_after", "mean_before", "mean_after",
                "spread_before", "spread_after", "obs_error"])
            writer.writeheader()
            for row in rows:
                writer.writerow({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()})


def run_preempt(config: PreemptConfig) -> None:
    """Read the observations, compute the weights and write the updated forecast."""
    start_time = time.time()
    config.validate()
    logger = setup_logger(config)
    with nc4.Dataset(config.grid_file) as grid:
        cell_lat = np.degrees(np.asarray(grid.variables["latCell"][:], dtype=np.float64))
        cell_lon = np.degrees(np.asarray(grid.variables["lonCell"][:], dtype=np.float64))
        area = np.asarray(grid.variables["areaCell"][:]) if "areaCell" in grid.variables else None
    cell_lon = (cell_lon + 180.0) % 360.0 - 180.0

    obs = load_observations(config, logger)
    assumed_error = obs.error
    obs.error = assumed_error / config.influence
    if config.localization == "flow":
        updater = FlowUpdate(config, obs, cell_lat, cell_lon, logger, area)
    else:
        updater = DistanceUpdate(config, obs, cell_lat, cell_lon, logger)
    update_members(config, updater, cell_lat, cell_lon, logger)

    # The fit is evaluated at the observation time, without advection.
    if config.localization == "distance" and config.advection_factor:
        updater = DistanceUpdate(config, obs, cell_lat, cell_lon, logger, advect=False)
    increments = updater.at_observations(obs)
    obs.error = assumed_error
    write_observation_fit(observation_fit(obs, increments), config.obs_summary_file, logger)
    logger.info(f"Completed preemptive update in {time.time() - start_time:.2f} seconds")
