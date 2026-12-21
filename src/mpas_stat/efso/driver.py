"""Ensemble forecast sensitivity to observations (EFSO) for an LETKF.

The change of forecast error due to the analysis is split over the
observations. With ``e_a`` and ``e_b`` the errors of the forecasts from the
analysis and from the background, in an energy norm ``C``,

    J = 1/2 (e_a' C e_a - e_b' C e_b) = 1/2 (e_a - e_b)' C (e_a + e_b),

and ``e_a - e_b`` is written as the LETKF's weighted sum over observations
(Kalnay et al. 2012). Negative impacts are beneficial. The error can also be
measured against later observations (:func:`compute_efso_observations`).

The work is organized by local analysis, not by observation. Energy terms
of all cells are first gathered on the coarse grid where the LETKF weights
live, with the transpose of the weight interpolation; every point then
distributes its energy over the observations in range with matrix products.
Entry point: :func:`run_efso`.
"""

import csv
import logging
import os
import time
from types import SimpleNamespace
from typing import Dict, List

import netCDF4 as nc4
import numpy as np
from scipy.spatial import cKDTree

from ..model.driver import setup_logger
from ..model.variables import extract_mpas_variables_list
from ..preempt.driver import wind_at_points
from ..preempt.observations import ObsVector, load_observations
from ..preempt.weights import (
    WeightField,
    _arc_km,
    _chord,
    compute_weights,
    gaspari_cohn,
    unit_vectors,
    upstream,
    weight_levels,
    weight_points,
)
from .config import EfsoConfig
from .parallel import Runner
from .verification import load_verifying

TERMS = ["KE", "PE", "ME"]              # kinetic, potential (T and Ps), moist
FIELDS = ["U", "V", "T", "Qv", "Ps"]    # Qv in kg/kg here
FIELD_TERM = np.array([0, 0, 1, 2, 1])

CP, RD, LV = 1005.7, 287.05, 2.5e6      # J/kg/K, J/kg/K, J/kg
T_REF, P_REF = 280.0, 100000.0          # K, Pa


def energy_coefficients(moist_weight):
    """Energy (J/kg) per squared unit of each of ``FIELDS``, without the 1/2."""
    return np.array([1.0, 1.0, CP / T_REF, moist_weight * LV**2 / (CP * T_REF), RD * T_REF / P_REF**2])


def read_state(path):
    """(3-D fields (4, ncell, nlevel), surface pressure (ncell,), ln(pressure in hPa))."""
    data = extract_mpas_variables_list(path, ["U", "V", "T", "Qv", "P", "Ps"])
    fields = np.stack([np.asarray(data[name], dtype=np.float64) for name in ("U", "V", "T", "Qv")])
    fields[3] /= 1000.0
    return fields, np.asarray(data["Ps"], dtype=np.float64), np.log(np.asarray(data["P"], dtype=np.float64) / 100.0)


def norm_weights(grid, lnp, config: EfsoConfig):
    """Weights of every cell and level (sum 1 over the target) and of the
    surface: area times the layer's share of the column mass."""
    lat, lon, area = grid
    inside = np.ones(len(lat), bool)
    if config.target_region:
        south, north, west, east = config.target_region
        inside = (lat >= south) & (lat <= north) & _in_longitudes(lon, west, east)
    if not inside.any():
        raise ValueError("No cells in target_region")
    column = np.where(inside, area, 0.0)
    column = column / column.sum()
    p = np.exp(lnp)
    half = np.empty((len(lat), p.shape[1] + 1))
    half[:, 1:-1] = 0.5 * (p[:, 1:] + p[:, :-1])
    half[:, 0] = 1.5 * p[:, 0] - 0.5 * p[:, 1]
    half[:, -1] = np.maximum(1.5 * p[:, -1] - 0.5 * p[:, -2], 0.0)
    layer = np.abs(np.diff(half, axis=1)) * (p >= config.target_top_hpa)
    layer /= np.maximum(layer.sum(axis=1, keepdims=True), 1e-12)
    return column[:, None] * layer, column


def _in_longitudes(lon, west, east):
    """True for longitudes from ``west`` eastward to ``east``."""
    width = (east - west) % 360.0 or 360.0
    return (lon - west) % 360.0 <= width


class PointGrid:
    """The coarse points and levels of the weights, the interpolation to the
    cells, and its transpose."""

    def __init__(self, lat, lon, levels, radius, cell_lat, cell_lon, lnp):
        self.lat, self.lon, self.levels = lat, lon, levels
        field = WeightField(lat, lon, levels, radius, np.zeros((len(lat), 1, 1), np.float32))
        self.matrix = field.horizontal(cell_lat, cell_lon).tocsr()
        self.transpose = self.matrix.T.tocsr()
        self.lower, self.fraction = self._vertical(lnp)
        self.lower_sfc, self.fraction_sfc = self._vertical(np.nanmax(lnp, axis=1, keepdims=True))

    def _vertical(self, lnp):
        n = len(self.levels)
        if n == 1:
            return np.zeros(lnp.shape, np.int16), np.zeros(lnp.shape, np.float32)
        position = (np.clip(lnp, self.levels[0], self.levels[-1]) - self.levels[0]) / (self.levels[1] - self.levels[0])
        lower = np.minimum(position.astype(np.int16), n - 2)
        return lower, (position - lower).astype(np.float32)

    def _side(self, surface):
        return (self.lower_sfc, self.fraction_sfc) if surface else (self.lower, self.fraction)

    def to_cells(self, values, surface=False):
        """Values (npoint, nlevel) at the cells (ncell, nz)."""
        lower, fraction = self._side(surface)
        columns = self.matrix @ values
        rows = np.arange(len(columns))[:, None]
        upper = np.minimum(lower + 1, values.shape[1] - 1)
        return (1.0 - fraction) * columns[rows, lower] + fraction * columns[rows, upper]

    def gather(self, values, surface=False):
        """Transpose of :meth:`to_cells`: sums (npoint, nlevel) of cell values."""
        lower, fraction = self._side(surface)
        n_cell, n = len(values), len(self.levels)
        base = (np.arange(n_cell)[:, None] * n + lower).ravel()
        share = (values * fraction).ravel()
        columns = np.bincount(base, values.ravel() - share, minlength=n_cell * n)
        if n > 1:
            columns += np.bincount(base + 1, share, minlength=n_cell * n)[:n_cell * n]
        return self.transpose @ columns.reshape(n_cell, n)


# ---------------------------------------------------------------------------
# Work shares (module-level functions, so that worker processes can run them)
# ---------------------------------------------------------------------------
def _sum_states(ctx, members, out):
    """Sum of the member states."""
    for k in members:
        for total, value in zip(out, read_state(ctx.template.format(k + 1))):
            total += value


def _mean_weight_share(ctx, points, out):
    """LETKF mean weights (npoint, nlevel, N) of some points."""
    center = (None, None) if ctx.center is None else (ctx.center[0][points], ctx.center[1][points])
    out[0][points] = compute_weights(ctx.obs, ctx.grid.lat[points], ctx.grid.lon[points], ctx.grid.levels,
                                     mean_only=True, center_lat=center[0], center_lon=center[1]).values


def _increment_share(ctx, members, out):
    """Mean increment of the forecast, summed over some members."""
    fields, ps = out
    for k in members:
        state = read_state(ctx.template.format(k + 1))
        fields += (state[0] - ctx.background[0]) * ctx.grid.to_cells(ctx.weights[:, :, k])
        ps += (state[1] - ctx.background[1]) * ctx.grid.to_cells(ctx.weights[:, :, k], surface=True)[:, 0]


def _energy_share(ctx, members, out):
    """Energy of the members' perturbations against the error sum, gathered
    on the points: (N, npoint, nlevel, nterm)."""
    out, = out
    for k in members:
        fields, ps, _ = read_state(ctx.template.format(k + 1))
        # Any reference works, because the members' mean is removed later.
        products = (fields - ctx.background[0]) * ctx.gradient[0]
        for term, value in enumerate((products[0] + products[1], products[2], products[3])):
            out[k, :, :, term] = ctx.grid.gather(value)
        surface = ((ps - ctx.background[1]) * ctx.gradient[1])[:, None]
        out[k, :, :, 1] += ctx.grid.gather(surface, surface=True)


def _impact_share(ctx, points, out):
    """Observation impacts (nterm, nobs) from some points."""
    obs, n_level, n_member = ctx.obs, len(ctx.grid.levels), ctx.n_member
    out, = out
    tree = cKDTree(ctx.obs_xyz)
    reach = 2.1 if np.any(obs.h_cutoff <= 0) else float(_chord(obs.h_cutoff.max()))
    factor = obs.departure / obs.error**2

    def add(p, levels, xyz):
        idx = np.asarray(tree.query_ball_point(xyz, reach), dtype=np.int64)
        if not idx.size:
            return
        distance = _arc_km(np.linalg.norm(ctx.obs_xyz[idx] - xyz, axis=1))
        cutoff = obs.h_cutoff[idx]
        rho = np.where(cutoff > 0, gaspari_cohn(distance, np.where(cutoff > 0, cutoff, 1.0)), 1.0)
        rho = rho[None, :] * ctx.v_loc[np.ix_(levels, idx)]
        used, filled = np.any(rho > 1e-6, axis=0), np.any(rho > 1e-6, axis=1)
        if not used.any():
            return
        idx, rho, levels = idx[used], rho[np.ix_(filled, used)], levels[filled]
        energy = ctx.energy[:, p, levels].transpose(1, 0, 2)                 # (level, N, term)
        if ctx.method == "preemptive":
            y = obs.hofx_pert[idx]
            # (N-1) I + Y' rho R^-1 Y, the inverse of the LETKF's Pa in weight space
            a = (y.T[None] * (rho / obs.error[idx] ** 2)[:, None, :]) @ y
            a[:, np.arange(n_member), np.arange(n_member)] += n_member - 1.0
            energy = np.linalg.solve(a, energy)
        else:
            y = obs.hofx_analysis[idx]
            energy = energy / (n_member - 1.0)
        out[:, idx] += np.einsum("vo,vot->to", rho, y @ energy) * factor[idx]

    for p in points:
        if ctx.center is None:
            add(p, np.arange(n_level), ctx.point_xyz[p])
        else:
            centers = unit_vectors(ctx.center[0][p], ctx.center[1][p])
            for v in range(n_level):
                add(p, np.array([v]), centers[v])


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def locate_radiances(obs: ObsVector, cell_xyz, lnp) -> None:
    """Give radiances the pressure of their weighting-function peak in the
    nearest model column.

    UFO's ``pressure_level_at_peak_of_weightingfunction`` is the Fortran index
    k (1 = top) of the CRTM layer with the largest abs(dTau/dln p), where the
    derivative of layer k is taken between layers k and k+1. The CRTM layers
    are the model layers ordered top to bottom (n_Layers = the GeoVaLs' levels),
    so k is between the MPAS levels n-k and n-k-1 (0-based, from the surface):
    the peak gets the mean of their ln p."""
    if obs.peak_level is None:
        return
    rows = np.flatnonzero(np.isfinite(obs.peak_level))
    if rows.size:
        n = lnp.shape[1]
        _, cell = cKDTree(cell_xyz).query(unit_vectors(obs.lat[rows], obs.lon[rows]))
        k = obs.peak_level[rows].astype(int)
        upper, lower = np.clip(n - k, 0, n - 1), np.clip(n - k - 1, 0, n - 1)
        obs.lnp[rows] = 0.5 * (lnp[cell, upper] + lnp[cell, lower])


def _mean_state(runner, config, source, shapes):
    """State from one file, or the mean over a member template."""
    if source.format(1) == source.format(2):
        return list(read_state(source))
    total = runner.sum(_sum_states, SimpleNamespace(template=source), range(config.n_member), shapes)
    return [a / config.n_member for a in total]


def compute_efso(config: EfsoConfig, obs: ObsVector, grid, runner: Runner, logger) -> Dict:
    """Impacts of all observations and the actual change of forecast error.

    ``grid`` is (latitude, longitude, area) of the cells in degrees."""
    cell_lat, cell_lon, _ = grid
    cell_xyz = unit_vectors(cell_lat, cell_lon)
    truth = read_state(config.verification_file)
    shapes = [a.shape for a in truth]
    members_mean = None
    if config.background_forecast and config.background_forecast != config.forecast_file:
        background = _mean_state(runner, config, config.background_forecast, shapes)
    else:
        background = members_mean = _mean_state(runner, config, config.forecast_file, shapes)
    logger.info("Mean forecast from the background ready")

    locate_radiances(obs, cell_xyz, background[2])
    points, point_xyz, center = weight_grid(config, obs, cell_lat, cell_lon, background[2], runner, logger,
                                            (cell_xyz, background[0][0], background[0][1], background[2]))

    ctx = SimpleNamespace(template=config.forecast_file, n_member=config.n_member, method=config.method,
                          grid=points, obs=obs, center=center, point_xyz=point_xyz,
                          background=background)

    # Mean forecast from the analysis.
    if config.analysis_forecast:
        analysis = _mean_state(runner, config, config.analysis_forecast, shapes)
    elif config.method == "ensemble":
        analysis = _mean_state(runner, config, config.forecast_file, shapes)
    else:
        if members_mean is None:
            members_mean = _mean_state(runner, config, config.forecast_file, shapes)
        ctx.weights, = runner.sum(_mean_weight_share, ctx, range(len(points.lat)),
                                  [(len(points.lat), len(points.levels), config.n_member)], separate=True)
        increment = runner.sum(_increment_share, ctx, range(config.n_member), shapes[:2])
        # The weights sum to zero over the members, so the reference
        # subtracted from them does not matter.
        analysis = [background[0] + increment[0], background[1] + increment[1]]
        del ctx.weights
    logger.info("Mean forecast from the analysis ready")

    # 1/2 C (e_a + e_b), and the actual change of error.
    weight_3d, weight_sfc = norm_weights(grid, background[2], config)
    coefficient = 0.5 * energy_coefficients(config.moist_weight)
    actual = np.zeros(len(TERMS))
    gradient = [np.empty(shapes[0], np.float32), None]
    error = np.zeros(2)                                                     # background, analysis
    for f in range(4):
        e_b, e_a = background[0][f] - truth[0][f], analysis[0][f] - truth[0][f]
        gradient[0][f] = coefficient[f] * weight_3d * (e_a + e_b)
        change = coefficient[f] * np.array([np.sum(weight_3d * e_b**2), np.sum(weight_3d * e_a**2)])
        error += change
        actual[FIELD_TERM[f]] += change[1] - change[0]
    e_b, e_a = background[1] - truth[1], analysis[1] - truth[1]
    gradient[1] = coefficient[4] * weight_sfc * (e_a + e_b)
    change = coefficient[4] * np.array([np.sum(weight_sfc * e_b**2), np.sum(weight_sfc * e_a**2)])
    error += change
    actual[1] += change[1] - change[0]
    ctx.gradient = gradient
    ctx.background = [background[0].astype(np.float32), background[1]]
    del truth, analysis, members_mean, weight_3d

    energy, = runner.sum(_energy_share, ctx, range(config.n_member),
                         [(config.n_member, len(points.lat), len(points.levels), len(TERMS))], separate=True)
    ctx.background = ctx.gradient = None
    return {"impact": _impacts(ctx, energy, runner, logger), "actual": actual, "terms": TERMS, "units": "J kg-1",
            "error_background": error[0], "error_analysis": error[1]}


def weight_grid(config, obs, target_lat, target_lon, target_lnp, runner, logger, state=None):
    """Coarse points for targets (cells or verifying observations), their
    unit vectors, and the moved localization centres (None = not moved).

    ``state`` is (cell unit vectors, u, v, ln(pressure)) of the mean forecast."""
    cutoffs = obs.h_cutoff[obs.h_cutoff > 0]
    levels = weight_levels(obs.lnp, obs.v_cutoff, config.weight_spacing_lnp)
    if cutoffs.size:
        spacing = config.weight_spacing_km if config.weight_spacing_km is not None else 0.25 * float(cutoffs.min())
        lat, lon, radius = weight_points(target_lat, target_lon, spacing)
    else:
        lat, lon, radius = target_lat[:1], target_lon[:1], 0.0
    points = PointGrid(lat, lon, levels, radius, target_lat, target_lon, target_lnp)
    logger.info(f"{len(obs.lat)} observations, {len(lat)} points x {len(levels)} levels, "
                f"{runner.size} rank(s) x {runner.n_processes} process(es)")
    point_xyz, center = unit_vectors(lat, lon), None
    if config.advection_factor and cutoffs.size and config.hours_after_obs:
        u, v = wind_at_points(state[1], state[2], state[3], state[0], point_xyz, levels)
        shape = (len(lat), len(levels))
        center = upstream(np.broadcast_to(lat[:, None], shape), np.broadcast_to(lon[:, None], shape), u, v,
                          config.advection_factor * config.hours_after_obs)
    return points, point_xyz, center


def _impacts(ctx, energy, runner, logger):
    """Impacts (nterm, nobs) from the members' gathered energy."""
    obs, levels = ctx.obs, ctx.grid.levels
    ctx.energy = energy - energy.mean(axis=0)
    logger.info("Error terms gathered")
    ctx.obs_xyz = unit_vectors(obs.lat, obs.lon)
    ctx.v_loc = np.ones((len(levels), len(obs.lat)))
    active = np.isfinite(obs.lnp) & (obs.v_cutoff > 0)
    ctx.v_loc[:, active] = gaspari_cohn(levels[:, None] - obs.lnp[None, active], obs.v_cutoff[None, active])
    impact, = runner.sum(_impact_share, ctx, range(len(ctx.grid.lat)), [(energy.shape[3], len(obs.lat))])
    return impact


def _misfit_share(ctx, members, out):
    """As :func:`_energy_share`, for the misfit to verifying observations."""
    verifying = ctx.verifying
    out, = out
    for k in members:
        product = verifying.hofx_pert[:, k] * ctx.gradient
        for term in range(len(verifying.names)):
            out[k, :, :, term] = ctx.grid.gather(np.where(verifying.source == term, product, 0.0)[:, None])


def compute_efso_observations(config: EfsoConfig, obs: ObsVector, verifying: ObsVector, grid, runner: Runner,
                              logger) -> Dict:
    """As :func:`compute_efso`, with the misfit to ``verifying`` observations

        J = 1/2 sum_v weight_v ((H(x) - y_v) / error_v)^2,   sum of weights 1,

    instead of the energy norm. The terms are the verifying sensors and variables."""
    state = None
    if config.background_forecast:
        cell_xyz = unit_vectors(grid[0], grid[1])
        with nc4.Dataset(config.background_forecast.format(1)) as ds:
            shape = (len(ds.dimensions["nCells"]), len(ds.dimensions["nVertLevels"]))
        fields, _, lnp = _mean_state(runner, config, config.background_forecast, [(4, *shape), shape[:1], shape])
        locate_radiances(obs, cell_xyz, lnp)
        state = (cell_xyz, fields[0], fields[1], lnp)
    points, point_xyz, center = weight_grid(config, obs, verifying.lat, verifying.lon, verifying.lnp[:, None],
                                            runner, logger, state)
    ctx = SimpleNamespace(n_member=config.n_member, method=config.method, grid=points, obs=obs, center=center,
                          point_xyz=point_xyz, verifying=verifying)

    # Forecast minus observation, from the background and from the analysis.
    if config.method == "ensemble":
        e_b, e_a = -verifying.departure_background, -verifying.departure
    else:
        e_b = -verifying.departure
        weights, = runner.sum(_mean_weight_share, ctx, range(len(points.lat)),
                                  [(len(points.lat), len(points.levels), config.n_member)], separate=True)
        e_a = e_b + sum(verifying.hofx_pert[:, k] * points.to_cells(weights[:, :, k])[:, 0]
                        for k in range(config.n_member))
    n_term = len(verifying.names)
    count = np.bincount(verifying.source, minlength=n_term)
    weight = (1.0 / (n_term * count[verifying.source]) if config.verify_weighting == "source"
              else np.full(len(verifying.lat), 1.0 / len(verifying.lat)))
    weight = 0.5 * weight / verifying.error**2
    ctx.gradient = weight * (e_a + e_b)
    actual = np.bincount(verifying.source, weight * (e_a**2 - e_b**2), minlength=n_term)

    energy, = runner.sum(_misfit_share, ctx, range(config.n_member),
                         [(config.n_member, len(points.lat), len(points.levels), n_term)], separate=True)
    return {"impact": _impacts(ctx, energy, runner, logger), "actual": actual, "terms": verifying.names, "units": "1",
            "error_background": float(np.sum(weight * e_b**2)), "error_analysis": float(np.sum(weight * e_a**2))}


def summarize(obs: ObsVector, impact, terms) -> List[Dict]:
    """Totals by sensor and variable."""
    rows = []
    for i, name in enumerate(obs.names):
        part = impact[:, obs.source == i]
        total = part.sum(axis=0)
        rows.append({"observation": name, "count": part.shape[1],
                     **{term: float(part[t].sum()) for t, term in enumerate(terms)},
                     "total": float(total.sum()), "per_observation": float(total.mean()),
                     "beneficial_percent": float(100.0 * np.mean(total < 0))})
    return rows


def write_efso(config: EfsoConfig, obs: ObsVector, result: Dict) -> None:
    """One netCDF file with the impact of every observation."""
    os.makedirs(os.path.dirname(os.path.abspath(config.output_file)), exist_ok=True)
    partial = config.output_file + ".partial"
    with nc4.Dataset(partial, "w") as ds:
        ds.setncatts({"title": "Ensemble forecast sensitivity to observations", "method": config.method,
                      "verify_against": config.verify_against,
                      "hours_after_obs": float(config.hours_after_obs or 0.0),
                      "error_background": result["error_background"], "error_analysis": result["error_analysis"],
                      "comment": "impact < 0: the observation reduced the forecast error"})
        ds.createDimension("observation", len(obs.lat))
        ds.createDimension("term", len(result["terms"]))
        ds.createDimension("source", len(obs.names))
        ds.createVariable("term", str, ("term",))[:] = np.array(result["terms"], dtype=object)
        ds.createVariable("source_name", str, ("source",))[:] = np.array(obs.names, dtype=object)
        for name, value, units in (("latitude", obs.lat, "degrees_north"), ("longitude", obs.lon, "degrees_east"),
                                   ("pressure", np.exp(obs.lnp), "hPa"), ("departure", obs.departure, ""),
                                   ("error", obs.error, "")):
            var = ds.createVariable(name, "f4", ("observation",), zlib=True)
            var.units = units
            var[:] = value
        ds.createVariable("source", "i4", ("observation",), zlib=True)[:] = obs.source
        var = ds.createVariable("impact", "f8", ("term", "observation"), zlib=True)
        var.units = result["units"]
        var[:] = result["impact"]
        var = ds.createVariable("actual_change", "f8", ("term",))
        var.units = result["units"]
        var[:] = result["actual"]
    os.replace(partial, config.output_file)


def run_efso(config: EfsoConfig) -> None:
    """Read the inputs, compute the impacts and write them."""
    start_time = time.time()
    config.validate()
    runner = Runner(config.n_processes)
    logger = setup_logger(config)
    if runner.rank:
        logger = logging.getLogger("MPAS_STATS.quiet")
        logger.propagate = False
        logger.setLevel(logging.CRITICAL)
    if os.path.exists(config.output_file) and not config.overwrite:
        raise FileExistsError(f"Output file already exists: {config.output_file}. Set overwrite: true to replace it.")
    with nc4.Dataset(config.grid_file) as ds:
        lat, lon = (np.degrees(np.asarray(ds.variables[v][:], dtype=np.float64)) for v in ("latCell", "lonCell"))
        area = np.asarray(ds.variables["areaCell"][:], dtype=np.float64) if "areaCell" in ds.variables else np.ones(len(lat))
    grid = (lat, (lon + 180.0) % 360.0 - 180.0, area)

    obs = load_observations(config, logger)
    if config.verify_against == "observations":
        verifying = load_verifying(config, logger)
        result = compute_efso_observations(config, obs, verifying, grid, runner, logger)
    else:
        result = compute_efso(config, obs, grid, runner, logger)
    if runner.rank:
        return
    write_efso(config, obs, result)
    unit = "J/kg" if config.verify_against == "analysis" else "(misfit)"
    rows = summarize(obs, result["impact"], result["terms"])
    for row in rows:
        logger.info("{observation}: n={count}, impact {total:.3g} {unit}, "
                    "{beneficial_percent:.0f}% beneficial".format(unit=unit, **row))
    if config.summary_file:
        os.makedirs(os.path.dirname(os.path.abspath(config.summary_file)), exist_ok=True)
        with open(config.summary_file, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows([{k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()} for row in rows])
    actual, estimate = result["actual"].sum(), result["impact"].sum()
    logger.info(f"Change of forecast error: actual {actual:.4g}, sum of impacts {estimate:.4g} {unit}")
    logger.info(f"Completed EFSO in {time.time() - start_time:.2f} seconds")
