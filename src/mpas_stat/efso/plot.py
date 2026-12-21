"""Figures of observation impact from EFSO files, over many cycles."""

import os

import netCDF4 as nc4
import numpy as np
import yaml

from ..core.timeutils import datetime_to_cycle, datetime_to_datefile, generate_cycles
from ..graphics.axes import _latlon_projection_info
from ..obs.common import get_obs_config
from ..graphics.style import _save_fig, apply_pub_style, plt

# As in the other comparison figures: blue = improvement, red = degradation.
_GOOD, _BAD = "#2166AC", "#B2182B"


def efso_file(base_dir, experiment, cycle):
    """``<base_dir>/<experiment>/EFSO/<cycle>/efso.<date>.nc``."""
    return os.path.join(base_dir, experiment, "EFSO", datetime_to_cycle(cycle),
                        f"efso.{datetime_to_datefile(cycle)}.nc")


def read_impacts(config):
    """List over cycles of (names, latitude, longitude, impact) of all observations.

    ``names`` are sensors, or ``sensor:variable`` with ``group_by: variable``."""
    paths, times = config["paths"], config["time"]
    term, by = config.get("term", "total"), config.get("group_by", "sensor")
    if by not in ("sensor", "variable"):
        raise ValueError(f"group_by must be 'sensor' or 'variable', got {by!r}")
    out, units = [], set()
    for cycle in generate_cycles(times["start"], times["end"], times["interval_hours"]):
        path = efso_file(paths["base_dir"], config["experiment"], cycle)
        if not os.path.exists(path):
            print(f"Missing: {path}")
            continue
        with nc4.Dataset(path) as ds:
            impact, terms = np.asarray(ds["impact"][:]), [str(t) for t in ds["term"][:]]
            if term != "total" and term not in terms:
                raise ValueError(f"term must be 'total' or one of {terms}, got {term!r}")
            units.add(getattr(ds, "verify_against", "analysis"))
            impact = impact.sum(axis=0) if term == "total" else impact[terms.index(term)]
            sources = [str(s) if by == "variable" else str(s).split(":")[0] for s in ds["source_name"][:]]
            out.append((np.array(sources)[np.asarray(ds["source"][:])],
                        np.asarray(ds["latitude"][:]), np.asarray(ds["longitude"][:]), impact))
    if not out:
        raise FileNotFoundError("No EFSO files found for the configured cycles")
    if len(units) > 1:
        raise ValueError("The EFSO files mix verification against analyses and against observations")
    config["_unit"] = "J/kg" if units == {"analysis"} else "misfit"
    return out


def impact_statistics(cycles, n_boot=1000, ci=95, seed=0):
    """Per source: total impact per cycle, impact per observation and percent
    beneficial, each as (value, low, high) from resampling the cycles."""
    names = sorted({name for cycle in cycles for name in cycle[0]})
    table = np.zeros((len(names), len(cycles), 3))                  # impact, count, beneficial
    for c, (source, _, _, impact) in enumerate(cycles):
        for i, name in enumerate(names):
            part = impact[source == name]
            table[i, c] = part.sum(), part.size, np.sum(part < 0)
    draws = np.random.default_rng(seed).integers(0, len(cycles), (n_boot, len(cycles)))
    tails = [(100 - ci) / 2, 100 - (100 - ci) / 2]

    def measures(t):
        with np.errstate(invalid="ignore", divide="ignore"):
            total, count, good = np.moveaxis(t.sum(axis=-2), -1, 0)
            return np.stack([total / t.shape[-2], total / count, 100 * good / count])

    out = {}
    for i, name in enumerate(names):
        value, sample = measures(table[i]), measures(table[i][draws])
        low, high = np.nanpercentile(sample, tails, axis=1) if len(cycles) > 1 else (value, value)
        out[name] = np.stack([value, low, high], axis=1)
    return out


def _label(name, config):
    """Name of a source in the figures (``source_labels`` of the configuration)."""
    return (config.get("source_labels") or {}).get(name, name)


def plot_summary(statistics, config):
    """Total impact, impact per observation and beneficial share by source."""
    names = sorted(statistics, key=lambda n: -statistics[n][0, 0])          # most beneficial on top
    y = np.arange(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(11, 1.6 + 0.42 * len(names)), sharey=True, constrained_layout=True)
    unit = config.get("_unit", "J/kg")
    labels = [f"Total impact per cycle ({unit})", f"Impact per observation ({unit})", "Beneficial observations (%)"]
    for j, (ax, label) in enumerate(zip(axes, labels)):
        value, low, high = np.array([statistics[n][j] for n in names]).T
        reference = 50.0 if j == 2 else 0.0
        good = value > 50 if j == 2 else value < 0
        ax.barh(y, value - reference, left=reference, height=0.55, color=np.where(good, _GOOD, _BAD))
        ax.errorbar(value, y, xerr=[np.maximum(value - low, 0), np.maximum(high - value, 0)], fmt="none",
                    ecolor="black", elinewidth=1, capsize=2.5)
        ax.axvline(reference, color="black", lw=0.9)
        ax.set_xlabel(label)
        ax.grid(axis="y", visible=False)
        ax.minorticks_off()
        if j < 2:
            ax.ticklabel_format(axis="x", style="sci", scilimits=(-2, 3))
    axes[0].set_yticks(y, [_label(n, config) for n in names])
    term = config.get("term", "total")
    norm = f"{term} energy" if unit == "J/kg" else f"verified against observations, {term}"
    fig.suptitle(f"Observation impact on the forecast error ({norm}): "
                 "blue = reduces the error, red = increases it", fontsize=11)
    _save_fig(fig, os.path.join(config["paths"]["out_dir"], "efso_summary"), config)


def plot_maps(cycles, config):
    """Summed impact per cycle in lat-lon boxes, one panel per source."""
    names = config.get("map_sources") or sorted({name for cycle in cycles for name in cycle[0]})
    width = float(config.get("map_bin_width", 5.0))
    source, lat, lon, impact = (np.concatenate([c[i] for c in cycles]) for i in range(4))
    extent = config.get("map_extent")
    if extent:
        south, north, west, east = extent
    else:
        south, north = width * np.floor(lat.min() / width), width * np.ceil(lat.max() / width)
        west, east = width * np.floor(lon.min() / width), width * np.ceil(lon.max() / width)
    lat_edges, lon_edges = np.arange(south, north + width / 2, width), np.arange(west, east + width / 2, width)
    fields = []
    for name in names:
        part = source == name
        total = np.histogram2d(lat[part], lon[part], [lat_edges, lon_edges], weights=impact[part])[0] / len(cycles)
        count = np.histogram2d(lat[part], lon[part], [lat_edges, lon_edges])[0]
        fields.append(np.where(count > 0, total, np.nan))
    limit = np.nanpercentile(np.abs(np.stack(fields)), 98) or 1.0
    ncols = min(3, len(names))
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.7 * ncols + 0.8, 2.7 * nrows + 0.3), squeeze=False,
                             sharex=True, sharey=True, constrained_layout=True)
    for ax in axes.flat[len(names):]:
        ax.set_visible(False)
    for ax, name, field in zip(axes.flat, names, fields):
        mesh = ax.pcolormesh(lon_edges, lat_edges, field, cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set_title(_label(name, config))
    for ax in axes[:, 0]:
        ax.set_ylabel("Latitude (°)")
    for ax in axes[-1]:
        ax.set_xlabel("Longitude (°)")
    fig.colorbar(mesh, ax=axes, extend="both", shrink=0.85).set_label(f"Impact per cycle and box ({config.get('_unit', 'J/kg')})")
    _save_fig(fig, os.path.join(config["paths"]["out_dir"], "efso_map"), config)


def read_map_data(config):
    """List over cycles of (names, latitude, longitude, impact, terms): ``names``
    is ``sensor:variable`` (or ``sensor:channel``) of every observation and
    ``impact`` is (term, observation), with the terms of the file."""
    paths, times = config["paths"], config["time"]
    out = []
    for cycle in generate_cycles(times["start"], times["end"], times["interval_hours"]):
        path = efso_file(paths["base_dir"], config["experiment"], cycle)
        if not os.path.exists(path):
            continue
        with nc4.Dataset(path) as ds:
            names = np.array([str(s) for s in ds["source_name"][:]])[np.asarray(ds["source"][:])]
            out.append((names, np.asarray(ds["latitude"][:]), np.asarray(ds["longitude"][:]),
                        np.asarray(ds["impact"][:], dtype=np.float64), [str(t) for t in ds["term"][:]]))
    return out


def _variable_key(name):
    """Order of the panels: channels by number, other variables by name."""
    variable = name.split(":", 1)[1] if ":" in name else name
    return (0, int(variable), "") if variable.isdigit() else (1, 0, variable)


def _panel_title(name, config):
    variable = name.split(":", 1)[1] if ":" in name else name
    return f"Channel {variable}" if variable.isdigit() else _label(variable, config)


def _map_axes(fig, n_panel, ncols, central_longitude):
    """Axes of a figure of maps, with Cartopy if it is installed."""
    projection, info = _latlon_projection_info(central_longitude)
    nrows = int(np.ceil(n_panel / ncols))
    kw = {"projection": projection} if info else {}
    axes = [fig.add_subplot(nrows, ncols, i + 1, **kw) for i in range(n_panel)]
    if info:
        info = dict(info, projection=projection)
    return axes, info


def _decorate_map(ax, info, extent, coast_resolution):
    if info:
        if extent[3] - extent[2] >= 359 and extent[1] - extent[0] >= 179:
            ax.set_global()
        else:                                   # in the map's own coordinates (see the boxes)
            central = 0.5 * (extent[2] + extent[3])
            ax.set_extent([extent[2] - central, extent[3] - central, extent[0], extent[1]], crs=info["projection"])
        try:
            ax.coastlines(resolution=coast_resolution, linewidth=0.5, color="0.25")
        except Exception:                                   # no Natural Earth data
            pass
        gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="0.6", alpha=0.6, linestyle="--")
        gl.top_labels = gl.right_labels = False
        gl.xlabel_style = gl.ylabel_style = {"size": 7}
    else:
        ax.set_xlim(extent[2], extent[3])
        ax.set_ylim(extent[0], extent[1])
        ax.set_xlabel("Longitude (°)")
        ax.set_ylabel("Latitude (°)")


def _map_extent(lat, lon, config, width):
    extent = config.get("map_extent")
    if extent:
        return [float(v) for v in extent]
    south, north = width * np.floor(lat.min() / width), width * np.ceil(lat.max() / width)
    west, east = width * np.floor(lon.min() / width), width * np.ceil(lon.max() / width)
    if north - south > 120 and east - west > 240:                   # global: the whole globe
        return [-90.0, 90.0, 0.0, 360.0]
    return [max(south, -90.0), min(north, 90.0), west, east]


def plot_platform_maps(cycles, config):
    """One figure per platform and term (each energy term and the total): a map
    per variable or channel with valid impacts, then their sum. Impacts are
    summed in lat-lon boxes and averaged over the cycles.

    Returns {(platform, term): panel titles}."""
    drawn = {}
    if not cycles:
        return drawn
    width = float(config.get("map_bin_width", 5.0))
    unit = config.get("_unit", "J/kg")
    out_dir = os.path.join(config["paths"]["out_dir"], config.get("map_dir", "maps"))
    names, lat, lon = (np.concatenate([c[i] for c in cycles]) for i in range(3))
    terms = cycles[0][4]
    impact = np.concatenate([c[3] for c in cycles], axis=1)
    lon = np.mod(lon, 360.0)
    extent = _map_extent(lat, lon, config, width)
    central = 180.0 if extent[3] - extent[2] >= 359 else 0.5 * (extent[2] + extent[3])
    lat_edges = np.arange(extent[0], extent[1] + width / 2, width)
    lon_edges = np.arange(extent[2], extent[3] + width / 2, width)
    term_list = list(config.get("map_terms") or terms + ["Total"])
    platforms = sorted({n.split(":")[0] for n in names})
    wanted = config.get("map_sources")
    if wanted:
        platforms = [p for p in platforms if p in wanted]
    ncols = int(config.get("map_columns", 3))
    resolution = config.get("coastline_resolution", "110m")

    def boxes(rows, values):
        valid = rows & np.isfinite(values)
        total = np.histogram2d(lat[valid], lon[valid], [lat_edges, lon_edges], weights=values[valid])[0]
        count = np.histogram2d(lat[valid], lon[valid], [lat_edges, lon_edges])[0]
        return np.where(count > 0, total / len(cycles), np.nan)

    for platform in platforms:
        in_platform = np.array([n.split(":")[0] == platform for n in names])
        try:
            order = [str(v) for v in get_obs_config(platform).variables]
        except Exception:
            order = []
        variables = sorted(set(names[in_platform]), key=lambda n: (
            order.index(n.split(":", 1)[1]) if n.split(":", 1)[1] in order else len(order), _variable_key(n)))
        for term in term_list:
            if term == "Total":
                values = impact.sum(axis=0)
            elif term in terms:
                values = impact[terms.index(term)]
            else:
                raise ValueError(f"map_terms: {term!r} is not one of {terms + ['Total']}")
            fields, titles = [], []
            for variable in variables:
                rows = names == variable
                if not np.any(np.isfinite(values[rows]) & (values[rows] != 0)):
                    continue                                       # no valid values: no panel
                fields.append(boxes(rows, values))
                titles.append(_panel_title(variable, config))
            if not fields:
                continue
            total = boxes(in_platform, values)
            what = "channels" if all(_variable_key(v)[0] == 0 for v in variables) else "variables"
            panels = fields + [total] if len(fields) > 1 else fields
            titles = titles + [f"Sum of all {what}"] if len(fields) > 1 else titles
            n = len(panels)
            cols = min(ncols, n)
            rows_ = int(np.ceil(n / cols))
            aspect = (extent[1] - extent[0]) / max(extent[3] - extent[2], 1.0)
            fig = plt.figure(figsize=(4.2 * cols + 0.3, (4.2 * aspect + 1.0) * rows_ + 0.5), constrained_layout=True)
            axes, info = _map_axes(fig, n, cols, central)
            limit = np.nanpercentile(np.abs(np.stack(fields)), 98) if len(fields) else 1.0
            limit = limit if np.isfinite(limit) and limit > 0 else 1.0
            sum_limit = np.nanpercentile(np.abs(total), 98)
            sum_limit = sum_limit if np.isfinite(sum_limit) and sum_limit > 0 else limit
            meshes = []
            for k, (ax, field, title) in enumerate(zip(axes, panels, titles)):
                is_sum = len(fields) > 1 and k == n - 1
                lim = sum_limit if is_sum else limit
                if info:
                    # In the map's own coordinates (longitude from the centre), so
                    # Cartopy never splits boxes at the dateline: older versions
                    # fail there on masked data.
                    kw, x_edges = {"transform": info["projection"]}, lon_edges - central
                else:
                    kw, x_edges = {}, lon_edges
                meshes.append(ax.pcolormesh(x_edges, lat_edges, np.ma.masked_invalid(field), cmap="RdBu_r",
                                            vmin=-lim, vmax=lim,
                                            rasterized=True, **kw))
                _decorate_map(ax, info, extent, resolution)
                ax.set_title(f"{title}  (sum {np.nansum(field):.3g})", fontsize=9)
            for ax, mesh in zip(axes, meshes):
                bar = fig.colorbar(mesh, ax=ax, orientation="horizontal", extend="both", shrink=0.8,
                                   pad=0.02, aspect=35)
                bar.ax.tick_params(labelsize=7)
                bar.ax.xaxis.get_offset_text().set_fontsize(7)
                bar.formatter.set_powerlimits((-2, 3))
                bar.update_ticks()
            norm = f"{term} energy" if unit == "J/kg" and term != "Total" else term
            fig.suptitle(f"{_label(platform, config)}: observation impact, {norm}, {unit} per cycle and "
                         f"{width:g}° box ({len(cycles)} cycle{'s' if len(cycles) > 1 else ''}; "
                         "blue = reduces the error)", fontsize=11)
            os.makedirs(out_dir, exist_ok=True)
            _save_fig(fig, os.path.join(out_dir, f"efso_map_{platform}_{term}"), config)
            drawn[(platform, term)] = titles
    return drawn


def run_plots(config):
    """Draw the figures of one configuration (dictionary)."""
    apply_pub_style(config)
    cycles = read_impacts(config)
    boot = config.get("bootstrap") or {}
    plot_summary(impact_statistics(cycles, int(boot.get("n_boot", 1000)), float(boot.get("ci", 95))), config)
    if config.get("maps", True):
        plot_maps(cycles, config)
    if config.get("platform_maps", True):
        plot_platform_maps(read_map_data(config), config)


def load_config(path):
    """Read a YAML configuration file."""
    with open(path, "r") as f:
        return yaml.safe_load(f)
