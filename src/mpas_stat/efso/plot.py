"""Figures of observation impact from EFSO files, over many cycles."""

import os

import netCDF4 as nc4
import numpy as np
import yaml

from ..core.timeutils import datetime_to_cycle, datetime_to_datefile, generate_cycles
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


def run_plots(config):
    """Draw the figures of one configuration (dictionary)."""
    apply_pub_style(config)
    cycles = read_impacts(config)
    boot = config.get("bootstrap") or {}
    plot_summary(impact_statistics(cycles, int(boot.get("n_boot", 1000)), float(boot.get("ci", 95))), config)
    if config.get("maps", True):
        plot_maps(cycles, config)


def load_config(path):
    """Read a YAML configuration file."""
    with open(path, "r") as f:
        return yaml.safe_load(f)
