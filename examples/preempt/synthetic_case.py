"""Synthetic test case for preemptive forecasts: data, runs and figures.

    python examples/preempt/synthetic_case.py --out preempt_case          # about 3 minutes
    python examples/preempt/synthetic_case.py --out preempt_case --quick  # about 20 seconds

Temperature and moisture anomalies are carried around a vortex in a weak
westerly flow. Every member has its own anomalies and a slightly wrong wind,
and one more draw is the truth. Aircraft temperatures observed 6 h into the
forecast update the later leads, and the updated ensembles are verified
against the truth with the model-space statistics.

Experiments (same forecasts, same observations):
    fc_original   the forecast, not updated
    fc_fixed      localization by distance, fixed in space
    fc_moving     localization by distance, moved with the mean wind
    fc_flow       flow-dependent localization (Brook, Bishop and Protat 2026)

Directories follow scripts/run_verify_model_fcst.ksh. Needs no input data.
"""
import argparse
import os
import sys
from datetime import datetime, timedelta

import h5py
import netCDF4 as nc4
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

from mpas_stat.graphics.driver import run_graphics  # noqa: E402
from mpas_stat.graphics.style import plt  # noqa: E402
from mpas_stat.model.config import MPASConfig  # noqa: E402
from mpas_stat.model.driver import calculate_statistics  # noqa: E402
from mpas_stat.preempt.config import PreemptConfig  # noqa: E402
from mpas_stat.preempt.driver import run_preempt  # noqa: E402
from mpas_stat.preempt.weights import weight_points  # noqa: E402

OBS_HOUR = 6
START = datetime(2024, 9, 17)
LAT, LON = (5.0, 25.0), (105.0, 135.0)
CENTER = (15.0, 120.0)                              # vortex centre
KM = 111.2                                          # per degree (flat geometry is enough here)
PRESSURE = np.geomspace(1000.0, 150.0, 10)          # hPa
OBS_ERROR = 0.5                                     # K

DISTANCE = dict(localization="distance", horizontal_cutoff_km=900.0, vertical_cutoff_lnp=1.0)
EXPERIMENTS = {
    "fc_fixed": DISTANCE,
    "fc_moving": dict(DISTANCE, advection_factor=1.0),
    "fc_flow": dict(localization="flow", smoothing_km=150.0),
}
LABELS = {"fc_original": "Original", "fc_fixed": "Distance, fixed",
          "fc_moving": "Distance, moving", "fc_flow": "Flow-dependent"}


class Case:
    """One forecast: ``n_member`` members and the truth (last index)."""

    def __init__(self, seed, n_member):
        rng = np.random.default_rng(seed)
        self.rng, self.n_member = rng, n_member
        n, waves = n_member + 1, 60
        length = rng.uniform(800.0, 2200.0, waves)                  # wavelengths, km
        angle = rng.uniform(0, 2 * np.pi, waves)
        self.k = 2 * np.pi / length * np.array([np.cos(angle), np.sin(angle)])
        self.tilt, self.phase = rng.uniform(-1.5, 1.5, waves), rng.uniform(0, 2 * np.pi, waves)
        self.amplitude = rng.standard_normal((n, 2, 2, waves)) / np.sqrt(waves)
        self.steer = np.array([4.0, 0.0]) + rng.normal(0, 0.8, (n, 2))      # m/s
        self.vortex = 13.0 * (1 + rng.normal(0, 0.06, n))                   # m/s at 450 km

    def wind(self, i, x, y):
        """Wind (m/s) of member ``i`` at ``x``, ``y`` km from the vortex centre."""
        r = np.hypot(x, y) / 450.0
        speed = self.vortex[i] * np.exp(0.5 * (1 - r**2)) / 450.0
        return self.steer[i, 0] - speed * y, self.steer[i, 1] + speed * x

    def departure(self, i, lat, lon, hours):
        """Where the air at ``lat``, ``lon`` was ``hours`` earlier (km)."""
        x = (np.asarray(lon) - CENTER[1]) * KM * np.cos(np.radians(CENTER[0]))
        y = (np.asarray(lat) - CENTER[0]) * KM
        steps = int(round(hours * 2))
        for _ in range(steps):                                      # midpoint rule, 30 min
            u, v = self.wind(i, x, y)
            u, v = self.wind(i, x - 0.9 * u, y - 0.9 * v)
            x, y = x - 1.8 * u, y - 1.8 * v
        return x, y

    def anomalies(self, i, lat, lon, pressure, hours):
        """Temperature (K) and relative moisture anomalies, correlation 0.8."""
        x, y = self.departure(i, lat, lon, hours)
        arg = self.k[0] * x[..., None] + self.k[1] * y[..., None] \
            + self.tilt * np.log(np.asarray(pressure) / 1000.0)[..., None] + self.phase
        first, second = (np.cos(arg) @ a[0] + np.sin(arg) @ a[1] for a in self.amplitude[i])
        return 1.5 * first, 0.12 * (0.8 * first + 0.6 * second)


def valid_file(init, hour):
    """File-name date of a lead."""
    return (init + timedelta(hours=hour)).strftime("%Y-%m-%d_%H.00.00")


def write_state(path, case, i, lat, lon, hour):
    """One MPAS file with the fields the statistics read."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n, nz = len(lat), len(PRESSURE)
    grid = (np.repeat(lat[:, None], nz, 1), np.repeat(lon[:, None], nz, 1), np.tile(PRESSURE, (n, 1)))
    t, q = case.anomalies(i, *grid, hour)
    u, v = case.wind(i, (grid[1] - CENTER[1]) * KM * np.cos(np.radians(CENTER[0])), (grid[0] - CENTER[0]) * KM)
    temperature = 300.0 * (PRESSURE / 1000.0) ** 0.19 + t
    with nc4.Dataset(path, "w") as ds:
        for name, size in (("Time", None), ("nCells", n), ("nVertLevels", nz), ("nVertLevelsP1", nz + 1)):
            ds.createDimension(name, size)
        for name, value in (("latCell", lat), ("lonCell", lon)):
            ds.createVariable(name, "f8", ("nCells",))[:] = np.radians(value)
        ds.createVariable("areaCell", "f8", ("nCells",))[:] = 1.0
        ds.createVariable("zgrid", "f8", ("nCells", "nVertLevelsP1"))[:] = np.linspace(0, 14000.0, nz + 1)
        for name, value in (("theta", temperature * (1000.0 / PRESSURE) ** 0.286),
                            ("qv", 0.016 * (PRESSURE / 1000.0) ** 3 * (1 + q)),
                            ("pressure", grid[2] * 100.0),
                            ("uReconstructZonal", u), ("uReconstructMeridional", v)):
            ds.createVariable(name, "f4", ("Time", "nCells", "nVertLevels"))[:] = value[None]
        ds.createVariable("surface_pressure", "f4", ("Time", "nCells"))[:] = 101000.0


def write_observations(path, case, lat, lon, pressure, values=None):
    """Aircraft temperatures with every member's HofX, as an LETKF writes them.
    ``values`` replaces the simulated departures."""
    hofx = np.stack([case.anomalies(i, lat, lon, pressure, OBS_HOUR)[0]
                     + 300.0 * (pressure / 1000.0) ** 0.19 for i in range(case.n_member + 1)])
    mean = hofx[:-1].mean(axis=0)
    obs = hofx[-1] + OBS_ERROR * case.rng.standard_normal(len(lat)) if values is None else mean + values
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with h5py.File(path, "w") as f:
        meta = f.create_group("MetaData")
        meta["latitude"], meta["longitude"], meta["pressure"] = lat, lon, pressure * 100.0
        groups = {"ObsValue": obs, "ombg": obs - mean, "EffectiveQC0": np.zeros(len(lat)),
                  "ObsError": np.full(len(lat), OBS_ERROR)}
        groups.update({f"hofx0_{i + 1}": hofx[i] for i in range(case.n_member)})
        for name, value in groups.items():
            f.create_group(name)["airTemperature"] = value


def update(out, name, init, hour, obs_file, n_member, **options):
    """Run one preemptive update; returns the member template written."""
    member = os.path.join("ExtendedFC", init.strftime("%Y%m%d%H"), "mem{:03d}", f"mpasout.{valid_file(init, hour)}.nc")
    target = os.path.join(out, name, member)
    run_preempt(PreemptConfig(
        forecast_file=os.path.join(out, "fc_original", member), output_file=target,
        grid_file=os.path.join(out, "truth", f"init.{valid_file(init, hour)}.nc"), n_member=n_member,
        obs_files=[obs_file], sensors={"aircraft": {"variables": ["airTemperature"]}},
        hours_after_obs=hour - OBS_HOUR, n_processes=2, verbose=False, overwrite=True, **options))
    return target


def run_cycles(out, lat, lon, n_cycle, leads, n_member, n_obs):
    """Make the data, update and verify every cycle, lead and experiment."""
    for cycle in range(n_cycle):
        init, case = START + timedelta(days=cycle), Case(100 + cycle, n_member)
        folder = init.strftime("%Y%m%d%H")
        obs_file = os.path.join(out, "fc_original", "CyclingDA", folder, "dbOut", "obsout_da_{obs}.h5")
        rng = case.rng
        write_observations(obs_file.replace("{obs}", "aircraft"), case, rng.uniform(*LAT, n_obs),
                           rng.uniform(*LON, n_obs), np.exp(rng.uniform(np.log(150), np.log(1000), n_obs)))
        for hour in leads:
            valid = valid_file(init, hour)
            truth = os.path.join(out, "truth", f"init.{valid}.nc")
            write_state(truth, case, n_member, lat, lon, hour)
            original = os.path.join(out, "fc_original", "ExtendedFC", folder, "mem{:03d}", f"mpasout.{valid}.nc")
            for i in range(n_member):
                write_state(original.format(i + 1), case, i, lat, lon, hour)
            files = {"fc_original": original}
            for name, options in EXPERIMENTS.items():
                files[name] = update(out, name, init, hour, obs_file, n_member, **options)
            for name, template in files.items():
                stat = os.path.join(out, name, "VerifyModel", folder, f"f{hour:03d}", f"mpasstat.{valid}.nc")
                os.makedirs(os.path.dirname(stat), exist_ok=True)
                calculate_statistics(MPASConfig(
                    forecast_file=template, init_file=truth, output_file=stat, n_member=n_member,
                    variables=["T", "Qv"], regional=True, regions={"Global": (-90, 90)},
                    pres_levels=[850.0, 700.0, 500.0, 300.0], hgt_levels=[1000.0, 5000.0],
                    n_processes=1, verbose=False, overwrite=True))


def draw_scores(out, n_cycle, leads):
    """Skill against lead, with the package's own figures."""
    names = ["fc_original", *EXPERIMENTS]
    run_graphics({
        "paths": {"base_dir": out, "out_dir": os.path.join(out, "figures")},
        "experiments": {"names": names, "labels": [LABELS[n] for n in names],
                        "colors": ["black", "#E69F00", "#009E73", "#0072B2"],
                        "linestyles": ["-", ":", "--", "-"]},
        "time": {"start": int(START.strftime("%Y%m%d%H")),
                 "end": int((START + timedelta(days=n_cycle - 1)).strftime("%Y%m%d%H")), "interval_hours": 24},
        "forecast": {"start": leads[0], "length": leads[-1], "interval": leads[1] - leads[0]},
        "variables": ["T", "Qv"], "statistics": ["rms", "spread"], "region": "Global",
        "plot_types": ["forecast_lead_0d", "forecast_lead_diff_0d"]})


def draw_single_observation(out, lat, lon, n_member, hours=(0, 6, 12)):
    """Ensemble-mean temperature increment at 500 hPa from one observation
    2 K warmer than the forecast, at three times, for four localizations."""
    case, init = Case(7, n_member), START + timedelta(days=300)
    site = np.array([15.0]), np.array([124.0]), np.array([500.0])
    obs_file = os.path.join(out, "single", "obsout_da_{obs}.h5")
    write_observations(obs_file.replace("{obs}", "aircraft"), case, *site, values=np.array([2.0]))
    level = int(np.argmin(np.abs(np.log(PRESSURE / 500.0))))
    exner = (PRESSURE[level] / 1000.0) ** 0.286
    rows = {"No localization": dict(localization="distance", horizontal_cutoff_km=0.0, vertical_cutoff_lnp=0.0),
            **{LABELS[name]: options for name, options in EXPERIMENTS.items()}}

    def mean_temperature(template):
        total = 0.0
        for i in range(1, n_member + 1):
            with nc4.Dataset(template.format(i)) as ds:
                total = total + np.asarray(ds["theta"][0, :, level], dtype=np.float64)
        return total * exner / n_member

    # Path of the observed air: forward steps with the ensemble-mean wind.
    path, scale = {0: (float(site[1][0]), float(site[0][0]))}, KM * np.cos(np.radians(CENTER[0]))
    x, y = (site[1][0] - CENTER[1]) * scale, (site[0][0] - CENTER[0]) * KM
    for step in range(1, 2 * max(hours) + 1):
        u, v = np.mean([case.wind(i, x, y) for i in range(n_member)], axis=0)
        u, v = np.mean([case.wind(i, x + 0.9 * u, y + 0.9 * v) for i in range(n_member)], axis=0)
        x, y = x + 1.8 * u, y + 1.8 * v
        path[step / 2] = (x / scale + CENTER[1], y / KM + CENTER[0])

    fig, axes = plt.subplots(len(rows), len(hours), figsize=(3.5 * len(hours), 2.45 * len(rows)),
                             sharex=True, sharey=True, constrained_layout=True)
    levels = np.linspace(-1.5, 1.5, 16)                             # no contour at zero
    for col, hour in enumerate(hours):
        lead = OBS_HOUR + hour
        folder = os.path.join(out, "fc_original", "ExtendedFC", init.strftime("%Y%m%d%H"), "mem{:03d}",
                              f"mpasout.{valid_file(init, lead)}.nc")
        write_state(os.path.join(out, "truth", f"init.{valid_file(init, lead)}.nc"), case, n_member, lat, lon, lead)
        for i in range(n_member):
            write_state(folder.format(i + 1), case, i, lat, lon, lead)
        before = mean_temperature(folder)
        for row, (label, options) in enumerate(rows.items()):
            after = mean_temperature(update(out, "single", init, lead, obs_file, n_member, **options))
            ax = axes[row, col]
            filled = ax.tricontourf(lon, lat, after - before, levels=levels, cmap="RdBu_r", extend="both")
            track = np.array([path[h] for h in sorted(path) if h <= hour])
            ax.plot(track[:, 0], track[:, 1], color="black", lw=1.0)
            ax.plot(*path[0], marker="x", color="black", ms=6, mew=1.5, ls="none")
            ax.plot(*path[hour], marker="o", mfc="white", mec="black", ms=6, ls="none")
            ax.set(xlim=LON, ylim=LAT)
            if row == 0:
                ax.set_title(f"{hour} h after the observation", fontsize=11)
            if col == 0:
                ax.set_ylabel(f"{label}\nLatitude (°N)", fontsize=10)
            if row == len(rows) - 1:
                ax.set_xlabel("Longitude (°E)")
    bar = fig.colorbar(filled, ax=axes, shrink=0.6, pad=0.02, ticks=levels[::3])
    bar.set_label("Ensemble-mean T increment (K)")
    fig.suptitle("Update from one observation at 500 hPa (×); ○ = the observed air, moved with the mean wind",
                 fontsize=11)
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    fig.savefig(os.path.join(out, "figures", "single_observation.png"), dpi=130)
    plt.close(fig)


def main(argv=None):
    """Run the case."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="preempt_case", help="output directory")
    parser.add_argument("--quick", action="store_true", help="small mesh, few members, two cycles")
    args = parser.parse_args(argv)
    out = os.path.abspath(args.out)
    spacing, n_member, n_cycle, leads, n_obs = (
        (150.0, 12, 2, [6, 12], 120) if args.quick else (75.0, 24, 8, [6, 12, 18, 24], 300))
    edge = np.array([(a, b) for a in np.linspace(*LAT, 60) for b in np.linspace(*LON, 90)])
    lat, lon, _ = weight_points(edge[:, 0], edge[:, 1], spacing)
    run_cycles(out, lat, lon, n_cycle, leads, n_member, n_obs)
    draw_scores(out, n_cycle, leads)
    draw_single_observation(out, lat, lon, n_member)
    print(f"Figures in {os.path.join(out, 'figures')}")


if __name__ == "__main__":
    main()
