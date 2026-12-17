"""Synthetic test case for EFSO, checked against data denial.

    python examples/efso/synthetic_case.py --out efso_case           # about 1 minute
    python examples/efso/synthetic_case.py --out efso_case --quick

Uses the vortex case of examples/preempt/synthetic_case.py. Three kinds of
temperature observation update the forecast at 6 h, and their impact on the
forecast error at 12 h is estimated with EFSO (method "preemptive"):

    sondes     few, accurate
    aircraft   many, less accurate
    sfc        near the ground, 2 K too warm, which the assimilation does not know

Data denial gives the reference: the update is repeated without each kind,
and the forecast errors are compared. The impact is also estimated against
independent sondes valid at 12 h instead of the true state. Needs no input data.
"""
import argparse
import importlib.util
import os
from datetime import timedelta

import h5py
import netCDF4 as nc4
import numpy as np

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "preempt", "synthetic_case.py")
_SPEC = importlib.util.spec_from_file_location("preempt_synthetic_case", _PATH)
base = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(base)              # also puts src/ on the path

from mpas_stat.efso.config import EfsoConfig  # noqa: E402
from mpas_stat.efso.driver import run_efso  # noqa: E402
from mpas_stat.efso.plot import efso_file, read_impacts, run_plots  # noqa: E402
from mpas_stat.graphics.style import plt  # noqa: E402

LEAD = 12
# number, error (K), bias (K), pressure range (hPa), IODA variable
SENSORS = {"sondes": (40, 0.3, 0.0, (150, 1000), "airTemperature"),
           "aircraft": (200, 0.6, 0.0, (150, 1000), "airTemperature"),
           "sfc": (100, 0.6, 2.0, (990, 1000), "airTemperatureAt2M")}
LABELS = {"sfc": "sfc (2 K too warm)"}         # in the figures
VERIFYING = (300, 0.5, 0.0, (150, 1000), "airTemperature")


def write_sensor(path, case, name, hour=base.OBS_HOUR, settings=None):
    """One obsout file with the members' HofX ``hour`` hours into the forecast."""
    number, error, bias, levels, variable = settings or SENSORS[name]
    rng = case.rng
    lat, lon = rng.uniform(*base.LAT, number), rng.uniform(*base.LON, number)
    pressure = np.exp(rng.uniform(*np.log(levels), number))
    hofx = np.stack([case.anomalies(i, lat, lon, pressure, hour)[0] for i in range(case.n_member + 1)]) + 280
    obs = hofx[-1] + bias + error * rng.standard_normal(number)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with h5py.File(path, "w") as f:
        meta = f.create_group("MetaData")
        meta["latitude"], meta["longitude"], meta["pressure"] = lat, lon, pressure * 100.0
        f["ObsType"] = np.full(number, 120)
        groups = {"ObsValue": obs, "ombg": obs - hofx[:-1].mean(axis=0), "EffectiveQC0": np.zeros(number),
                  "ObsError": np.full(number, error)}
        groups.update({f"hofx0_{i + 1}": hofx[i] for i in range(case.n_member)})
        for group, value in groups.items():
            f.create_group(group)[variable] = value


def run_cycles(out, lat, lon, n_cycle, n_member):
    """EFSO and data denial for every cycle; returns the denial impacts
    {sensor: [J/kg per cycle]}."""
    denial = {name: [] for name in SENSORS}
    for cycle in range(n_cycle):
        init, case = base.START + timedelta(days=cycle), base.Case(500 + cycle, n_member)
        folder = os.path.join(out, "exp", "data", init.strftime("%Y%m%d%H"))
        for i in range(n_member):
            base.write_state(os.path.join(folder, f"mem{i + 1:03d}", "mpasout.nc"), case, i, lat, lon, LEAD)
        truth = os.path.join(folder, "truth.nc")
        base.write_state(truth, case, n_member, lat, lon, LEAD)
        for name in SENSORS:
            write_sensor(os.path.join(folder, "dbOut", f"obsout_da_{name}.h5"), case, name)

        write_sensor(os.path.join(folder, "dbOut", "verify_sondes.h5"), case, "sondes", LEAD, VERIFYING)

        def error_after(sensors, output, **options):
            run_efso(EfsoConfig(
                method="preemptive", forecast_file=os.path.join(folder, "mem{:03d}", "mpasout.nc"),
                n_member=n_member, verification_file=truth, grid_file=truth,
                obs_files=[os.path.join(folder, "dbOut", "obsout_da_{obs}.h5")],
                sensors={name: {"variables": [SENSORS[name][4]]} for name in sensors},
                horizontal_cutoff_km=900.0, vertical_cutoff_lnp=1.0, advection_factor=1.0,
                hours_after_obs=LEAD - base.OBS_HOUR, output_file=output, n_processes=1, verbose=False, overwrite=True,
                **options))
            with nc4.Dataset(output) as ds:
                return ds.error_analysis

        complete = error_after(list(SENSORS), efso_file(out, "exp", init))
        error_after(list(SENSORS), efso_file(out, "exp_observations", init), verify_against="observations",
                    background_forecast=os.path.join(folder, "mem{:03d}", "mpasout.nc"),
                    verify_obs_files=[os.path.join(folder, "dbOut", "verify_{obs}.h5")],
                    verify_sensors={"sondes": {"variables": ["airTemperature"]}})
        for name in SENSORS:
            without = [other for other in SENSORS if other != name]
            denial[name].append(complete - error_after(without, os.path.join(folder, f"without_{name}.nc")))
    return denial


def draw_denial(out, config, denial):
    """EFSO against data denial, one point per cycle and sensor."""
    cycles = read_impacts(config)
    fig, ax = plt.subplots(figsize=(5.2, 4.6), constrained_layout=True)
    points = []
    for (name, reference), color, marker in zip(denial.items(), ("#2a78d6", "#eb6834", "#1baf7a"), "os^"):
        estimate = [impact[source == name].sum() for source, _, _, impact in cycles]
        ax.plot(reference, estimate, marker, color=color, ms=7, mec="white", mew=0.8, ls="none",
                label=LABELS.get(name, name))
        points += [*reference, *estimate]
    low, high = min(points), max(points)
    pad = 0.06 * (high - low)
    ax.plot([low - pad, high + pad], [low - pad, high + pad], color="black", lw=0.9, zorder=0)
    ax.axhline(0, color="0.6", lw=0.8, zorder=0)
    ax.axvline(0, color="0.6", lw=0.8, zorder=0)
    ax.set(xlim=(low - pad, high + pad), ylim=(low - pad, high + pad), xlabel="Data denial (J/kg)", ylabel="EFSO (J/kg)",
           title="Change of the 12 h forecast error per cycle")
    ax.legend(loc="upper left")
    fig.savefig(os.path.join(out, "figures", "efso_denial.png"), dpi=200)
    plt.close(fig)


def draw_verification(out, config):
    """Impacts verified against the true state and against observations."""
    state = read_impacts(config)
    observed = read_impacts(dict(config, experiment="exp_observations"))
    fig, ax = plt.subplots(figsize=(5.2, 4.4), constrained_layout=True)
    for name, color, marker in zip(SENSORS, ("#2a78d6", "#eb6834", "#1baf7a"), "os^"):
        x, y = ([impact[source == name].sum() for source, _, _, impact in cycles] for cycles in (state, observed))
        ax.plot(x, y, marker, color=color, ms=7, mec="white", mew=0.8, ls="none",
                label=LABELS.get(name, name))
    ax.axhline(0, color="0.6", lw=0.8, zorder=0)
    ax.axvline(0, color="0.6", lw=0.8, zorder=0)
    ax.set(xlabel="Verified against the true state (J/kg)", ylabel="Verified against sondes (misfit)",
           title="EFSO per cycle with two references")
    ax.legend(loc="lower right")
    fig.savefig(os.path.join(out, "figures", "efso_verification.png"), dpi=200)
    plt.close(fig)


def main(argv=None):
    """Run the case; returns the data-denial impacts."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="efso_case", help="output directory")
    parser.add_argument("--quick", action="store_true", help="small mesh, few members, two cycles")
    args = parser.parse_args(argv)
    out = os.path.abspath(args.out)
    spacing, n_member, n_cycle = (150.0, 16, 2) if args.quick else (75.0, 24, 12)
    edge = np.array([(a, b) for a in np.linspace(*base.LAT, 60) for b in np.linspace(*base.LON, 90)])
    lat, lon, _ = base.weight_points(edge[:, 0], edge[:, 1], spacing)
    denial = run_cycles(out, lat, lon, n_cycle, n_member)
    config = {"paths": {"base_dir": out, "out_dir": os.path.join(out, "figures")}, "experiment": "exp",
              "time": {"start": int(base.START.strftime("%Y%m%d%H")), "interval_hours": 24,
                       "end": int((base.START + timedelta(days=n_cycle - 1)).strftime("%Y%m%d%H"))},
              "map_bin_width": 2.5, "source_labels": LABELS}
    run_plots(config)
    draw_denial(out, config, denial)
    draw_verification(out, config)
    print(f"Figures in {os.path.join(out, 'figures')}")
    return denial


if __name__ == "__main__":
    main()
