"""Comparing two experiments when one of them lacks a cycle.

Writes small model-space statistics files for a Control and a Test whose RMSE
is 10 % lower at every level and cycle, removes one cycle of Test, and reads
them with the package's own collector. The percent difference should stay at
-10 %. The figure also shows what happens if the cycles are paired by their
position in the list instead of by date.

    python examples/model/missing_cycles.py [missing_cycles.png]
"""
import os
import sys
import tempfile
from datetime import datetime, timedelta

import netCDF4 as nc4
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

from mpas_stat.core.pooling import entry_difference_ci, entry_value  # noqa: E402
from mpas_stat.graphics.collect import collect_profiles_1d  # noqa: E402

PROFILE = "vert_pres_profile_Global"
LEVELS = np.array([1000.0, 925.0, 850.0, 700.0, 500.0, 400.0, 300.0, 250.0, 200.0])
CYCLES = [datetime(2024, 9, 13) + timedelta(hours=6 * i) for i in range(12)]
MISSING = 4                                     # index of the cycle Test lacks
TEST_DIFFERENCE = -10.0                         # percent, at every level and cycle
BOOT = {"n_boot": 1000, "ci": 95, "seed": 0}


def control_rmse():
    """RMSE (cycle, level) of Control: larger aloft, with a hard-to-predict
    spell in the middle of the period."""
    spell = 1.0 + 1.6 * np.exp(-0.5 * ((np.arange(len(CYCLES)) - MISSING) / 1.2) ** 2)
    return spell[:, None] * (0.8 + 0.6 * (1000.0 - LEVELS) / 800.0)[None, :]


def write_statistics(root, test_lacks=()):
    """One mpasstat file per experiment and cycle."""
    rmse = control_rmse()
    for name, factor in (("control", 1.0), ("test", 1.0 + TEST_DIFFERENCE / 100.0)):
        for i, cycle in enumerate(CYCLES):
            if name == "test" and i in test_lacks:
                continue
            folder = os.path.join(root, name, "VerifyModel", f"{cycle:%Y%m%d%H}")
            os.makedirs(folder, exist_ok=True)
            with nc4.Dataset(os.path.join(folder, f"mpasstat.{cycle:%Y-%m-%d_%H.%M.%S}.nc"), "w") as ds:
                ds.createDimension("nPressureLevels", LEVELS.size)
                ds.createVariable("PressureLevels", "f8", ("nPressureLevels",))[:] = LEVELS
                group = ds.createGroup(f"T/1D/{PROFILE}")
                group.createVariable("rms", "f8", ("nPressureLevels",))[:] = factor * rmse[i]
                group.createVariable("weight", "f8", ("nPressureLevels",))[:] = 1.0


def collect(test_lacks=()):
    """The collector's (Control, Test) entries for temperature RMSE."""
    with tempfile.TemporaryDirectory() as root:
        write_statistics(root, test_lacks)
        profiles = collect_profiles_1d(
            {"paths": {"base_dir": root}, "experiments": {"names": ["control", "test"]}, "variables": ["T"],
             "statistics": ["rms"], "region": "Global",
             "time": {"start": f"{CYCLES[0]:%Y%m%d%H}", "end": f"{CYCLES[-1]:%Y%m%d%H}", "interval_hours": 6}},
            PROFILE, "rms")
    return profiles["control"]["T"], profiles["test"]["T"]


def by_position(entry, n):
    """The first n cycles of an entry without their dates, so that they are
    paired by position."""
    pool = {k: (v if k == "kind" else v[:n]) for k, v in entry["pool"].items()}
    return {"samples": entry["samples"][:n], "pool": pool}


def differences():
    """{case: (difference, lower, upper)} in percent, per level."""
    control, test = collect()
    out = {"complete": entry_difference_ci(control, test, BOOT)}
    control, test = collect(test_lacks=(MISSING,))
    out["by date"] = entry_difference_ci(control, test, BOOT)
    n = len(test["cycles"])
    out["by position"] = entry_difference_ci(by_position(control, n), by_position(test, n), BOOT)
    # What the two RMSE curves of a profile figure suggest: each uses all of its own cycles.
    out["own cycles"] = 100.0 * (entry_value(test) / entry_value(control) - 1.0)
    return out


def plot(path):
    """Draw the RMSE series and the percent differences."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange, violet, magenta = "#257de0", "#f47230", "#6a4ce2", "#ee7fac"
    ink, muted = "#191919", "#666666"
    result = differences()
    level = int(np.flatnonzero(LEVELS == 500.0)[0])
    control = control_rmse()[:, level]
    test = control * (1.0 + TEST_DIFFERENCE / 100.0)
    test[MISSING] = np.nan

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.15, 1]},
                                      constrained_layout=True)
    x = np.arange(len(CYCLES))
    left.axvspan(MISSING - 0.5, MISSING + 0.5, color="0.93", lw=0)
    left.plot(x, control, "-o", color=blue, lw=2, ms=6, label="Control")
    left.plot(x, test, "-s", color=orange, lw=2, ms=6, label="Test (10 % lower)")
    left.set_ylim(0, 1.25 * control.max())
    left.text(MISSING, 1.18 * control.max(), "missing in Test", ha="center", va="center", color=muted, fontsize=10)
    left.set_xticks(x[::2], [f"{c:%d %b\n%H} UTC" for c in CYCLES[::2]])
    left.set_ylabel("500 hPa temperature RMSE (K)")
    left.set_title("(a) RMSE of each cycle", loc="left", color=ink)
    left.legend(frameon=False, loc="upper right")

    right.axvline(0, color=muted, lw=1)
    right.axvline(TEST_DIFFERENCE, color="0.75", lw=7, label="Truth")
    for case, colour, style, marker in (("by date", violet, "-", "o"), ("by position", magenta, "--", "s")):
        diff, low, high = result[case]
        right.fill_betweenx(LEVELS, low, high, color=colour, alpha=0.15, lw=0)
        right.plot(diff, LEVELS, style, color=colour, marker=marker, lw=2, ms=6, label=f"Cycles paired {case}")
    right.set_xlim(-31, 17)
    right.set_ylim(1020, 180)
    right.set_yticks([1000, 850, 700, 500, 300, 200])
    right.set_ylabel("Pressure (hPa)")
    right.set_xlabel("RMSE difference, Test − Control (%)")
    right.set_title("(b) Difference and 95 % interval", loc="left", color=ink)
    right.legend(frameon=False, loc="center right")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="0.9", lw=0.8)
        ax.set_axisbelow(True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    for name, value in differences().items():
        value = value if name == "own cycles" else value[0]
        print(f"{name:12s} {value.min():7.2f} .. {value.max():7.2f} %")
    plot(sys.argv[1] if len(sys.argv) > 1 else "missing_cycles.png")
