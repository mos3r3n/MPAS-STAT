"""Regression tests for problems found in a review of the code (2026-12)."""
import os
import sys
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

import h5py
import netCDF4 as nc4
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mpas_stat.core.bootstrap import bootstrap_reduction_ci  # noqa: E402
from mpas_stat.core.pooling import bootstrap_pool_reduction_ci, entry_difference_ci  # noqa: E402
from mpas_stat.core.timeutils import datetime_to_datefile, yyyymmddhh_to_datetime  # noqa: E402
from mpas_stat.graphics.collect import collect_lat_lon_2d, collect_profiles_1d  # noqa: E402
from mpas_stat.graphics.collect_forecast import (  # noqa: E402
    collect_forecast_lead_0d, collect_forecast_scorecard, collect_forecast_time_level_2d,
)
from mpas_stat.graphics.plots_2d import _time_level_panel_data  # noqa: E402
from mpas_stat.model import interp  # noqa: E402
from mpas_stat.obs.channel_cov import correlation_channels  # noqa: E402
from mpas_stat.obs.collect import collect_obs_forecast_profiles_1d  # noqa: E402
from mpas_stat.obs.common import obs_diag_forecast_file, resolve_statistics_settings  # noqa: E402
from mpas_stat.obs.reader import _resolve_h5_path, load_observation_data  # noqa: E402

BOOT = {"n_boot": 100, "ci": 95, "seed": 0}


class TestMissingCycles(unittest.TestCase):
    """Two identical experiments differ by 0 %, whichever cycles are missing."""

    CYCLES = ["2024091700", "2024091706", "2024091712", "2024091718"]
    VALUES = [1.0, 10.0, 2.0, 3.0]
    LEADS = (6, 12)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.missing = {"ref": "2024091712", "exp": "2024091706"}       # same NUMBER of cycles
        for exp, skip in self.missing.items():
            for cycle, value in zip(self.CYCLES, self.VALUES):
                if cycle == skip:
                    continue
                base = os.path.join(self.root, exp, "VerifyModel", cycle)
                date = yyyymmddhh_to_datetime(cycle)
                self._write(os.path.join(base, f"mpasstat.{datetime_to_datefile(date)}.nc"), value)
                for lead in self.LEADS:
                    valid = datetime_to_datefile(date + timedelta(hours=lead))
                    self._write(os.path.join(base, f"f{lead:03d}", f"mpasstat.{valid}.nc"), value + lead)

    @staticmethod
    def _write(path, value):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with nc4.Dataset(path, "w") as ds:
            for name, dim, values in (("PressureLevels", "nPressureLevels", [850.0, 500.0]),
                                      ("LatBins", "nLatBins", [0.0, 10.0]), ("LonBins", "nLonBins", [0.0, 10.0, 20.0])):
                ds.createDimension(dim, len(values))
                ds.createVariable(name, "f8", (dim,))[:] = values
            for group, dims in (("T/0D/Global", ()), ("T/1D/vert_pres_profile_Global", ("nPressureLevels",)),
                                ("T/2D/lat_lon", ("nLatBins", "nLonBins"))):
                g = ds.createGroup(group)
                for name, v in (("rms", value), ("weight", 1.0)):
                    g.createVariable(name, "f8", dims)[...] = v

    def config(self, aggregation):
        return {"paths": {"base_dir": self.root}, "experiments": {"names": ["ref", "exp"]}, "variables": ["T"],
                "statistics": ["rms"], "region": "Global", "time_aggregation": aggregation,
                "time": {"start": self.CYCLES[0], "end": self.CYCLES[-1], "interval_hours": 6},
                "forecast": {"start": 6, "length": 12, "interval": 6},
                "scorecard": {"rows": [{"variable": "T", "levels": [850, 500]}, {"variable": "T"}]}}

    def test_model_collectors(self):
        for aggregation in ("pooled", "mean"):
            cfg = self.config(aggregation)
            stores = {
                "profiles": collect_profiles_1d(cfg, "vert_pres_profile_Global", "rms"),
                "maps": collect_lat_lon_2d(cfg, "rms"),
                "lead": collect_forecast_lead_0d(cfg, "rms"),
                "time_level": collect_forecast_time_level_2d(cfg, "vert_pres_profile_Global", "rms"),
            }
            pairs = {name: (store["ref"]["T"], store["exp"]["T"]) for name, store in stores.items()}
            card, _ = collect_forecast_scorecard(cfg, "rms")
            pairs.update({f"scorecard {i}": pair for i, pair in enumerate(zip(card["ref"], card["exp"]))})
            for name, (ref, exp) in pairs.items():
                with self.subTest(figure=name, aggregation=aggregation):
                    self.assertEqual(len(ref["cycles"]), 3)
                    for part in entry_difference_ci(ref, exp, BOOT):
                        np.testing.assert_allclose(part, 0.0, atol=1e-9)

    def test_observation_collector(self):
        cycles = [yyyymmddhh_to_datetime(c) for c in self.CYCLES]
        for exp, skip in self.missing.items():
            for cycle, value in zip(cycles, self.VALUES):
                if cycle == yyyymmddhh_to_datetime(skip):
                    continue
                path = obs_diag_forecast_file(self.root, exp, "aircraft", cycle, 6)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with nc4.Dataset(path, "w") as ds:
                    ds.createDimension("nLevels", 2)
                    ds.createVariable("Levels", "f8", ("nLevels",))[:] = [850.0, 500.0]
                    g = ds.createGroup("omf/airTemperature/1D/vert_pres_profile_global")
                    for name, v in (("RMS", value), ("Count", 5.0)):
                        g.createVariable(name, "f8", ("nLevels",))[:] = v
        ref, exp = (collect_obs_forecast_profiles_1d(
            self.root, name, "aircraft", cycles, 6, ["T"], ["airTemperature"], "vert_pres_profile_global",
            "Pressure (hPa)", True, BOOT, "pooled")["RMS"]["T"] for name in ("ref", "exp"))
        np.testing.assert_allclose(entry_difference_ci(ref, exp, BOOT)[0], 0.0, atol=1e-9)

    def test_time_level_panel(self):
        ref, exp = np.array([[1.0], [10.0], [3.0]]), np.array([[1.0], [2.0], [3.0]])
        out = _time_level_panel_data(exp, ref, True, "T", {}, ["a", "c", "d"], ["a", "b", "d"])
        np.testing.assert_allclose(out[:, 0], [0.0, np.nan, 0.0])

    def test_no_common_cycle(self):
        entry = {"samples": np.ones((1, 2)), "pool": None}
        out = entry_difference_ci(dict(entry, cycles=["a"]), dict(entry, cycles=["b"]), BOOT)
        self.assertTrue(np.all(np.isnan(out)))

    def test_unpaired_input_is_an_error(self):
        pool = {"kind": "rms", "w": np.ones((3, 1)), "m1": np.ones((3, 1)), "m2": np.ones((3, 1))}
        short = {k: (v if k == "kind" else v[:2]) for k, v in pool.items()}
        with self.assertRaises(ValueError):
            bootstrap_pool_reduction_ci(pool, short)
        with self.assertRaises(ValueError):
            bootstrap_reduction_ci(np.ones((3, 1)), np.ones((2, 1)))

    def test_values_missing_in_one_experiment_are_left_out_of_both(self):
        ref = np.array([[1.0], [10.0], [3.0]])
        exp = np.array([[1.0], [np.nan], [3.0]])
        np.testing.assert_allclose(bootstrap_reduction_ci(ref, exp, n_boot=50)[0], 0.0)

    def test_unpaired_cycles_are_not_resampled(self):
        # Test lacks every other cycle: the interval must equal the one from
        # the paired cycles alone (resampling empty cycles widens it).
        rng = np.random.default_rng(1)
        ref = 1 + 0.3 * rng.standard_normal(20)
        exp = 0.9 * ref * (1 + 0.05 * rng.standard_normal(20))
        has = np.arange(20) % 2 == 1

        def pool(v, w):
            n = len(v)
            return {"kind": "rms", "w": w[:, None].astype(float),
                    "m1": np.full((n, 1), np.nan), "m2": (v ** 2)[:, None]}
        full = bootstrap_pool_reduction_ci(pool(ref, np.ones(20)), pool(exp, has * 1.0), **BOOT)
        paired = bootstrap_pool_reduction_ci(pool(ref[has], np.ones(10)), pool(exp[has], np.ones(10)),
                                             **BOOT)
        np.testing.assert_allclose(full, paired)
        exp_nan = np.where(has, exp, np.nan)[:, None]
        np.testing.assert_allclose(bootstrap_reduction_ci(ref[:, None], exp_nan, **BOOT),
                                   bootstrap_reduction_ci(ref[has, None], exp[has, None], **BOOT))


class TestMissingCyclesExample(unittest.TestCase):
    """The documentation figure of examples/model/missing_cycles.py."""

    def setUp(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "model"))
        self.addCleanup(sys.path.pop, 0)
        import missing_cycles
        self.example = missing_cycles

    def test_true_difference_is_recovered(self):
        result = self.example.differences()
        for case in ("complete", "by date"):
            for part in result[case]:                                   # value and both ends of the interval
                np.testing.assert_allclose(part, self.example.TEST_DIFFERENCE, atol=1e-6)
        self.assertTrue(np.all(result["by position"][0] < -15.0))       # the error this guards against
        self.assertTrue(np.all(result["own cycles"] < -15.0))

    def test_figure_is_drawn(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "missing_cycles.png")
            self.example.plot(path)
            self.assertGreater(os.path.getsize(path), 10000)


class TestRadianceReader(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name

    def write(self, channels=None):
        path = os.path.join(self.root, "obsout_da_mhs_n19.h5")
        with h5py.File(path, "w") as f:
            f["MetaData/latitude"], f["MetaData/longitude"] = np.zeros(4), np.zeros(4)
            if channels is not None:
                f["Channel"] = np.asarray(channels)
            value = np.tile([0.0, 1.0, 2.0], (4, 1))
            error = np.ones((4, 3))
            error[1], error[2], error[3, 0] = 9.969209968386869e36, -3.3687953e38, np.nan
            f["ombg/brightnessTemperature"], f["ObsError/brightnessTemperature"] = value, error
            for i in (1, 2):
                f[f"hofx0_{i}/brightnessTemperature"] = value + i
        return path

    def load(self, path, channel):
        return load_observation_data(path, "mhs_n19", channel, 3, 0, 2, resolve_statistics_settings({}))

    def test_fill_values_in_obs_error_are_rejected(self):
        np.testing.assert_array_equal(self.load(self.write(), 1)["qc"], [0, 99, 99, 99])

    def test_channels_are_found_by_number(self):
        self.assertEqual(self.load(self.write(), 3)["innov"][0], 2.0)               # no Channel: by position
        path = self.write([3, 4, 5])
        self.assertEqual(self.load(path, 4)["innov"][0], 1.0)
        self.assertIsNone(self.load(path, 1))
        self.assertEqual(correlation_channels({"correlation_channels": {"mhs_n19": "all"}}, "mhs_n19", [3], path), [3, 4, 5])
        self.assertEqual(self.load(self.write([0, 0, 0]), 3)["innov"][0], 2.0)      # unusable: by position

    def test_file_of_another_sensor_is_not_used(self):
        def touch(name):
            Path(self.root, name).touch()
        touch("obsout_da_sfcship.h5")
        self.assertIsNone(_resolve_h5_path(os.path.join(self.root, "obsout_da_sfc.h5")))
        touch("obsout_da_sfc_ship.h5")
        self.assertIsNone(_resolve_h5_path(os.path.join(self.root, "obsout_da_sfc.h5")))
        touch("obsout_da_sfc_2024091700.h5")
        self.assertTrue(_resolve_h5_path(os.path.join(self.root, "obsout_da_sfc.h5")).endswith("sfc_2024091700.h5"))


class TestInterpolationSetup(unittest.TestCase):
    def test_more_threads_than_cores(self):
        self.assertGreaterEqual(interp.configure_numba_threads(10**4), 1)

    def test_monotonic_profiles_take_the_same_path(self):
        rng = np.random.default_rng(0)
        up = np.sort(rng.uniform(10.0, 1000.0, (50, 8)), axis=1)
        for coord in (up, up[:, ::-1]):
            for log_space in (False, True):
                fast = interp._pack_monotonic_profiles(coord, log_space)
                slow = interp._pack_profile_coord_arrays(*interp._prepare_profile_coord_arrays(coord, log_space))
                for a, b in zip(fast, slow):
                    np.testing.assert_array_equal(a, b)
                    self.assertEqual(a.dtype, b.dtype)
        broken = up.copy()
        broken[3, 4] = np.nan
        mixed = up.copy()
        mixed[2] = mixed[2, ::-1]
        negative = up - 500.0
        self.assertIsNone(interp._pack_monotonic_profiles(broken, False))
        self.assertIsNone(interp._pack_monotonic_profiles(mixed, False))
        self.assertIsNone(interp._pack_monotonic_profiles(negative, True))


if __name__ == "__main__":
    unittest.main()
