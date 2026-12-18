"""Tests of the preemptive-forecast stage (mpas_stat.preempt).

The core claim is checked against an independent formula: with linear
dynamics and no localization, updating the later forecast equals running
the ensemble Kalman filter at the observation time and the model after it.
A small twin experiment (a smooth field advected by a known wind) checks
the file-level stage, the localization and its advection.
"""
import csv
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import netCDF4 as nc4
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mpas_stat.model.config import MPASConfig  # noqa: E402
from mpas_stat.model.driver import calculate_statistics  # noqa: E402
from mpas_stat.preempt.config import PreemptConfig  # noqa: E402
from mpas_stat.preempt.driver import run_preempt  # noqa: E402
from mpas_stat.preempt.flow import modulate, normalize, solve, unique_triples  # noqa: E402
from mpas_stat.preempt.observations import standard_pressure  # noqa: E402
from mpas_stat.preempt.weights import (  # noqa: E402
    WeightField, gaspari_cohn, local_transform, unit_vectors, upstream, weight_points,
)

ROOT = Path(__file__).resolve().parents[1]


class TestTransform(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.n, nx, ny = 12, 30, 20
        x1 = rng.standard_normal((nx, self.n))
        h = rng.standard_normal((ny, nx))
        self.model = rng.standard_normal((nx, nx)) / np.sqrt(nx)
        self.err = rng.uniform(0.5, 2.0, ny)
        self.x1, self.h = x1, h
        self.y = h @ x1
        self.departure = rng.standard_normal(ny)
        self.pert = self.y - self.y.mean(axis=1, keepdims=True)

    def _transform(self, **kw):
        return local_transform(self.pert, self.departure, (1.0 / self.err**2)[None], **kw)[0]

    def test_equals_kalman_filter_followed_by_the_model(self):
        # Kalman filter at the observation time, then the model ...
        mean = self.x1.mean(axis=1)
        p = np.cov(self.x1)
        gain = p @ self.h.T @ np.linalg.inv(self.h @ p @ self.h.T + np.diag(self.err**2))
        mean_forecast = self.model @ (mean + gain @ self.departure)
        cov_forecast = self.model @ (p - gain @ self.h @ p) @ self.model.T
        # ... equals the weights applied to the members' own forecasts.
        x2 = self.model @ self.x1
        updated = x2 + (x2 - x2.mean(axis=1, keepdims=True)) @ self._transform()
        np.testing.assert_allclose(updated.mean(axis=1), mean_forecast, atol=1e-10)
        np.testing.assert_allclose(np.cov(updated), cov_forecast, atol=1e-10)

    def test_rtpp_and_mean_only(self):
        x = self.x1 - self.x1.mean(axis=1, keepdims=True)
        w_mean = self._transform(mean_only=True)
        relaxed = x + x @ self._transform(rtpp=1.0)
        np.testing.assert_allclose(relaxed.mean(axis=1), x @ w_mean, atol=1e-10)
        np.testing.assert_allclose(np.cov(relaxed), np.cov(x), atol=1e-10)


class TestFlowLocalization(unittest.TestCase):
    """Modulated ensemble and gain-form solution against explicit matrices."""

    def setUp(self):
        self.rng = np.random.default_rng(5)
        self.n = 6                                              # 56 modulated members
        self.x = self.rng.standard_normal((25, self.n))
        self.x -= self.x.mean(axis=1, keepdims=True)

    def test_unique_triples_reproduce_the_cubed_correlation(self):
        self.assertEqual(len(unique_triples(24)[0]), 2600)      # Brook et al. (2026)
        w = normalize(self.x, 0.0)
        z = modulate(w, unique_triples(self.n))
        np.testing.assert_allclose(z @ z.T, (w @ w.T) ** 3, atol=1e-6)
        np.testing.assert_allclose(np.sum(z**2, axis=1), 1.0, atol=1e-6)

    def test_matches_the_explicit_kalman_gain(self):
        w_x, s_x = normalize(self.x, 0.0), self.x.std(axis=1, ddof=1)
        for n_obs in (20, 90):                                  # fewer / more than modulated members
            with self.subTest(n_obs=n_obs):
                y = self.rng.standard_normal((n_obs, self.n))
                y -= y.mean(axis=1, keepdims=True)
                error = self.rng.uniform(0.5, 1.5, n_obs)
                departure = self.rng.standard_normal(n_obs)
                w_y, s_y = normalize(y, 0.0), y.std(axis=1, ddof=1)
                increments = solve(w_y, s_y, y, departure, error).increments(
                    w_x.astype(np.float32), s_x.astype(np.float32))
                # Everything scaled by the observation error, so that R = I.
                p_xy = np.outer(s_x, s_y / error) * (w_x @ w_y.T) ** 3
                p_yy = np.outer(s_y / error, s_y / error) * (w_y @ w_y.T) ** 3
                value, vector = np.linalg.eigh(p_yy + np.eye(n_obs))
                inverse = (vector / value) @ vector.T
                np.testing.assert_allclose(increments[:, 0], p_xy @ inverse @ (departure / error), atol=2e-5)
                # Reduced gain of the ensemble square-root filter.
                root = (vector * np.sqrt(value)) @ vector.T
                gain = p_xy @ np.linalg.inv(root) @ np.linalg.inv(root + np.eye(n_obs))
                np.testing.assert_allclose(increments[:, 1:], -gain @ (y / error[:, None]), atol=2e-5)


class TestGeometry(unittest.TestCase):
    def test_gaspari_cohn(self):
        value = gaspari_cohn(np.array([0.0, 250.0, 499.9, 500.0, 900.0]), 500.0)
        np.testing.assert_allclose(value, [1.0, 5.0 / 24.0, 0.0, 0.0, 0.0], atol=1e-9)

    def test_weight_points_cover_the_mesh(self):
        rng = np.random.default_rng(0)
        for lat, lon in ((rng.uniform(-90, 90, 3000), rng.uniform(-180, 180, 3000)),    # global
                         (rng.uniform(-5, 10, 500), rng.uniform(174, 188, 500) % 360)):  # dateline
            plat, plon, radius = weight_points(lat, lon, 200.0)
            field = WeightField(plat, plon, np.zeros(1), radius, np.zeros((len(plat), 1, 2), np.float32))
            matrix = field.horizontal(lat, lon)
            np.testing.assert_allclose(np.asarray(matrix.sum(axis=1)).ravel(), 1.0, atol=1e-5)
            self.assertGreaterEqual(np.diff(matrix.indptr).min(), 3)
            # Linear fields (here the position itself) are interpolated closely.
            error = matrix @ unit_vectors(plat, plon) - unit_vectors(lat, lon)
            self.assertLess(np.abs(error).max() * 6371.0, 100.0)

    def test_upstream(self):
        lat, lon = upstream(np.array([0.0, 0.0]), np.array([0.0, 0.0]),
                            np.array([10.0, 0.0]), np.array([0.0, 10.0]), 6.0)
        degrees = np.degrees(10.0 * 6 * 3600.0 / 6371229.0)
        np.testing.assert_allclose(lat, [0.0, -degrees], atol=1e-9)
        np.testing.assert_allclose(lon, [-degrees, 0.0], atol=1e-9)

    def test_standard_pressure(self):
        np.testing.assert_allclose(standard_pressure(np.array([0.0, 5.574, 16.18])), [1013.25, 500, 100], rtol=2e-3)


class Twin:
    """A smooth 3-D field carried eastward by a uniform wind: truth and
    members at the observation time and ``hours`` later, as MPAS and IODA
    files."""

    n_member, n_level, wind, hours = 30, 8, 25.0, 6.0

    def __init__(self, root):
        rng = np.random.default_rng(3)
        self.root = root
        n = 900
        self.lat, self.lon = rng.uniform(-8, 8, n), rng.uniform(95, 125, n)
        self.p = np.geomspace(100000.0, 20000.0, self.n_level)
        waves = 40
        self.k = rng.normal(0, 0.45, (waves, 2))            # per degree
        self.phase = rng.uniform(0, 2 * np.pi, waves)
        self.vert = rng.uniform(0, 2.0, waves)
        self.amp = rng.standard_normal((self.n_member + 1, waves, 2)) * np.sqrt(2.0 / waves)

        for i in range(self.n_member + 1):
            path = os.path.join(root, "truth.nc") if i == self.n_member else self.member(i + 1)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            self._write_mpas(path, self.state(i, self.lat, self.lon, self.p, self.hours))
        n_obs = 400
        lat, lon = rng.uniform(-8, 8, n_obs), rng.uniform(95, 125, n_obs)
        pres = np.exp(rng.uniform(np.log(20000.0), np.log(100000.0), n_obs))
        hofx = np.stack([self.point(i, lat, lon, pres, 0.0) for i in range(self.n_member + 1)])
        self.error = 0.3
        obs = hofx[-1] + self.error * rng.standard_normal(n_obs)
        os.makedirs(os.path.join(root, "dbOut"))
        with h5py.File(os.path.join(root, "dbOut", "obsout_da_aircraft.h5"), "w") as f:
            meta = f.create_group("MetaData")
            meta["latitude"], meta["longitude"], meta["pressure"] = lat, lon, pres
            qc = np.zeros(n_obs)
            qc[0], obs[0] = 12, 1.0e4                       # rejected outlier
            for group, value in ([("ObsValue", obs), ("ombg", obs - hofx[:-1].mean(axis=0)),
                                  ("EffectiveQC0", qc), ("ObsError", np.full(n_obs, self.error))]
                                 + [(f"hofx0_{i + 1}", hofx[i]) for i in range(self.n_member)]):
                f.create_group(group)["airTemperature"] = value

    def member(self, i):
        return os.path.join(self.root, "fc", f"mem{i:03d}", "mpasout.nc")

    def point(self, i, lat, lon, pres, hours):
        lon = lon - np.degrees(self.wind * hours * 3600.0 / 6371229.0)
        arg = self.k[:, 0] * lon[:, None] + self.k[:, 1] * lat[:, None] \
            + self.vert * np.log(pres / 1.0e5)[:, None] + self.phase
        return np.cos(arg) @ self.amp[i, :, 0] + np.sin(arg) @ self.amp[i, :, 1]

    def state(self, i, lat, lon, p, hours):
        return np.stack([self.point(i, lat, lon, np.full(len(lat), pk), hours) for pk in p], axis=1)

    def _write_mpas(self, path, anomaly):
        n = len(self.lat)
        with nc4.Dataset(path, "w") as ds:
            ds.createDimension("Time", None)
            ds.createDimension("nCells", n)
            ds.createDimension("nVertLevels", self.n_level)
            ds.createDimension("nVertLevelsP1", self.n_level + 1)
            for name, value in (("latCell", self.lat), ("lonCell", self.lon)):
                ds.createVariable(name, "f8", ("nCells",))[:] = np.radians(value)
            zgrid = ds.createVariable("zgrid", "f8", ("nCells", "nVertLevelsP1"))
            zgrid[:] = np.linspace(0, 12000.0, self.n_level + 1)
            ones = np.ones((1, n, self.n_level))
            for name, value in (("theta", 300.0 + anomaly[None]), ("qv", np.maximum(1e-4 * anomaly[None], 0.0)),
                                ("pressure", ones * self.p), ("uReconstructZonal", ones * self.wind),
                                ("uReconstructMeridional", ones * 0.0)):
                ds.createVariable(name, "f4", ("Time", "nCells", "nVertLevels"))[:] = value
            ds.createVariable("t2m", "f4", ("Time", "nCells"))[:] = 300.0 + anomaly[None, :, 0]

    def config(self, name, **kw):
        options = dict(
            forecast_file=os.path.join(self.root, "fc", "mem{:03d}", "mpasout.nc"),
            output_file=os.path.join(self.root, name, "mem{:03d}", "mpasout.nc"),
            grid_file=os.path.join(self.root, "truth.nc"), n_member=self.n_member,
            obs_files=[os.path.join(self.root, "dbOut", "obsout_da_{obs}.h5")], sensors=["aircraft"],
            horizontal_cutoff_km=900.0, vertical_cutoff_lnp=1.5, hours_after_obs=self.hours,
            advection_factor=1.0, n_processes=2, verbose=False, cell_block=350)
        options.update(kw)
        return PreemptConfig(**options)

    def read(self, name, var="theta"):
        out = []
        for i in range(1, self.n_member + 1):
            with nc4.Dataset(os.path.join(self.root, name, f"mem{i:03d}", "mpasout.nc")) as ds:
                out.append(np.asarray(ds[var][0], dtype=np.float64))
        return np.stack(out)

    def rmse(self, name, var="theta"):
        with nc4.Dataset(os.path.join(self.root, "truth.nc")) as ds:
            truth = np.asarray(ds[var][0], dtype=np.float64)
        return float(np.sqrt(np.mean((self.read(name, var).mean(axis=0) - truth) ** 2)))


class TestTwinExperiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.twin = Twin(cls.tmp.name)
        cls.fit = os.path.join(cls.tmp.name, "fit.csv")
        run_preempt(cls.twin.config("moving", obs_summary_file=cls.fit))
        run_preempt(cls.twin.config("fixed", advection_factor=0.0))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_improves_the_forecast(self):
        prior = self.twin.rmse("fc")
        self.assertLess(self.twin.rmse("moving"), 0.7 * prior)
        self.assertLess(self.twin.rmse("moving", "t2m"), 0.8 * self.twin.rmse("fc", "t2m"))
        # The observed air has moved 540 km: a fixed localization loses skill.
        self.assertLess(self.twin.rmse("moving"), 0.9 * self.twin.rmse("fixed"))

    def test_spread_shrinks_and_unrelated_fields_stay(self):
        before, after = self.twin.read("fc"), self.twin.read("moving")
        self.assertLess(after.std(axis=0).mean(), before.std(axis=0).mean())
        np.testing.assert_array_equal(self.twin.read("moving", "pressure"), self.twin.read("fc", "pressure"))
        self.assertGreaterEqual(self.twin.read("moving", "qv").min(), 0.0)

    def test_weight_interpolation_matches_every_cell(self):
        run_preempt(self.twin.config("exact", weight_spacing_km=0.0, weight_spacing_lnp=0.1))
        exact, coarse = self.twin.read("exact"), self.twin.read("moving")
        change = exact - self.twin.read("fc")
        self.assertLess(np.sqrt(np.mean((coarse - exact) ** 2)), 0.25 * np.sqrt(np.mean(change**2)))
        self.assertLess(self.twin.rmse("moving"), 1.1 * self.twin.rmse("exact"))

    def test_mean_update_and_control(self):
        control_out = os.path.join(self.tmp.name, "control", "mpasout.nc")
        run_preempt(self.twin.config("mean", update="mean", control_file=self.twin.member(1),
                                     control_output_file=control_out))
        prior, mean, full = (self.twin.read(x) for x in ("fc", "mean", "moving"))
        np.testing.assert_allclose(mean.mean(axis=0), full.mean(axis=0), atol=1e-3)
        np.testing.assert_allclose(mean.std(axis=0), prior.std(axis=0), atol=1e-3)
        with nc4.Dataset(control_out) as ds:
            np.testing.assert_allclose(ds["theta"][0], mean[0], atol=1e-3)

    def test_flow_localization_follows_the_wind(self):
        fit = os.path.join(self.tmp.name, "flow.csv")
        run_preempt(self.twin.config("flow", localization="flow", smoothing_km=150.0, advection_factor=0.0,
                                     obs_summary_file=fit))
        self.assertLess(self.twin.rmse("flow"), 0.7 * self.twin.rmse("fc"))
        self.assertLess(self.twin.read("flow").std(axis=0).mean(), self.twin.read("fc").std(axis=0).mean())
        with open(fit) as f:
            row, = csv.DictReader(f)
        self.assertLess(float(row["rms_after"]), 0.7 * float(row["rms_before"]))

    def test_influence_weakens_the_update(self):
        run_preempt(self.twin.config("weak", influence=0.1))
        prior, weak, full = (self.twin.read(x).mean(axis=0) for x in ("fc", "weak", "moving"))
        self.assertLess(np.abs(weak - prior).mean(), np.abs(full - prior).mean())

    def test_relaxation_to_the_original_forecast(self):
        run_preempt(self.twin.config("half", rtbf=0.5))
        prior, half, full = (self.twin.read(x) for x in ("fc", "half", "moving"))
        np.testing.assert_allclose(half - prior, 0.5 * (full - prior), atol=1e-3)

    def test_out_of_range_cells_are_untouched(self):
        run_preempt(self.twin.config("local", horizontal_cutoff_km=20.0, weight_spacing_km=0.0,
                                     advection_factor=0.0))
        unchanged = np.all(self.twin.read("local") == self.twin.read("fc"), axis=(0, 2))
        self.assertTrue(unchanged.any())
        self.assertFalse(unchanged.all())

    def test_no_localization(self):
        run_preempt(self.twin.config("global", horizontal_cutoff_km=0.0, vertical_cutoff_lnp=0.0))
        self.assertLess(self.twin.rmse("global"), self.twin.rmse("fc"))

    def test_observation_fit(self):
        with open(self.fit) as f:
            row, = csv.DictReader(f)
        self.assertEqual((row["observation"], row["count"]), ("aircraft:airTemperature", "399"))
        self.assertLess(float(row["rms_after"]), 0.7 * float(row["rms_before"]))
        self.assertLess(float(row["spread_after"]), float(row["spread_before"]))

    def test_output_is_verified_by_the_model_statistics(self):
        rms = {}
        for name in ("fc", "moving"):
            out = os.path.join(self.tmp.name, f"stat_{name}.nc")
            calculate_statistics(MPASConfig(
                forecast_file=os.path.join(self.tmp.name, name, "mem{:03d}", "mpasout.nc"),
                init_file=os.path.join(self.tmp.name, "truth.nc"), output_file=out,
                n_member=self.twin.n_member, variables=["T", "Qv", "T2"], regions={"Global": (-90, 90)},
                regional=True, n_processes=1, pres_levels=[850.0, 500.0], hgt_levels=[1000.0, 5000.0],
                verbose=False, overwrite=True))
            with nc4.Dataset(out) as ds:
                rms[name] = float(ds["T/0D/Global/rms"][...])
        self.assertLess(rms["moving"], 0.75 * rms["fc"])

    def test_existing_output_is_kept(self):
        with self.assertRaises(FileExistsError):
            run_preempt(self.twin.config("moving"))

    def test_missing_observations_raise(self):
        with self.assertRaises(RuntimeError):
            run_preempt(self.twin.config("none", sensors=["sondes"]))
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "none")))


class TestSyntheticCase(unittest.TestCase):
    """The documented test case runs and improves the forecast."""

    def test_quick_case(self):
        path = ROOT / "examples" / "preempt" / "synthetic_case.py"
        spec = importlib.util.spec_from_file_location("synthetic_case", path)
        case = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(case)
        with tempfile.TemporaryDirectory() as out:
            case.main(["--out", out, "--quick"])
            for figure in ("single_observation.png", "forecast_lead_0d/forecast_lead_rms.png",
                           "forecast_lead_diff_0d/forecast_lead_diff_rms.png"):
                self.assertTrue((Path(out) / "figures" / figure).is_file(), figure)

            def rms(name, lead):
                values = []
                for path in (Path(out) / name / "VerifyModel").glob(f"*/{lead}/*.nc"):
                    with nc4.Dataset(path) as ds:
                        values.append(float(ds["T/0D/Global/rms"][...]))
                self.assertEqual(len(values), 2)
                return np.sqrt(np.mean(np.square(values)))

            for name in case.EXPERIMENTS:
                for lead in ("f006", "f012"):
                    with self.subTest(experiment=name, lead=lead):
                        self.assertLess(rms(name, lead), 0.9 * rms("fc_original", lead))


class TestConfig(unittest.TestCase):
    def test_templates_load(self):
        for path in [ROOT / "configs" / "preempt_input.yaml", *(ROOT / "examples" / "preempt").glob("*.yaml")]:
            with self.subTest(config=path.name):
                text = path.read_text()
                # Placeholders that scripts/run_preempt_fcst.ksh fills in.
                for key, value in (("forecastFile", "fc/mem{:03d}.nc"), ("outputFile", "out/mem{:03d}.nc"),
                                   ("nMember", "30"), ("nProcesses", "4"), ("hoursAfterObs", "6")):
                    text = text.replace(key, value)
                with tempfile.TemporaryDirectory() as tmp:
                    filled = Path(tmp) / "input.yaml"
                    filled.write_text(text)
                    PreemptConfig.from_yaml(str(filled))

    def test_invalid_settings(self):
        for kw in ({"n_member": 1}, {"update": "both"}, {"rtpp": 2.0}, {"rtbf": -0.1}, {"influence": 0.0}, {"localization": "none"}, {"forecast_file": "a.nc"},
                   {"advection_factor": 0.5}, {"control_file": "a.nc"},
                   {"output_file": PreemptConfig.forecast_file},
                   {"sensors": {"sfc": {"cutoff": 100}}}):
            with self.subTest(**kw), self.assertRaises(ValueError):
                PreemptConfig(**kw).validate()


if __name__ == "__main__":
    unittest.main()


class TestFlowMemoryGuard(unittest.TestCase):
    def test_too_large_eigenproblem_stops_early(self):
        import logging
        from mpas_stat.preempt.driver import check_eigenproblem
        log = logging.getLogger("test")
        n_mod = 80 * 81 * 82 // 6                       # 80 members
        with self.assertRaises(MemoryError):
            check_eigenproblem(n_mod, 10**6, log, memory_bytes=128e9)
        check_eigenproblem(n_mod, 2000, log, memory_bytes=256e9)      # few observations: fine
        check_eigenproblem(30 * 31 * 32 // 6, 10**6, log, memory_bytes=256e9)
