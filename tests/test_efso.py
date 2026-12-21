"""Tests of EFSO (mpas_stat.efso) against exact identities.

* ``preemptive``: the impacts add up to the actual change of forecast error,
  and the mean forecast is that of mpas_stat.preempt.
* ``ensemble``: equals the formula of Kalnay et al. (2012) written with
  explicit matrices, and agrees with ``preemptive`` in the linear case.
"""
import csv
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from pathlib import Path

import h5py
import netCDF4 as nc4
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mpas_stat.efso.config import EfsoConfig  # noqa: E402
from mpas_stat.efso.driver import PointGrid, energy_coefficients, norm_weights, read_state, run_efso  # noqa: E402
from mpas_stat.preempt.config import PreemptConfig  # noqa: E402
from mpas_stat.preempt.driver import run_preempt  # noqa: E402

N_MEMBER, N_CELL, N_LEVEL, N_OBS = 10, 300, 6, 80


def _write_state(path, lat, lon, anomaly):
    """MPAS file with five fields built from ``anomaly`` (5, ncell, nlevel)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    p = np.geomspace(1000.0, 200.0, N_LEVEL)
    with nc4.Dataset(path, "w") as ds:
        for name, size in (("Time", None), ("nCells", N_CELL), ("nVertLevels", N_LEVEL)):
            ds.createDimension(name, size)
        for name, value in (("latCell", lat), ("lonCell", lon)):
            ds.createVariable(name, "f8", ("nCells",))[:] = np.radians(value)
        ds.createVariable("areaCell", "f8", ("nCells",))[:] = np.linspace(1.0, 2.0, N_CELL)
        for name, value in (("uReconstructZonal", 10 + anomaly[0]), ("uReconstructMeridional", anomaly[1]),
                            ("theta", 300 + anomaly[2]), ("qv", 0.01 + 3e-4 * anomaly[3]),
                            ("pressure", np.tile(p * 100.0, (N_CELL, 1)))):
            ds.createVariable(name, "f8", ("Time", "nCells", "nVertLevels"))[:] = value[None]
        ds.createVariable("surface_pressure", "f8", ("Time", "nCells"))[:] = (101000 + 100 * anomaly[4, :, 0])[None]


class EfsoCase(unittest.TestCase):
    """Random smooth members, truth and observations in files."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = cls.tmp.name
        rng = np.random.default_rng(11)
        cls.lat, cls.lon = rng.uniform(0, 12, N_CELL), rng.uniform(100, 115, N_CELL)
        modes = 12
        basis = np.stack([np.cos(a * cls.lat + b * cls.lon + c) for a, b, c in rng.uniform(-0.6, 0.6, (modes, 3)) * 2])
        mixing = rng.standard_normal((5, N_LEVEL, modes, modes)) / np.sqrt(modes)
        state = rng.standard_normal((N_MEMBER + 1, modes))
        cls.states = np.einsum("fzmn,kn,mc->kfcz", mixing, state, basis)
        for k in range(N_MEMBER):
            _write_state(cls.path("fb", k + 1), cls.lat, cls.lon, cls.states[k])
        _write_state(os.path.join(cls.root, "truth.nc"), cls.lat, cls.lon, cls.states[-1])

        operator = rng.standard_normal((N_OBS, modes)) / np.sqrt(modes)
        hofx = state @ operator.T
        cls.error = rng.uniform(0.4, 0.8, N_OBS)
        obs = hofx[-1] + cls.error * rng.standard_normal(N_OBS)
        cls.obs_lat, cls.obs_lon = rng.uniform(0, 12, N_OBS), rng.uniform(100, 115, N_OBS)
        cls.obs_p = rng.uniform(250, 950, N_OBS)
        cls.y, cls.d = (hofx[:-1] - hofx[:-1].mean(0)).T, obs - hofx[:-1].mean(0)
        cls.write_obs("bak", hofx[:-1], obs)
        # Analysis members in observation space, without localization.
        pa = np.linalg.inv((N_MEMBER - 1) * np.eye(N_MEMBER) + cls.y.T @ (cls.y / cls.error[:, None] ** 2))
        value, vector = np.linalg.eigh((N_MEMBER - 1) * pa)
        transform = (vector * np.sqrt(value)) @ vector.T + (pa @ cls.y.T @ (cls.d / cls.error**2))[:, None]
        cls.y_analysis = cls.y @ ((vector * np.sqrt(value)) @ vector.T)
        cls.write_obs("ana", (hofx[:-1].mean(0)[:, None] + cls.y @ transform).T, obs)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def path(cls, name, k):
        return os.path.join(cls.root, name, f"mem{k:03d}", "mpasout.nc")

    @classmethod
    def write_obs(cls, name, hofx, obs):
        with h5py.File(os.path.join(cls.root, f"{name}_aircraft.h5"), "w") as f:
            meta = f.create_group("MetaData")
            meta["latitude"], meta["longitude"], meta["pressure"] = cls.obs_lat, cls.obs_lon, cls.obs_p * 100
            for group, value in [("ObsValue", obs), ("ombg", obs - hofx.mean(0)), ("ObsError", cls.error),
                                 ("EffectiveQC0", np.zeros(N_OBS))] + [(f"hofx0_{k + 1}", hofx[k]) for k in range(N_MEMBER)]:
                f.create_group(group)["airTemperature"] = value

    def options(self, name, **kw):
        out = dict(method="preemptive", forecast_file=os.path.join(self.root, "fb", "mem{:03d}", "mpasout.nc"),
                   n_member=N_MEMBER, verification_file=os.path.join(self.root, "truth.nc"),
                   grid_file=os.path.join(self.root, "truth.nc"),
                   obs_files=[os.path.join(self.root, "bak_{obs}.h5")],
                   sensors={"aircraft": {"variables": ["airTemperature"]}},
                   horizontal_cutoff_km=900.0, vertical_cutoff_lnp=1.2, hours_after_obs=6.0,
                   output_file=os.path.join(self.root, f"{name}.nc"), n_processes=1, verbose=False, overwrite=True)
        out.update(kw)
        return out

    @classmethod
    def write_verifying(cls):
        """Verifying observations 6 h later: members' HofX from the background
        and from the (linear, not localized) analysis, with one observation
        rejected in each file and different orders."""
        if os.path.exists(os.path.join(cls.root, "vb_sondes.h5")):
            return
        rng = np.random.default_rng(21)
        n = cls.n_verifying = 50
        cls.v_error = rng.uniform(0.3, 1.0, n)
        hofx = rng.standard_normal((n, N_MEMBER)) + 280
        truth = hofx.mean(1) + rng.standard_normal(n)
        y = hofx - hofx.mean(1, keepdims=True)
        pa = np.linalg.inv((N_MEMBER - 1) * np.eye(N_MEMBER) + cls.y.T @ (cls.y / cls.error[:, None] ** 2))
        value, vector = np.linalg.eigh((N_MEMBER - 1) * pa)
        w = (vector * np.sqrt(value)) @ vector.T
        after = hofx.mean(1, keepdims=True) + y @ (w + (pa @ cls.y.T @ (cls.d / cls.error**2))[:, None])
        cls.v = dict(y=y @ w, d_b=truth - hofx.mean(1), d_a=truth - after.mean(1))
        lat, lon, p = rng.uniform(0, 12, n), rng.uniform(100, 115, n), rng.uniform(250, 950, n)
        order = rng.permutation(n)

        def write(name, members, rows, rejected, single=False):
            qc = np.zeros(n)
            qc[rejected] = 12
            with h5py.File(os.path.join(cls.root, f"{name}_sondes.h5"), "w") as f:
                f["ObsType"] = np.full(n, 120)
                for key, value in (("latitude", lat), ("longitude", lon), ("pressure", p * 100)):
                    f[f"MetaData/{key}"] = value[rows]
                groups = [("ObsValue", truth), ("ObsError", cls.v_error), ("EffectiveQC0", qc)]
                groups += [("hofx", members.mean(1))] if single else \
                    [("ombg", truth - members.mean(1))] + [(f"hofx0_{k + 1}", members[:, k]) for k in range(N_MEMBER)]
                for group, value in groups:
                    f[f"{group}/airTemperature"] = value[rows]

        write("vb", hofx, np.arange(n), [3])
        write("va", after, np.arange(n), [3])
        write("vmean", hofx, order, [7], single=True)

    def observation_options(self, **kw):
        self.write_verifying()
        out = dict(verify_against="observations", background_forecast=os.path.join(self.root, "truth.nc"),
                   verify_obs_files=[os.path.join(self.root, "vb_{obs}.h5")],
                   verify_sensors={"sondes": {"variables": ["airTemperature"]}})
        out.update(kw)
        return out

    def run_case(self, name, **kw):
        run_efso(EfsoConfig(**self.options(name, **kw)))
        with nc4.Dataset(os.path.join(self.root, f"{name}.nc")) as ds:
            return np.asarray(ds["impact"][:]), np.asarray(ds["actual_change"][:])

    def explicit(self, y_cov, e_a, e_b, pert):
        """d R^-1 Y X' C (e_a + e_b) / 2 for all fields (no localization)."""
        grid = (self.lat, self.lon, np.linspace(1.0, 2.0, N_CELL))
        w3, ws = norm_weights(grid, read_state(os.path.join(self.root, "truth.nc"))[2], EfsoConfig())
        c = 0.5 * energy_coefficients(1.0)
        energy = np.zeros((N_MEMBER, 3))
        for f, term in enumerate((0, 0, 1, 2)):
            energy[:, term] += np.einsum("kcz,cz->k", pert[0][:, f], c[f] * w3 * (e_a[0][f] + e_b[0][f]))
        energy[:, 1] += pert[1] @ (c[4] * ws * (e_a[1] + e_b[1]))
        return (self.d / self.error**2) * (y_cov @ energy).T


class TestEfso(EfsoCase):
    def test_gnssro_matches_the_same_data_as_aircraft(self):
        """GNSS-RO: the same data scaled to bending angles (in either file
        layout) give the same impacts, because EFSO does not depend on units."""
        scale, n = 1.0e-3, N_OBS
        hofx = (self.y + 0)                                              # perturbations (obs, N)
        mean = np.linspace(-1.0, 1.0, n) + 5.0
        members_t = (mean[:, None] + hofx)                                # (obs, N) "temperatures"
        obs = mean + self.d
        height = 1000.0 * (44.33 * (1.0 - (self.obs_p / 1013.25) ** 0.19026))   # standard atmosphere, m

        def write(path, value, members, percent):
            with h5py.File(path, "w") as f:
                f["MetaData/latitude"], f["MetaData/longitude"] = self.obs_lat, self.obs_lon
                f["MetaData/height"] = height
                for group, v in (("ObsValue", value), ("ObsError", self.error * scale),
                                 ("EffectiveQC0", np.zeros(n))):
                    f[f"{group}/bendingAngle"] = v
                if not percent:                                          # one file with ombg, one without
                    f["ombg/bendingAngle"] = value - members.mean(axis=1)
                for k in range(N_MEMBER):
                    h = members[:, k]
                    f[f"hofx0_{k + 1}/bendingAngle"] = 100.0 * (value - h) / value if percent else h

        with h5py.File(os.path.join(self.root, "rocheck_aircraft.h5"), "w") as f:
            f["MetaData/latitude"], f["MetaData/longitude"] = self.obs_lat, self.obs_lon
            f["MetaData/pressure"] = self.obs_p * 100
            for group, v in (("ObsValue", obs), ("ObsError", self.error), ("EffectiveQC0", np.zeros(n)),
                             ("ombg", obs - members_t.mean(axis=1))):
                f[f"{group}/airTemperature"] = v
            for k in range(N_MEMBER):
                f[f"hofx0_{k + 1}/airTemperature"] = members_t[:, k]
        for cutoff, rtol in ((0.0, 1e-6), (1.2, 2e-2)):      # with vertical localization: height vs pressure
            reference = self.run_case("ro_ref", obs_files=[os.path.join(self.root, "rocheck_{obs}.h5")],
                                      vertical_cutoff_lnp=cutoff)[0]
            self.assertGreater(np.abs(reference).max(), 0.0)
            for percent in (False, True):
                write(os.path.join(self.root, f"ro{int(percent)}_gnssrobndropp1d.h5"), obs * scale,
                      members_t * scale, percent)
                impact = self.run_case(f"ro{int(percent)}", vertical_cutoff_lnp=cutoff,
                                       obs_files=[os.path.join(self.root, f"ro{int(percent)}_{{obs}}.h5")],
                                       sensors={"gnssrobndropp1d": {"variables": ["bendingAngle"]}})[0]
                np.testing.assert_allclose(impact.sum(axis=0), reference.sum(axis=0), rtol=rtol,
                                           atol=rtol * np.abs(reference.sum(axis=0)).max())

    def test_impacts_add_up_to_the_error_change(self):
        for name, kw in (("local", {}), ("fixed", {"advection_factor": 0.0}),
                         ("wide", {"horizontal_cutoff_km": 0.0, "vertical_cutoff_lnp": 0.0}),
                         ("target", {"target_region": [2, 8, 103, 110], "target_top_hpa": 400.0})):
            with self.subTest(name):
                impact, actual = self.run_case(name, **kw)
                np.testing.assert_allclose(impact.sum(axis=1), actual, rtol=1e-5)
                self.assertGreater(np.abs(actual).min(), 1e-4)

    def test_mean_forecast_is_the_preemptive_forecast(self):
        # With the forecast written by mpas-stat-preempt as analysis_forecast,
        # the result must not change.
        opts = self.options("x")
        run_preempt(PreemptConfig(
            update="mean", advection_factor=0.75, output_file=os.path.join(self.root, "pre", "mem{:03d}", "mpasout.nc"),
            **{k: opts[k] for k in ("forecast_file", "grid_file", "n_member", "obs_files", "sensors", "verbose",
                                    "horizontal_cutoff_km", "vertical_cutoff_lnp", "hours_after_obs", "overwrite")}))
        direct, actual = self.run_case("direct")
        given, actual_given = self.run_case(
            "given", analysis_forecast=os.path.join(self.root, "pre", "mem{:03d}", "mpasout.nc"))
        np.testing.assert_allclose(actual_given, actual, rtol=2e-3)
        np.testing.assert_allclose(given, direct, atol=2e-3 * np.abs(direct).max())

    def test_ensemble_method_matches_the_explicit_formula(self):
        # Analysis forecast members: linear, without localization.
        opts = self.options("x")
        run_preempt(PreemptConfig(
            output_file=os.path.join(self.root, "fa", "mem{:03d}", "mpasout.nc"), horizontal_cutoff_km=0.0,
            vertical_cutoff_lnp=0.0, **{k: opts[k] for k in ("forecast_file", "grid_file", "n_member", "obs_files",
                                                             "sensors", "verbose", "overwrite")}))
        wide = dict(horizontal_cutoff_km=0.0, vertical_cutoff_lnp=0.0)
        impact, _ = self.run_case(
            "ens", method="ensemble", forecast_file=os.path.join(self.root, "fa", "mem{:03d}", "mpasout.nc"),
            background_forecast=os.path.join(self.root, "fb", "mem{:03d}", "mpasout.nc"),
            analysis_obs_files=[os.path.join(self.root, "ana_{obs}.h5")], **wide)
        states = {n: [read_state(self.path(n, k + 1)) for k in range(N_MEMBER)] for n in ("fa", "fb")}
        mean = {n: [np.mean([s[i] for s in v], axis=0) for i in (0, 1)] for n, v in states.items()}
        truth = read_state(os.path.join(self.root, "truth.nc"))
        error = {n: [m[i] - truth[i] for i in (0, 1)] for n, m in mean.items()}
        pert = [np.stack([s[i] for s in states["fa"]]) - mean["fa"][i] for i in (0, 1)]
        expected = self.explicit(self.y_analysis / (N_MEMBER - 1), error["fa"], error["fb"], pert)
        np.testing.assert_allclose(impact, expected, atol=1e-4 * np.abs(expected).max())
        # In the linear case both methods are the same.
        preemptive, _ = self.run_case("pre_wide", **wide)
        np.testing.assert_allclose(preemptive, impact, atol=2e-3 * np.abs(impact).max())

    def test_observations_impacts_add_up(self):
        for name, kw in (("obs", {}), ("obs_source", {"verify_weighting": "source"}),
                         ("obs_fixed", {"advection_factor": 0.0, "background_forecast": None})):
            with self.subTest(name):
                impact, actual = self.run_case(name, **self.observation_options(**kw))
                self.assertEqual(impact.shape, (1, N_OBS))
                np.testing.assert_allclose(impact.sum(), actual.sum(), rtol=1e-5)
                self.assertGreater(abs(actual.sum()), 1e-4)

    def test_observations_match_the_explicit_formula(self):
        # Hu et al. (2025), with the factor 1/2 and the mean over the
        # verifying observations, which passed QC in both files.
        wide = dict(horizontal_cutoff_km=0.0, vertical_cutoff_lnp=0.0)
        impact, actual = self.run_case("obs_ens", method="ensemble", **wide, **self.observation_options(
            verify_obs_files=[os.path.join(self.root, "va_{obs}.h5")],
            verify_background_files=[os.path.join(self.root, "vmean_{obs}.h5")],
            analysis_obs_files=[os.path.join(self.root, "ana_{obs}.h5")]))
        keep = np.setdiff1d(np.arange(self.n_verifying), [3, 7])
        v, r = {k: a[keep] for k, a in self.v.items()}, self.v_error[keep] ** 2
        energy = v["y"].T @ (-(v["d_a"] + v["d_b"]) / r) * 0.5 / len(keep)
        expected = (self.d / self.error**2) * (self.y_analysis @ energy) / (N_MEMBER - 1)
        np.testing.assert_allclose(impact[0], expected, atol=1e-5 * np.abs(expected).max())
        np.testing.assert_allclose(actual, 0.5 * np.mean((v["d_a"] ** 2 - v["d_b"] ** 2) / r), rtol=1e-5)
        np.testing.assert_allclose(impact.sum(), actual.sum(), rtol=1e-4)           # linear, so exact

    def test_analysis_files_may_be_in_another_order(self):
        paths = dict(method="ensemble", background_forecast=os.path.join(self.root, "truth.nc"))
        first, _ = self.run_case("order_a", analysis_obs_files=[os.path.join(self.root, "ana_{obs}.h5")], **paths)
        rows = np.random.default_rng(2).permutation(N_OBS)
        with h5py.File(os.path.join(self.root, "ana_aircraft.h5")) as src, \
                h5py.File(os.path.join(self.root, "shuffled_aircraft.h5"), "w") as dst:
            for group in src:
                for name in src[group]:
                    dst[f"{group}/{name}"] = src[f"{group}/{name}"][:][rows]
        second, _ = self.run_case("order_b", analysis_obs_files=[os.path.join(self.root, "shuffled_{obs}.h5")], **paths)
        np.testing.assert_allclose(second, first, atol=1e-12)

    def test_parallel_runs_agree(self):
        serial, _ = self.run_case("serial")
        pooled, _ = self.run_case("pooled", n_processes=3)
        np.testing.assert_allclose(pooled, serial, atol=1e-10 * np.abs(serial).max())
        if not shutil.which("mpiexec"):
            self.skipTest("no mpiexec")
        if importlib.util.find_spec("mpi4py") is None:
            self.skipTest("no mpi4py")
        path = os.path.join(self.root, "mpi.yaml")
        Path(path).write_text(yaml.safe_dump(self.options("mpi")))
        run = subprocess.run(["mpiexec", "-n", "3", sys.executable, "-m", "mpas_stat.cli.efso", path],
                             env=dict(os.environ, PYTHONPATH=str(ROOT / "src")), capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr[-2000:])
        with nc4.Dataset(os.path.join(self.root, "mpi.nc")) as ds:
            np.testing.assert_allclose(ds["impact"][:], serial, atol=1e-10 * np.abs(serial).max())

    def test_summary(self):
        path = os.path.join(self.root, "summary.csv")
        impact, _ = self.run_case("summary", summary_file=path)
        with open(path) as f:
            row, = csv.DictReader(f)
        self.assertEqual((row["observation"], int(row["count"])), ("aircraft:airTemperature", N_OBS))
        self.assertAlmostEqual(float(row["total"]), impact.sum(), places=3)

    def test_radiances_take_the_weighting_function_peak(self):
        with h5py.File(os.path.join(self.root, "bak_amsua_n19.h5"), "w") as f:
            f.create_group("MetaData")["latitude"] = self.obs_lat
            f["MetaData"]["longitude"] = self.obs_lon
            for group, value in [("ombg", self.d), ("ObsError", self.error), ("EffectiveQC0", np.zeros(N_OBS))] \
                    + [(f"hofx0_{k + 1}", 250 + self.y[:, k]) for k in range(N_MEMBER)]:
                f.create_group(group)["brightnessTemperature"] = np.tile(value[:, None], (1, 9))
        with h5py.File(os.path.join(self.root, "ydiag_amsua_n19.nc4"), "w") as f:
            f["pressure_level_at_peak_of_weightingfunction_5"] = np.full((N_OBS, 1), 1.0)
        self.run_case("rad", sensors={"amsua_n19": {"variables": [5]}},
                      ydiag_files=[os.path.join(self.root, "ydiag_{obs}.nc4")])
        # UFO's peak layer 1 (the top) lies between the two top levels
        top = np.sqrt(np.geomspace(1000.0, 200.0, N_LEVEL)[-1] * np.geomspace(1000.0, 200.0, N_LEVEL)[-2])
        with nc4.Dataset(os.path.join(self.root, "rad.nc")) as ds:
            np.testing.assert_allclose(ds["pressure"][:], top, rtol=1e-4)
        # MPAS-JEDI ydiags layout: the ObsDiag group
        with h5py.File(os.path.join(self.root, "ydiag_amsua_n19.nc4"), "w") as f:
            f["ObsDiag/pressure_level_at_peak_of_weightingfunction_5"] = np.full((N_OBS, 1), 1.0)
        self.run_case("rad_group", sensors={"amsua_n19": {"variables": [5]}},
                      ydiag_files=[os.path.join(self.root, "ydiag_{obs}.nc4")])
        with nc4.Dataset(os.path.join(self.root, "rad_group.nc")) as ds:
            np.testing.assert_allclose(ds["pressure"][:], top, rtol=1e-4)
        # no peak level for this channel: a warning, not a crash
        with h5py.File(os.path.join(self.root, "ydiag_amsua_n19.nc4"), "w") as f:
            f["ObsDiag/pressure_level_at_peak_of_weightingfunction_6"] = np.full((N_OBS, 1), 1.0)
        self.run_case("rad_none", sensors={"amsua_n19": {"variables": [5]}},
                      ydiag_files=[os.path.join(self.root, "ydiag_{obs}.nc4")])
        with nc4.Dataset(os.path.join(self.root, "rad_none.nc")) as ds:
            self.assertTrue(np.all(np.isnan(np.asarray(ds["pressure"][:], dtype=float))))

    def write_surface(self, name, variable, members, obs, error, meta, skip=()):
        """obsout file of ``sfc`` stations at the first cells."""
        n = len(obs)
        groups = {"ObsValue": obs, "ombg": obs - members.mean(0), "ObsError": np.full(n, error),
                  "EffectiveQC0": np.zeros(n), **{f"hofx0_{k + 1}": members[k] for k in range(N_MEMBER)}}
        with h5py.File(os.path.join(self.root, f"{name}_sfc.h5"), "w") as f:
            for key, value in dict(meta, latitude=self.lat[:n], longitude=self.lon[:n]).items():
                f[f"MetaData/{key}"] = value
            for group, value in groups.items():
                if group not in skip:
                    f[f"{group}/{variable}"] = value

    def test_surface_pressure_observations(self):
        # Station pressure (Pa) with each way to give the level. Only the
        # surface pressure is wrong, so all of the impact is in that term.
        n, fill = 40, -3.3687953e38
        ps = 101000 + 100 * self.states[:, 4, :n, 0]
        for k in range(N_MEMBER + 1):
            states = np.zeros_like(self.states[0])
            states[4] = self.states[k, 4]
            _write_state(self.path("ps", k + 1), self.lat, self.lon, states)
        files = dict(forecast_file=os.path.join(self.root, "ps", "mem{:03d}", "mpasout.nc"),
                     verification_file=self.path("ps", N_MEMBER + 1), obs_files=[os.path.join(self.root, "ps_{obs}.h5")],
                     sensors={"sfc": {"variables": ["stationPressure"]}})
        low = np.full(n, 20.0)
        for meta in ({"pressure": ps[-1]}, {"height": low}, {"stationElevation": low},
                     {"pressure": np.full(n, fill), "height": np.full(n, fill), "stationElevation": low}):
            with self.subTest(meta=list(meta)):
                self.write_surface("ps", "stationPressure", ps[:-1], ps[-1], 50.0, meta)
                impact, actual = self.run_case("ps", **files)
                np.testing.assert_allclose(impact.sum(axis=1), actual, rtol=1e-5, atol=1e-12)
                self.assertLess(actual[1], -1e-3)
                self.assertEqual(impact.shape[1], n)

    def test_analysis_file_needs_only_the_members(self):
        q = 0.01 + 3e-4 * self.states[:, 3, :40, 0]
        meta = {"pressure": np.full(40, 1e5)}
        self.write_surface("qb", "specificHumidity", q[:-1], q[-1], 2e-4, meta)
        options = dict(method="ensemble", background_forecast=os.path.join(self.root, "truth.nc"),
                       obs_files=[os.path.join(self.root, "qb_{obs}.h5")],
                       analysis_obs_files=[os.path.join(self.root, "qa_{obs}.h5")],
                       sensors={"sfc": {"variables": ["specificHumidity"]}})
        results = []
        for skip in ((), ("ombg", "ObsValue")):
            self.write_surface("qa", "specificHumidity", q[:-1], q[-1], 2e-4, meta, skip)
            results.append(self.run_case("q", **options)[0])
        self.assertGreater(np.abs(results[0]).max(), 0)
        np.testing.assert_array_equal(*results)

    def test_radiance_peak_layer_to_model_levels(self):
        """UFO's peak index k (1 = top) lies between MPAS levels n-k and n-k-1."""
        from mpas_stat.efso.driver import locate_radiances
        from mpas_stat.preempt.weights import unit_vectors
        n = 10
        lnp = np.log(np.tile(np.geomspace(1000.0, 10.0, n), (3, 1)))      # MPAS order: surface first
        obs = SimpleNamespace(peak_level=np.array([1.0, 4.0, 9.0, np.nan]), lat=np.zeros(4), lon=np.zeros(4),
                              lnp=np.full(4, -1.0))
        locate_radiances(obs, unit_vectors(np.array([0.0, 30.0, 60.0]), np.zeros(3)), lnp)
        expected = [0.5 * (lnp[0, n - k] + lnp[0, n - k - 1]) for k in (1, 4, 9)]
        np.testing.assert_allclose(obs.lnp[:3], expected)
        self.assertEqual(obs.lnp[3], -1.0)

    def test_transpose(self):
        rng = np.random.default_rng(0)
        lnp = np.log(np.tile(np.geomspace(1000.0, 200.0, N_LEVEL), (N_CELL, 1)))
        grid = PointGrid(np.linspace(0, 12, 20), np.linspace(100, 115, 20), np.linspace(5.5, 6.8, 7), 900.0,
                         self.lat, self.lon, lnp)
        a, b = rng.standard_normal((20, 7)), rng.standard_normal((N_CELL, N_LEVEL))
        self.assertAlmostEqual(np.sum(grid.to_cells(a) * b), np.sum(a * grid.gather(b)), places=5)


class TestEfsoTestCase(unittest.TestCase):
    """The documented test case: EFSO and data denial agree on the order."""

    def test_quick_case(self):
        path = ROOT / "examples" / "efso" / "synthetic_case.py"
        spec = importlib.util.spec_from_file_location("efso_synthetic_case", path)
        case = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(case)
        with tempfile.TemporaryDirectory() as out:
            denial = case.main(["--out", out, "--quick"])
            for figure in ("efso_summary.png", "efso_map.png", "efso_denial.png", "efso_verification.png"):
                self.assertTrue((Path(out) / "figures" / figure).is_file(), figure)
            for term in ("KE", "PE", "ME", "Total"):
                figure = Path(out) / "figures" / "maps" / f"efso_map_sondes_{term}.png"
                self.assertTrue(figure.is_file(), figure)
            totals = {name: 0.0 for name in denial}
            for path in (Path(out) / "exp" / "EFSO").glob("*/*.nc"):
                with nc4.Dataset(path) as ds:
                    impact = np.asarray(ds["impact"][:]).sum(axis=0)
                    for i, name in enumerate(ds["source_name"][:]):
                        totals[name.split(":")[0]] += impact[np.asarray(ds["source"][:]) == i].sum()
        self.assertLess(totals["aircraft"], 0.0)
        self.assertLess(totals["sondes"], 0.0)
        self.assertEqual(max(totals, key=totals.get), "sfc")        # the biased sensor
        self.assertGreater(sum(denial["sfc"]), 0.0)


class TestEfsoConfig(unittest.TestCase):
    def test_templates_load(self):
        text = (ROOT / "configs" / "efso_input.yaml").read_text()
        for key, value in (("forecastFile", "fc/mem{:03d}.nc"), ("nMember", "30"), ("nProcesses", "4"),
                           ("hoursAfterObs", "6")):
            text = text.replace(key, value)
        EfsoConfig(**yaml.safe_load(text)).validate()
        for path in (ROOT / "examples" / "efso").glob("*.yaml"):
            EfsoConfig.from_yaml(str(path))

    def test_invalid_settings(self):
        good = dict(method="preemptive")
        EfsoConfig(**good).validate()
        for kw in ({"method": "adjoint"}, {"method": "ensemble"}, {"n_member": 1}, {"forecast_file": "a.nc"},
                   {"ydiag_files": ["a", "b"]}, {"hours_after_obs": None}, {"target_region": [0, 1]},
                   {"sensors": {"sfc": {"cutoff": 1}}}, {"verify_against": "radar"},
                   {"verify_against": "observations"},
                   {"verify_against": "observations", "verify_obs_files": ["a"]},
                   {"method": "ensemble", "analysis_obs_files": EfsoConfig().obs_files,
                    "background_forecast": EfsoConfig().forecast_file}):
            with self.subTest(**kw), self.assertRaises(ValueError):
                EfsoConfig(**{**good, **kw}).validate()


if __name__ == "__main__":
    unittest.main()


class TestEfsoPlatformMaps(unittest.TestCase):
    """One figure per platform and term; empty variables get no panel."""

    def test_panels(self):
        from mpas_stat.efso.plot import plot_platform_maps
        rng = np.random.default_rng(3)
        names = np.array(["amsua_n19:5"] * 50 + ["amsua_n19:9"] * 50 + ["sondes:windEastward"] * 50
                         + ["sondes:specificHumidity"] * 50)
        impact = rng.standard_normal((3, names.size))
        impact[:, 50:100] = np.nan                                     # channel 9 invalid
        impact[2, 100:150] = 0.0                                       # no ME from winds
        cycles = [(names, rng.uniform(-60, 60, names.size), rng.uniform(0, 360, names.size), impact,
                   ["KE", "PE", "ME"])]
        with tempfile.TemporaryDirectory() as out:
            drawn = plot_platform_maps(cycles, {"paths": {"out_dir": out}, "map_bin_width": 10.0})
            self.assertEqual(len(list((Path(out) / "maps").glob("*.png"))), 8)
        self.assertEqual(drawn[("amsua_n19", "Total")], ["Channel 5"])
        self.assertEqual(drawn[("sondes", "KE")], ["windEastward", "specificHumidity", "Sum of all variables"])
        self.assertEqual(drawn[("sondes", "ME")], ["specificHumidity"])
