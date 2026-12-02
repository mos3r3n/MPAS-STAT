"""Cloud verification of IR radiances (mpas_stat.obs.cloud) on a synthetic
ABI case whose clouds are known exactly."""
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import netCDF4 as nc4
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

CHANNELS = list(range(7, 17))


def write_abi_case(root, exp="exp", cycle="2024091306", app="da", n=4000, seed=5,
                   lead=None, model_skill=0.8, obs_seed=None):
    """obsout/geoval/ydiags files for abi_g16 under the usual layout.

    Observed cloud fraction CFy: 45 % clear (0), else U(0.3, 1). The model
    agrees on cloudy/clear with probability ``model_skill``. Cloud cools
    the scene by CF x U(5, 40) K, so O−B grows with the cloud impact.
    The observations (locations, cloud, BT) depend only on ``obs_seed``,
    so experiments written with the same obs_seed share them, as real
    experiments do; the model side depends on ``seed``.
    Returns the arrays the statistics should reproduce."""
    orng = np.random.default_rng(seed if obs_seed is None else obs_seed)
    rng = np.random.default_rng(seed + 10_000)
    cfy = np.where(orng.random(n) < 0.45, 0.0, orng.uniform(0.3, 1.0, n))
    agree = rng.random(n) < model_skill
    cfx_cloudy = np.where(agree, cfy > 0.2, ~(cfy > 0.2))
    cfx = np.where(cfx_cloudy, rng.uniform(0.3, 1.0, n), rng.uniform(0.0, 0.1, n))
    nlev = 20
    cf3d = np.zeros((n, nlev))
    cf3d[np.arange(n), rng.integers(0, nlev, n)] = cfx          # max over levels = cfx
    nch = len(CHANNELS)
    t_clr = 240.0 + 10.0 * orng.random((n, 1)) + np.arange(nch)[None] * 0.5
    depth_o = orng.uniform(5, 40, (n, 1))
    bt_obs = t_clr - cfy[:, None] * depth_o + 0.8 * orng.standard_normal((n, nch))
    lat, lon = orng.uniform(-50, 50, n), orng.uniform(-130, -30, n)
    qc = np.where(orng.random((n, nch)) < 0.05, 10, 0).astype("i4")
    clr_model = t_clr + 0.5 * rng.standard_normal((n, nch))
    depth_m = rng.uniform(5, 40, (n, 1))
    bt_bak = clr_model - cfx[:, None] * depth_m

    if lead is None:
        db = os.path.join(root, exp, "CyclingDA", cycle, "dbOut")
    else:
        db = os.path.join(root, exp, "HofX", cycle, f"f{lead:03d}", "dbOut")
    os.makedirs(db, exist_ok=True)
    bt = "brightnessTemperature"
    with h5py.File(os.path.join(db, f"obsout_{app}_abi_g16.h5"), "w") as f:
        f["Channel"] = np.array(CHANNELS, "i4")
        md = f.create_group("MetaData")
        md["latitude"] = lat
        md["longitude"] = lon
        md["cloudAmount"] = cfy
        f.create_group("ObsValue")[bt] = bt_obs
        if lead is None:
            f.create_group("ombg")[bt] = bt_obs - bt_bak
            f.create_group("oman")[bt] = 0.5 * (bt_obs - bt_bak)
            f.create_group("EffectiveQC2")[bt] = qc
        else:
            f.create_group("hofx")[bt] = bt_bak
        f.create_group("EffectiveQC0")[bt] = qc
        f.create_group("EffectiveError0")[bt] = np.full((n, nch), 2.0)
    with h5py.File(os.path.join(db, f"geoval_{app}_abi_g16.nc4"), "w") as g:
        g["cloud_area_fraction_in_atmosphere_layer"] = cf3d
    with h5py.File(os.path.join(db, f"ydiags_{app}_abi_g16.nc4"), "w") as g:
        for i, ch in enumerate(CHANNELS):
            g[f"brightness_temperature_assuming_clear_sky_{ch}"] = clr_model[:, i:i + 1]
    return {"cfy": cfy, "cfx": cfx, "bt_obs": bt_obs, "bt_bak": bt_bak, "clr": clr_model, "qc": qc}


class TestCloudFunctions(unittest.TestCase):
    def test_contingency_scores(self):
        from mpas_stat.obs.cloud import contingency_scores
        s = contingency_scores(50, 10, 20, 120)          # hits, false alarms, misses, negatives
        self.assertAlmostEqual(s["POD"], 50 / 70)
        self.assertAlmostEqual(s["FAR"], 10 / 60)
        self.assertAlmostEqual(s["FBIAS"], 60 / 70)
        self.assertAlmostEqual(s["CSI"], 50 / 80)
        chance = 60 * 70 / 200
        self.assertAlmostEqual(s["GSS"], (50 - chance) / (80 - chance))
        self.assertAlmostEqual(s["ACC"], 170 / 200)
        self.assertTrue(np.isnan(contingency_scores(0, 0, 0, 0)["POD"]))

    def test_sci_and_fallback(self):
        from mpas_stat.obs.cloud import symmetric_cloud_impact
        sci = symmetric_cloud_impact(np.array([250., 230.]), np.array([240., 240.]),
                                     np.array([260., np.nan]))
        self.assertEqual(sci.tolist(), [15.0, 5.0])     # (10 + 20)/2; BTclr -> BTbak

    def test_fit_ramp_recovers_known_ramp(self):
        from mpas_stat.obs.cloud import fit_ramp
        c = np.arange(1.0, 60.0, 2.0)
        s = np.interp(c, [9.0, 35.0], [1.5, 12.0])
        fit = fit_ramp(c, s, np.full(c.size, 500))
        self.assertAlmostEqual(fit["x0"], 9.0)
        self.assertAlmostEqual(fit["x1"], 35.0)
        self.assertAlmostEqual(fit["err0"], 1.5)
        self.assertAlmostEqual(fit["err1"], 12.0)
        self.assertIsNone(fit_ramp(c[:2], s[:2], [500, 500]))

    def test_pool_weights_by_count(self):
        from mpas_stat.obs.cloud import pool
        g = lambda n, m: {"edges": np.array([0., 2.]), "categories": ["all"],   # noqa: E731
                          "CategoryCount": np.array([n]), "CategoryMean": np.array([m]),
                          "CategoryMeanSquare": np.array([m * m]),
                          "CategoryObsMean": np.array([np.nan]), "CategoryHofXMean": np.array([np.nan]),
                          "SCICount": np.array([n]), "SCIMean": np.array([m]),
                          "SCIMeanSquare": np.array([m * m]), "SCIObsErrorMean": np.array([np.nan])}
        p = pool([g(30, 1.0), g(10, 5.0), None])
        self.assertEqual(p["CategoryCount"][0], 40)
        self.assertAlmostEqual(p["CategoryMean"][0], 2.0)
        self.assertTrue(np.isnan(p["CategoryObsMean"][0]))


class TestCloudVerification(unittest.TestCase):
    """End to end: statistics files, then the collectors."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def _config(self, extra=""):
        from mpas_stat.obs.common import load_config
        p = Path(self.tmp, "cfg.yaml")
        p.write_text(
            f"paths: {{da_dir: {self.tmp}, hofx_dir: {self.tmp}, diag_dir: {self.tmp}/diag, "
            f"graphic_dir: {self.tmp}/fig}}\n"
            "experiments: {names: [exp], types: [da], outerloop: [2], n_member: [1]}\n"
            "sensors: [abi_g16]\ndomains: {global: [null, null, null, null]}\n"
            "plot_settings: {apply_domains: [global], latlon_domain: global}\n"
            "time_settings: {start_time: '2024-09-13 06:00:00', end_time: '2024-09-13 06:00:00', interval: 6}\n"
            + extra)
        return load_config(str(p))

    def _run(self, extra=""):
        from mpas_stat.obs.process import process_experiment
        from mpas_stat.obs.writer import write_obs_diag_files
        truth = write_abi_case(self.tmp)
        config = self._config(extra)
        write_obs_diag_files(process_experiment(config, "abi_g16"), config, "abi_g16",
                             f"{self.tmp}/diag")
        self.config = config
        return truth, f"{self.tmp}/diag/exp/VerifyOBS/2024091306/obsstat_abi_g16.2024-09-13_06.00.00.nc"

    def test_categories_scores_and_sci(self):
        from mpas_stat.obs import cloud
        truth, path = self._run()
        ich = CHANNELS.index(13)
        g = cloud.read_group(path, "omb", "channel_13", "global")
        self.assertEqual(g["categories"], cloud.CATEGORIES)
        ok = truth["qc"][:, ich] == 0
        oc, mc = truth["cfy"] > 0.2, truth["cfx"] > 0.2
        counts = dict(zip(g["categories"], g["CategoryCount"]))
        self.assertEqual(counts["all"], ok.sum())
        self.assertEqual(counts["Ocloud_Mcloud"], (ok & oc & mc).sum())
        self.assertEqual(counts["Oclear_Mcloud"], (ok & ~oc & mc).sum())
        self.assertEqual(counts["Ocloud_Mclear"], (ok & oc & ~mc).sum())
        self.assertEqual(counts["Oclear_Mclear"], (ok & ~oc & ~mc).sum())
        d = (truth["bt_obs"] - truth["bt_bak"])[:, ich]
        m = ok & ~oc & ~mc
        i = cloud.CATEGORIES.index("Oclear_Mclear")
        self.assertAlmostEqual(g["CategoryMean"][i], d[m].mean(), places=6)
        self.assertAlmostEqual(g["CategoryObsMean"][i], truth["bt_obs"][m, ich].mean(), places=4)
        # clear-clear departures are much smaller than cloud mismatches
        bias, rms, std = cloud.moments_to_stats(g["CategoryCount"], g["CategoryMean"],
                                                g["CategoryMeanSquare"])
        self.assertLess(rms[i], 0.3 * rms[cloud.CATEGORIES.index("Ocloud_Mclear")])
        # SCI: every valid observation lands in one bin; STD grows with SCI
        self.assertEqual(g["SCICount"].sum(), ok.sum())
        _, _, sci_std = cloud.moments_to_stats(g["SCICount"], g["SCIMean"], g["SCIMeanSquare"])
        self.assertLess(sci_std[0], 0.25 * np.nanmax(sci_std))
        self.assertAlmostEqual(np.nanmax(g["SCIObsErrorMean"]), 2.0)
        s = cloud.scores_from_group(g)
        self.assertAlmostEqual(s["ACC"], ((oc == mc) & ok).sum() / ok.sum())
        # no cloud verification for O−A
        with nc4.Dataset(path) as ds:
            self.assertNotIn("cloud", ds["oma/channel_13"].groups)

    def test_situation_domains(self):
        """Every regular statistic also per cloud situation (extra domains
        global_OclrMclr, ...); the all-sky global statistics are unchanged."""
        from mpas_stat.obs.common import CLOUD_SITUATIONS, sensor_domains
        truth, path = self._run()
        self.assertEqual(list(sensor_domains(self.config, "abi_g16")),
                         ["global"] + [f"global_{s}" for s in CLOUD_SITUATIONS])
        ich = CHANNELS.index(13)
        ok = truth["qc"][:, ich] == 0
        oc, mc = truth["cfy"] > 0.2, truth["cfx"] > 0.2
        d = (truth["bt_obs"] - truth["bt_bak"])[:, ich]
        masks = {"OclrMclr": ~oc & ~mc, "OcldMclr": oc & ~mc,
                 "OclrMcld": ~oc & mc, "OcldMcld": oc & mc}
        with nc4.Dataset(path) as ds:
            g0 = ds["omb/channel_13/0D"]
            self.assertEqual(int(g0["global/Count"][...]), ok.sum())       # all-sky kept
            total = 0
            for sit, m in masks.items():
                g = g0[f"global_{sit}"]
                self.assertEqual(int(g["Count"][...]), (ok & m).sum(), sit)
                self.assertAlmostEqual(float(g["Bias"][...]), d[ok & m].mean(), places=3)
                total += int(g["Count"][...])
                # latitude profile per situation
                prof = ds[f"omb/channel_13/1D/lat_bin_profile_{sit}/Count"][:]
                self.assertEqual(int(np.nansum(prof)), (ok & m).sum())
            self.assertEqual(total, ok.sum())                              # a partition
            # O−A has the situations too (cloud of the background)
            self.assertGreater(int(ds["oma/channel_13/0D/global_OcldMcld/Count"][...]), 0)
            self.assertIn("lat_bin_profile", ds["omb/channel_13/1D"].groups)

    def test_situations_off(self):
        from mpas_stat.obs.common import sensor_domains
        _, path = self._run("cloud: {situations: false}\n")
        self.assertEqual(list(sensor_domains(self.config, "abi_g16")), ["global"])
        with nc4.Dataset(path) as ds:
            self.assertEqual(list(ds["omb/channel_13/0D"].groups), ["global"])

    def test_switch_off_and_legacy(self):
        _, path = self._run("statistics: {cloud_verification: false}\n")
        with nc4.Dataset(path) as ds:
            self.assertNotIn("cloud", ds["omb/channel_13"].groups)

    def test_reads_channel_coordinate(self):
        # ABI channels 7-16 are columns 0-9: channel 13 must read column 6
        truth, path = self._run()
        with nc4.Dataset(path) as ds:
            bias = float(ds["omb/channel_13/0D/global/Bias"][...])
        ok = truth["qc"][:, 6] == 0
        self.assertAlmostEqual(bias, (truth["bt_obs"] - truth["bt_bak"])[ok, 6].mean(), places=3)

    def test_threshold_setting(self):
        from mpas_stat.obs import cloud
        truth, path = self._run("cloud: {threshold: 0.5, sci_width: 5.0}\n")
        g = cloud.read_group(path, "omb", "channel_13", "global")
        ok = truth["qc"][:, CHANNELS.index(13)] == 0
        self.assertEqual(dict(zip(g["categories"], g["CategoryCount"]))["Ocloud"],
                         (ok & (truth["cfy"] > 0.5)).sum())
        self.assertEqual(g["edges"][1] - g["edges"][0], 5.0)


class TestCloudGraphics(unittest.TestCase):
    """Two experiments sharing observations (common sample), O−B and O−F,
    through figures and tables."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def _cfg(self, name, exps, types, extra=""):
        from mpas_stat.obs.common import load_config
        p = Path(self.tmp, name)
        p.write_text(
            f"paths: {{da_dir: {self.tmp}, hofx_dir: {self.tmp}, diag_dir: {self.tmp}/diag, "
            f"graphic_dir: {self.tmp}/fig}}\n"
            f"experiments: {{names: {exps}, types: {types}, outerloop: [2, 2], n_member: [1, 1]}}\n"
            "sensors: [abi_g16]\ndomains: {global: [null, null, null, null]}\n"
            "plot_settings: {apply_domains: [global], latlon_domain: global}\n"
            "time_settings: {start_time: '2024-09-13 00:00:00', end_time: '2024-09-13 06:00:00', interval: 6}\n"
            + extra)
        return load_config(str(p))

    def test_cycling_two_experiments(self):
        import csv
        from mpas_stat.obs import cloud
        from mpas_stat.obs.cloud_figures import collect, export_cloud_tables, generate_cloud_graphics
        from mpas_stat.obs.common import generate_cycles, resolve_time_settings
        from mpas_stat.obs.process import process_experiment
        from mpas_stat.obs.writer import write_obs_diag_files
        for i, cyc in enumerate(("2024091300", "2024091306")):
            for exp, skill, seed in (("ctl", 0.6, 1), ("tst", 0.9, 2)):
                write_abi_case(self.tmp, exp, cyc, n=3000, seed=10 * i + seed,
                               model_skill=skill, obs_seed=i)
        config = self._cfg("da.yaml", "[ctl, tst]", "[da, da]")
        write_obs_diag_files(process_experiment(config, "abi_g16"), config, "abi_g16",
                             f"{self.tmp}/diag")
        start, end, step = resolve_time_settings(config, "abi_g16")
        cycles = generate_cycles(start, end, step)
        acc = {}
        for exp in ("ctl", "tst"):
            data = collect(f"{self.tmp}/diag", exp, "abi_g16", cycles, "omb", "global")
            g = data["Channel 13"]
            # the common sample keeps the cloud fields; both cycles pooled
            self.assertGreater(g["CategoryCount"][0], 5000)
            acc[exp] = cloud.scores_from_group(g)["ACC"]
        self.assertAlmostEqual(acc["ctl"], 0.6, delta=0.03)
        self.assertAlmostEqual(acc["tst"], 0.9, delta=0.03)

        jobs = generate_cloud_graphics(config, "abi_g16", f"{self.tmp}/fig", f"{self.tmp}/diag")
        self.assertEqual(len(jobs), 3)
        for func, args, kwargs in jobs:
            func(*args, **kwargs)
        self.assertEqual(sorted(os.listdir(f"{self.tmp}/fig/cloud")),
                         ["cloud_categories_omb_global.png", "cloud_scores_omb_global.png",
                          "sci_omb_global.png"])
        files = export_cloud_tables(config, "abi_g16", f"{self.tmp}/diag", f"{self.tmp}/tables")
        names = sorted(os.path.basename(f) for f in files)
        self.assertEqual(names, ["cloud_abi_g16_2024091300-2024091306.csv",
                                 "sci_abi_g16_2024091300-2024091306.csv",
                                 "sci_ramp_abi_g16_2024091300-2024091306.yaml",
                                 "sci_ramp_abi_g16_2024091300-2024091306.yaml"])
        rows = list(csv.DictReader(open(next(f for f in files if "/cloud_" in f))))
        r = next(r for r in rows if r["experiment"] == "tst" and r["channel"] == "Channel 13"
                 and r["category"] == "all")
        self.assertAlmostEqual(float(r["ACC"]), acc["tst"], places=4)
        ramp = open(next(f for f in files if "tst" in f and f.endswith(".yaml"))).read()
        self.assertIn("ObsFunction/ObsErrorModelRamp", ramp)
        self.assertIn("ObsFunction/SymmCldImpactIR", ramp)

    def test_forecast_scores_by_lead(self):
        from mpas_stat.obs.cloud_figures import generate_cloud_graphics
        from mpas_stat.obs.process import process_forecast_experiment
        from mpas_stat.obs.writer import write_obs_forecast_diag_files
        for i, cyc in enumerate(("2024091300", "2024091306")):
            for lead in (6, 12):
                for exp, seed in (("fa", 1), ("fb", 2)):
                    write_abi_case(self.tmp, exp, cyc, app="hofx", n=1500, seed=100 * i + lead + seed,
                                   lead=lead, model_skill=0.9 - lead / 50, obs_seed=100 * i + lead)
        config = self._cfg("fc.yaml", "[fa, fb]", "[hofx_forecast, hofx_forecast]",
                           "forecast: {length: 12, interval: 6, start: 6}\n")
        write_obs_forecast_diag_files(process_forecast_experiment(config, "abi_g16"), config,
                                      "abi_g16", f"{self.tmp}/diag")
        jobs = generate_cloud_graphics(config, "abi_g16", f"{self.tmp}/fig", f"{self.tmp}/diag")
        funcs = sorted(j[0].__name__ for j in jobs)
        self.assertEqual(funcs, ["plot_cloud_categories_lead", "plot_cloud_scores", "plot_sci"])
        scores = next(j for j in jobs if j[0].__name__ == "plot_cloud_scores")[1][0]
        self.assertGreater(scores["fa"][6]["ACC"], scores["fa"][12]["ACC"])   # worse with lead
        for func, args, kwargs in jobs:
            func(*args, **kwargs)
        self.assertIn("cloud_scores_omf_global.png", os.listdir(f"{self.tmp}/fig/cloud"))


if __name__ == "__main__":
    unittest.main()
