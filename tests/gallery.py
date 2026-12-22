"""Build every figure of the documentation gallery from synthetic data.

The gallery images are not kept in the repository. They are drawn by the
real pipelines -- model-space statistics and graphics, observation-space
O−B/O−A and O−F statistics and graphics -- from the synthetic inputs of
``tests/synthetic.py``, and copied to ``docs/gallery/`` (git-ignored):

* by the test suite (``tests/test_gallery.py``, about three minutes);
* by the documentation build, when an image is missing (``docs/conf.py``);
* by hand, optionally at full size for smoother figures::

      python tests/gallery.py /tmp/gallery --update-docs [--full]

``GALLERY`` maps each image in ``docs/gallery`` to the figure it comes
from; a new gallery image needs an entry here.
"""
import argparse
import contextlib
import io
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

os.environ.setdefault("MPLBACKEND", "Agg")

import synthetic  # noqa: E402

DOCS_GALLERY = os.path.join(HERE, "..", "docs", "gallery")

# gallery image -> (pipeline, path under that pipeline's figure directory)
GALLERY = {
    "obs_time_series": ("obs", "sondes/time_series_0d/time_series_RMS_global.png"),
    "obs_profile": ("obs", "sondes/profiles_1d/profile_vert_pres_profile_global_RMS.png"),
    "obs_radiance_ts": ("obs", "amsua_n18/time_series_0d/time_series_RMS_global.png"),
    "obs_profile_diff": ("obs", "sondes/omb/profile_diff_1d/profile_vert_pres_profile_global_RMS.png"),
    "obs_lat_lon": ("obs", "sondes/omb/lat_lon_2d/lat_lon_RMS.png"),
    "obs_lat_vert": ("obs", "sondes/omb/lat_vert_2d/cross_section_latitude_lat_vert_RMS.png"),
    "obs_time_level": ("obs", "sondes/omb/time_level_2d/"
                              "cross_section_time_vert_pres_profile_global_RMS.png"),
    "obs_scorecard": ("obs", "scorecard/scorecard_omb_test_vs_control.png"),
    "obs_error_consistency": ("obs", "sondes/error_consistency_1d/"
                                     "error_consistency_vert_pres_profile_global.png"),
    "obs_normdep_hist": ("obs", "sondes/normalized_departure/normdep_histogram_global.png"),
    "obs_normdep_profile": ("obs", "sondes/normalized_departure/normdep_vert_pres_profile_global.png"),
    "obs_channel_corr": ("obs", "amsua_n18/channel_correlation/channel_correlation_global.png"),
    "obs_rank_histogram": ("obs", "sondes/rank_histogram/rank_histogram_global.png"),
    "obs_spread_skill": ("obs", "sondes/spread_skill/spread_skill_global.png"),
    "obs_omf_lead": ("omf", "sondes/forecast_lead_0d/forecast_lead_RMS_global.png"),
    "obs_omf_lead_level": ("omf", "sondes/forecast_time_level_2d/"
                                  "forecast_cross_section_lead_vert_pres_profile_global_RMS.png"),
    "model_time_series": ("model", "time_series_0d/time_series_rms.png"),
    "model_profile": ("model", "profiles_1d/profile_vert_pres_profile_rms.png"),
    "model_profile_reduction": ("model", "profile_reduction_1d/profile_vert_pres_profile_rms.png"),
    "model_lat_lon": ("model", "lat_lon_2d/lat_lon_pressure500_rms.png"),
    "model_forecast_lead": ("model", "forecast_lead_0d/forecast_lead_rms.png"),
    "model_forecast_lead_diff": ("model", "forecast_lead_diff_0d/forecast_lead_diff_rms.png"),
    "model_forecast_scorecard": ("model", "forecast_scorecard/forecast_scorecard_rms.png"),
}

# Data sizes. SMALL (the default, used by the test and the docs build) runs
# in about two minutes; FULL gives smoother figures and a four-domain
# scorecard. Aircraft are verified only in FULL: no gallery figure uses them.
FULL = {"obs_cycles": 12, "obs_scale": 1.0, "omf_inits": 6, "omf_scale": 0.6,
        "model_cycles": 5, "model_cells": 400,
        "domains": ["global", "NXTro", "Tro", "SXTro"],
        "sensors": ["sondes", "aircraft", "amsua_n18"]}
SMALL = {"obs_cycles": 6, "obs_scale": 0.15, "omf_inits": 3, "omf_scale": 0.1,
         "model_cycles": 3, "model_cells": 150, "domains": ["global"],
         "sensors": ["sondes", "amsua_n18"]}

DOMAINS = {"global": "[null, null, null, null]", "NXTro": "[30.0, 90.0, -180.0, 180.0]",
           "Tro": "[-23.5, 23.5, -180.0, 180.0]", "SXTro": "[-90.0, -30.0, -180.0, 180.0]"}


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    return path


def _quiet(func, *args, verbose=False):
    """Run ``func`` with its (copious) progress output captured."""
    if verbose:
        return func(*args)
    with contextlib.redirect_stdout(io.StringIO()):
        return func(*args)


def _domains_yaml(names):
    return "{" + ", ".join(f"{n}: {DOMAINS[n]}" for n in names) + "}"


def build_model(work, size, verbose=False):
    """Model-space statistics and figures; returns the figure directory."""
    from mpas_stat.graphics.driver import run_graphics
    from mpas_stat.model.config import MPASConfig
    from mpas_stat.model.driver import calculate_statistics
    import yaml

    runs = synthetic.write_mpas(os.path.join(work, "model_in"), n_cycles=size["model_cycles"],
                                n_cells=size["model_cells"])
    stat_cfg = _write(os.path.join(work, "model_input.yaml"), """\
variables: [U, V, T, Qv, RH, U10, V10, T2, Q2, Ps]
lat_bin_width: 4.0
lon_bin_width: 4.0
level_bin_size: 4
pres_levels: [1000.0, 850.0, 700.0, 500.0, 300.0, 200.0, 100.0]
hgt_levels: [500.0, 1000.0, 3000.0, 5000.0, 10000.0]
regions: {Global: [-90.0, 90.0], South: [20.0, 30.0]}
regional: true
n_processes: 1
verbose: false
overwrite: true
""")
    stats_dir = os.path.join(work, "model_stats")
    for exp, cyc, lead, init, fcst in runs:
        cfg = MPASConfig.from_yaml(stat_cfg)
        sub = os.path.join(stats_dir, exp, "VerifyModel", cyc, *(() if lead is None else (f"f{lead:03d}",)))
        os.makedirs(sub, exist_ok=True)
        cfg.init_file, cfg.forecast_file, cfg.n_member = init, fcst, 1
        cfg.output_file = os.path.join(sub, "mpasstat." + os.path.basename(init)[5:])
        _quiet(calculate_statistics, cfg, verbose=verbose)

    fig_dir = os.path.join(work, "model_fig")
    last = synthetic.cycles(size["model_cycles"])[-1].strftime("%Y%m%d%H")
    graphic = yaml.safe_load(f"""\
paths: {{base_dir: {stats_dir}, out_dir: {fig_dir}}}
figure_format: png
n_workers: 1
experiments: {{names: [exp_control, exp_test], labels: [Control, Test]}}
time: {{start: 2024091300, end: {last}, interval_hours: 6}}
variables: [U, V, T, Qv]
statistics: [rms]
region: Global
plot_types: [time_series_0d, profiles_1d, profile_diff_1d, lat_lon_slice_2d,
             forecast_lead_0d, forecast_lead_diff_0d, forecast_scorecard]
forecast: {{length: 12, interval: 6}}
scorecard:
  profile_key: vert_pres_profile
  rows:
    - {{variable: U, levels: [200, 500, 850]}}
    - {{variable: V, levels: [200, 500, 850]}}
    - {{variable: T, levels: [200, 500, 850]}}
    - {{variable: Qv, levels: [500, 850]}}
    - {{variable: Ps}}
level_slices:
  - {{name: pressure_slices, vertical_type: pressure, levels: [500]}}
""")
    _quiet(run_graphics, graphic, verbose=verbose)
    return fig_dir


def build_obs(work, size, verbose=False):
    """Observation-space O−B/O−A statistics and figures; returns the figure directory."""
    from mpas_stat.obs.diag import main as obs_stats
    from mpas_stat.obs.plot import main as obs_plot

    data = os.path.join(work, "obs_in")
    times = synthetic.write_obs_da(data, n_cycles=size["obs_cycles"], scale=size["obs_scale"])
    fig_dir = os.path.join(work, "obs_fig")
    doms = size["domains"]
    cfg = _write(os.path.join(work, "obs_da.yaml"), f"""\
paths: {{da_dir: {data}, hofx_dir: {data}, diag_dir: {work}/obs_diag, graphic_dir: {fig_dir}}}
experiments: {{names: [control, test], labels: [Control, Test], types: [da, da],
              outerloop: [2, 2], n_member: [1, 10]}}
sensors: [{", ".join(size["sensors"])}]
domains: {_domains_yaml(doms)}
plot_settings:
  apply_domains: [{", ".join(doms)}]
  figure_format: png
  latlon_domain: global
  comparison_relative_reduction_statistics: [RMS, STD]
  generate_lat_lon_2d: true
  generate_time_level_2d: true
  generate_lat_vert_2d: true
  scorecard: {{statistics: [RMS], min_cycles: 3}}
time_settings: {{start_time: "{times[0]:%Y-%m-%d %H:%M:%S}", end_time: "{times[-1]:%Y-%m-%d %H:%M:%S}", interval: 6}}
statistics: {{method: weighted}}
n_workers: {min(3, os.cpu_count() or 1)}
""")
    _quiet(obs_stats, cfg, verbose=verbose)
    _quiet(obs_plot, cfg, verbose=verbose)
    return fig_dir


def build_omf(work, size, verbose=False):
    """Observation-space O−F statistics and figures; returns the figure directory."""
    from mpas_stat.obs.diag import main as obs_stats
    from mpas_stat.obs.plot import main as obs_plot

    data = os.path.join(work, "omf_in")
    inits = synthetic.write_obs_forecast(data, n_cycles=size["omf_inits"], scale=size["omf_scale"])
    fig_dir = os.path.join(work, "omf_fig")
    cfg = _write(os.path.join(work, "obs_omf.yaml"), f"""\
paths: {{da_dir: {data}, hofx_dir: {data}, diag_dir: {work}/omf_diag, graphic_dir: {fig_dir}}}
experiments: {{names: [control, test], labels: [Control, Test],
              types: [hofx_forecast, hofx_forecast], outerloop: [0, 0], n_member: [1, 1]}}
sensors: [sondes]
domains: {{global: {DOMAINS["global"]}}}
plot_settings:
  apply_domains: [global]
  figure_format: png
  latlon_domain: global
  generate_time_level_2d: true
  generate_lat_vert_2d: false
  generate_lat_lon_2d: false
  scorecard: false
time_settings: {{start_time: "{inits[0]:%Y-%m-%d %H:%M:%S}", end_time: "{inits[-1]:%Y-%m-%d %H:%M:%S}", interval: 12}}
forecast: {{length: 48, interval: 12, start: 12}}
statistics: {{method: weighted}}
n_workers: 1
""")
    _quiet(obs_stats, cfg, verbose=verbose)
    _quiet(obs_plot, cfg, verbose=verbose)
    return fig_dir


def build_gallery(work, full=False, verbose=False):
    """Run all three pipelines under ``work``; returns {gallery name: figure path}
    for every entry of GALLERY (paths may not exist if a figure failed)."""
    size = FULL if full else SMALL
    roots = {"model": build_model(work, size, verbose),
             "obs": build_obs(work, size, verbose),
             "omf": build_omf(work, size, verbose)}
    return {name: os.path.join(roots[kind], rel) for name, (kind, rel) in GALLERY.items()}


def update_docs(figures, dest=DOCS_GALLERY, width=1000, max_height=1300):
    """Downscale each figure into ``dest/<name>.png`` (256-colour PNG)."""
    from PIL import Image
    os.makedirs(dest, exist_ok=True)
    for name, src in figures.items():
        im = Image.open(src).convert("RGB")
        w, h = width, round(im.height * width / im.width)
        if h > max_height:
            h, w = max_height, round(im.width * max_height / im.height)
        im = im.resize((w, h), Image.LANCZOS)
        im.quantize(colors=256, method=Image.MEDIANCUT, dither=Image.NONE).save(
            os.path.join(dest, f"{name}.png"), optimize=True)


def main(argv=None):
    """Command line: build the gallery into WORK, optionally refresh docs/gallery."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("work", help="working directory (data, statistics and figures)")
    ap.add_argument("--full", action="store_true", help="full-size data, as used for docs/gallery")
    ap.add_argument("--update-docs", action="store_true", help="copy the figures into docs/gallery")
    ap.add_argument("--verbose", action="store_true", help="show the pipelines' output")
    args = ap.parse_args(argv)
    if os.path.exists(args.work):
        shutil.rmtree(args.work)
    figures = build_gallery(args.work, full=args.full, verbose=args.verbose)
    missing = [n for n, p in figures.items() if not os.path.exists(p)]
    for name, path in figures.items():
        print(f"{'MISSING ' if name in missing else ''}{name}: {path}")
    if missing:
        return 1
    if args.update_docs:
        update_docs(figures)
        print(f"Updated {len(figures)} images in {os.path.abspath(DOCS_GALLERY)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
