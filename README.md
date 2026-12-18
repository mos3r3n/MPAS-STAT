# MPAS-STAT

[![tests](https://github.com/mos3r3n/MPAS-STAT/actions/workflows/tests.yml/badge.svg)](https://github.com/mos3r3n/MPAS-STAT/actions/workflows/tests.yml)

Verification toolkit for regional **MPAS–JEDI** forecasts and analyses.

MPAS-STAT provides two verification pipelines that share one graphics
engine:

| | Model-space | Observation-space |
|---|---|---|
| Verifies | MPAS forecast vs. its initial/analysis field, on the model grid | IODA obs-space OMB/OMA/OMF, at observation locations |
| Input | MPAS `forecast` / `init` netCDF files | IODA `obsout_da_*.h5` / `obsout_hofx_*.h5` |
| Statistics | `mpas_stat.cli.model_stats` | `mpas_stat.cli.obs_stats` |
| Graphics | `mpas_stat.cli.model_graphics` | `mpas_stat.cli.obs_graphics` |
| PBS driver | `scripts/run_verify_model*.ksh` | `scripts/run_verify_obs*.ksh` |
| Diagnosis file | `mpasstat.<date>.nc` | `obsstat_<obs>.<date>.nc` |
| Extended-forecast skill | ✓ | ✓ |

Both pipelines follow a two-stage design: a statistics stage writes one
netCDF diagnosis file per experiment/cycle (plus one per forecast lead for
extended forecasts), and a graphics stage reads those files back to draw
publication-style figures.

An optional radar composite-reflectivity product lives in
`src/mpas_stat/radar/`. It uses METplus/`grid_stat` for neighborhood scores
and is documented in [`docs/guide/radar.md`](docs/guide/radar.md); the original all-Python standalone
script is kept under `legacy/` for reference.

`mpas-stat-preempt` makes **preemptive forecasts**: it updates an existing
ensemble forecast with observations that arrived after it started, using the
ensemble-DA HofX and no model run, and writes MPAS files that the
model-space pipeline verifies as one more experiment. See
[`docs/guide/preempt.md`](docs/guide/preempt.md).

`mpas-stat-efso` estimates the **impact of every observation** on the forecast
error of an LETKF (EFSO), on one node or with MPI, and `mpas-stat-efso-plot`
draws the results. See [`docs/guide/efso.md`](docs/guide/efso.md).

<p align="center">
  <img src="docs/gallery/obs_profile_diff.png" width="24%" alt="O-B rms percent difference profile">
  <img src="docs/gallery/obs_lat_lon.png" width="24%" alt="O-B rms map">
  <img src="docs/gallery/obs_rank_histogram.png" width="24%" alt="rank histogram">
  <img src="docs/gallery/model_forecast_lead.png" width="24%" alt="rms against forecast lead">
</p>

More in the [figure gallery](docs/gallery.md).

## Requirements

- Python 3.9 or newer
- Core: `numpy`, `netCDF4`, `matplotlib`, `PyYAML`
- Observation-space: `h5py`; radar product: `scipy`
- Optional: `numba` (accelerated vertical interpolation), `cartopy`
  (map projections), MET/METplus (radar neighborhood scores)

## Installation

```bash
git clone https://github.com/<your-user>/MPAS-STAT.git
cd MPAS-STAT

# Option A: conda
conda env create -f environment.yml
conda activate mpas-stat

# Option B: pip/venv
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
```

The package uses a `src/` layout. After installation, the commands
`mpas-stat-model`, `mpas-stat-graphics`, `mpas-stat-obs`,
`mpas-stat-obs-plot`, `mpas-stat-preempt`,
`mpas-stat-efso`, `mpas-stat-efso-plot`, `mpas-stat-radar`, and `mpas-stat-radar-plot` are
available. You can also run any stage without installing:

```bash
PYTHONPATH=src python -m mpas_stat.cli.model_stats --help
```

## Quick start

Example configurations for common tasks (comparing experiments, ensembles,
observation-error tuning, forecasts, radiances, regional meshes, paper
figures, …) are in [`examples/`](examples/README.md), each with a short
header on how to run it.

### 1. Model-space verification

Copy and edit the model configuration:

```bash
cp configs/model_input.yaml my_input.yaml
cp configs/model_graphic.yaml my_graphic.yaml
```

`my_input.yaml` contains placeholders (`forecastFile`, `initFile`,
`outputFile`, `nMember`, `nProcesses`) that the PBS driver fills in with
`sed`; replace them manually for a one-off run.

```bash
# Statistics for one experiment x cycle
python -m mpas_stat.cli.model_stats -c my_input.yaml

# Figures for the configured experiment/cycle range
python -m mpas_stat.cli.model_graphics -c my_graphic.yaml
```

`scripts/run_verify_model.ksh` loops the statistics stage over a cycle range
and fills in the placeholders before each call.
`scripts/run_verify_model_fcst.ksh` does the same for extended forecasts,
writing to `f<HHH>/` subdirectories.

### 2. Observation-space verification (OMB/OMA)

The observation-space stages read one shared YAML config:

```bash
python -m mpas_stat.cli.obs_stats examples/obs/01_compare_two_experiments.yaml
python -m mpas_stat.cli.obs_graphics examples/obs/01_compare_two_experiments.yaml
```

For production runs, use the same layout as model space:
`scripts/run_verify_obs.ksh` runs the statistics **per experiment and per
cycle** from the template `configs/obs_input.yaml`, writing to
`<main_dir>/<exp>/VerifyOBS/<cycle>/obsstat_<obs>.<date>.nc`. Then draw
figures for all experiments together:

```bash
python -m mpas_stat.cli.obs_graphics -c configs/obs_graphic.yaml
```

Each per-experiment job also reads the experiments in `compare_exps`, so
that all experiments are verified on one common observation sample; it
writes only its own files.

### 3. Observation-space forecast skill (OMF)

Use an experiment with `types: [hofx_forecast]` and a `forecast:` block; see
`examples/obs/05_extended_forecast_omf.yaml`. For production runs,
`scripts/run_verify_obs_fcst.ksh` loops over initialization cycles and
forecast hours (like `run_verify_model_fcst.ksh`), writing to
`<main_dir>/<exp>/VerifyOBS/<init>/f<HHH>/`.

### 4. Radar composite reflectivity (optional)

```bash
python -m mpas_stat.cli.radar_stats my_radar_config.yaml
python -m mpas_stat.cli.radar_graphics my_radar_config.yaml
```

This product is opt-in: it is a no-op unless the config contains a top-level
`radar:` block. It requires a working METplus installation. **It has not
been tested with a real METplus installation yet** (planned); only synthetic
MET output is covered by the tests. See the user guide, §3.

### PBS jobs

```bash
qsub scripts/run_verify_model.ksh        # cycling model-space stats
qsub scripts/run_verify_model_fcst.ksh   # extended-forecast model-space stats
qsub scripts/run_verify_obs.ksh          # OMB/OMA stats, per experiment and cycle
qsub scripts/run_verify_obs_fcst.ksh     # OMF stats, per experiment, cycle and forecast hour
python -m mpas_stat.cli.model_graphics -c configs/model_graphic.yaml   # model figures
python -m mpas_stat.cli.obs_graphics -c configs/obs_graphic.yaml       # obs figures
```

If your job activates a conda environment, keep the activation inside the
scripts' "Python environment" section: it relaxes `set -u`, which conda
activation hooks often trip over (e.g. `GEOMETRIC_DATA_DIR: unbound variable`).

Edit the `export ...` lines at the top of each script for your experiments,
directories, sensors, and cycle range, and replace the
`#PBS -P your_project_id` directive with your own PBS allocation ID. The
scripts set `PYTHONPATH` to the repository's `src/` directory, so no install
step is required on the compute node.

## Repository layout

```
MPAS-STAT/
├── README.md
├── LICENSE
├── pyproject.toml, MANIFEST.in
├── requirements.txt / environment.yml
├── configs/
│   ├── model_input.yaml              # model-space statistics config
│   └── model_graphic.yaml            # model-space graphics config
├── scripts/
│   └── run_verify_*.ksh              # PBS drivers
├── src/mpas_stat/
│   ├── core/                         # shared by every pipeline
│   │   ├── timeutils.py              #   cycle/date/forecast-lead helpers
│   │   ├── bootstrap.py              #   NaN-safe means, bootstrap CIs
│   │   ├── grouping.py               #   grouped (binned) mean/rms/std
│   │   └── jobs.py                   #   figure-job runner (serial or process pool)
│   ├── model/                        # model-space stats, interp, kernels
│   ├── graphics/                     # shared plotting engine
│   │   ├── style.py, axes.py, panels.py   # style, axis and 2-D panel helpers
│   │   ├── plots_0d/1d/2d.py, scorecard.py # plot_* functions
│   │   ├── ncread.py, collect.py, collect_forecast.py  # read mpasstat files
│   │   ├── driver.py                 # plot_types -> figure jobs
│   │   └── functions.py, io.py       # backwards-compatible facades
│   ├── obs/                          # IODA obs-space stats + figures
│   │   ├── reader.py, binning.py, bounds.py, process.py, writer.py  # statistics stage
│   │   ├── collect.py, experiments.py, figures.py                   # graphics stage
│   │   ├── diag.py, plot.py          # stage entry points (facades)
│   │   └── common.py, sensor_config.py
│   ├── preempt/                      # preemptive ensemble forecasts
│   ├── efso/                         # observation impact (EFSO)
│   ├── radar/                        # optional radar product
│   └── cli/                          # command-line entry points
├── docs/                           # Sphinx documentation (guide/, api/, conf.py)
├── examples/                         # example configs by use case (obs/, model/; see examples/README.md)
├── tests/                            # unit tests (pytest)
└── legacy/radar_reflectivity_verify.py
```

Diagnosis-file conventions:

```
<base_dir>/<exp>/VerifyModel/<cycle>/mpasstat.<date>.nc
<diag_dir>/<exp>/VerifyOBS/<cycle>/obsstat_<obs>.<date>.nc
<diag_dir>/<exp>/VerifyOBS/<init_cycle>/f<HHH>/obsstat_<obs>.<date>.nc
```

## Documentation

The full documentation is a Sphinx site built from [`docs/`](docs/):
installation, quick start, the user guide (config schema, statistics
definitions, netCDF schema, plot types, radar/METplus details, known
limitations), every example and template configuration, and an API
reference generated from the docstrings. Build it locally with

```bash
pip install -e ".[docs]"
sphinx-build -b html docs docs/_build/html   # open docs/_build/html/index.html
```

A [figure gallery](docs/gallery.md) shows what each product looks like.
The guide pages are plain Markdown and also read well on GitHub:
[overview](docs/guide/overview.md) ·
[model space](docs/guide/model_space.md) ·
[observation space](docs/guide/obs_space.md) ·
[radar](docs/guide/radar.md) ·
[preemptive forecasts](docs/guide/preempt.md) ·
[observation impact](docs/guide/efso.md) ·
[conventions](docs/guide/conventions.md) ·
[statistical methods](docs/guide/methods.md).

## Testing

```bash
python -m pytest -q tests                 # or: python -m unittest discover -s tests
python -m pyflakes src tests              # lint
```

GitHub Actions runs both on every pull request and push to `main`
(Python 3.10 and 3.13, `.github/workflows/tests.yml`), and also checks that
every command-line entry point starts and that every config in `examples/`
loads (`tests/test_examples.py`).

The tests insert `src/` on `sys.path`, so they run from the repository root
without installing. They build small synthetic MPAS and IODA files, so they
need no input data or METplus; see
[`docs/development.md`](docs/development.md).

## Status and known limitations

- Statistics are area/mass-weighted, pooled over cycles, and (obs space)
  computed on one common observation sample; QC flag 19 counts as passed.
  This changed in 2026-11 — see [`docs/guide/methods.md`](docs/guide/methods.md) §6, including the switches that
  reproduce older results exactly.
- Bootstrap significance treats cycles as independent, so it is somewhat
  optimistic ([methods §6.5](docs/guide/methods.md)).
- Experiment-vs-control figures (2-D comparison panels, profile and
  lead-time difference plots, scorecard) show the percent **difference**
  `100 × (exp − ref) / ref`: **negative = lower RMS/STD than the control
  (improvement, ▲, blue)**, positive = degradation (▼, red). Background
  (O−B) is compared only with background and analysis (O−A) only with
  analysis, in separate figures.
- Percent differences are suppressed when the reference value is below the
  configured `relative_min_reference` threshold (and a separate, larger
  threshold for water vapour).
- Vertical coordinates (pressure, height, model level) are drawn as
  equally spaced categorical axes; the original values are kept as tick
  labels.
- Panel titles carry the variable and its units (`T (K)`), axis labels the
  statistic (`rms`, `rms: % diff. from Control`), following NCAR
  mpas-jedi-graphics.
- The radar METplus/`grid_stat` integration has not been validated against
  every MET version; run one cycle and inspect the logs before production
  use.
- The `legacy/` standalone radar script is reference code and is not
  imported by the pipeline.

Bug reports and pull requests are welcome. Please include the smallest
config and the exact command that reproduces an issue.

## License

Apache License 2.0. See [`LICENSE`](LICENSE).
