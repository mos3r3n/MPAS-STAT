# 4. Output files

Where every tool writes, and where each file format is described. Paths
in `<…>` come from the configuration (`base_dir`, `diag_dir`,
`graphic_dir`, `out_dir`) or from the cycle: `<cycle>` is `YYYYMMDDHH`,
`<date>` is `YYYY-MM-DD_HH.MM.SS`, `<HHH>` the forecast lead in hours.

## 4.1 Statistics files

| Product | Path | Format |
|---|---|---|
| Model space, cycling | `<base_dir>/<exp>/VerifyModel/<cycle>/mpasstat.<date>.nc` | §1.5 |
| Model space, forecasts | `<base_dir>/<exp>/VerifyModel/<init>/f<HHH>/mpasstat.<date>.nc` | §1.5 |
| O−B and O−A | `<diag_dir>/<exp>/VerifyOBS/<cycle>/obsstat_<obs>.<date>.nc` | §2.5 |
| O−F | `<diag_dir>/<exp>/VerifyOBS/<init>/f<HHH>/obsstat_<obs>.<date>.nc` | §2.5 |
| Radar | `<diag_dir>/<exp>/VerifyOBS/<init>/f<HHH>/radarstat_<obs>.<valid>.nc` | §2.6 |
| Observation-error estimates | `<diag_dir>/<exp>/VerifyOBS/ObsErrorEstimates/desroziers_<sensor>_<start>-<end>.csv` and `.yaml` | §5.6 |

One file per experiment, cycle (and lead), and for observation space per
sensor. They are ordinary netCDF: `ncdump -h`, xarray or netCDF4 read
them for your own plots. The group layout is the same on both sides
(§3.3): `<variable>/0D|1D|2D/<domain or profile>/<statistic>`.

## 4.2 Figures

| Tool | Folder | Organized by |
|---|---|---|
| Model space | `out_dir` of the graphics configuration | figure type (`time_series_0d/`, `profiles_1d/`, …) |
| Observation space | `<graphic_dir>/<sensor>/` | O−B / O−A / O−F, then figure type |
| Observation-space scorecards | `<graphic_dir>/scorecard/` | comparison and diagnostic type |
| Radar | `<graphic_dir>/<sensor>/radar_reflectivity/` | score, threshold and neighbourhood |
| EFSO | `out_dir` of `efso_graphic.yaml`, from `<base_dir>/<exp>/EFSO/<cycle>/efso.<date>.nc` | figure type |

Every figure type is shown, with its folder, in the {doc}`/gallery`.

## 4.3 Ensemble DA tools

| Tool | File | Described in |
|---|---|---|
| Preemptive forecast | `output_file` template, one MPAS file per member (and the control); with `run_preempt_fcst.ksh` the experiment `<exp>_preempt` | §6.6 |
| Preemptive fit to the observations | `obs_summary_file` (CSV) | §6.3 |
| EFSO impacts | `output_file`, `efso.<date>.nc` with the run script | §7.5 |
| EFSO totals by sensor | `summary_file` (CSV) | §7.5 |

## 4.4 Partial files

Preemptive and EFSO outputs are written as `<file>.partial` and renamed
when complete, so a file without the suffix is always whole. A leftover
`.partial` file is from a run that stopped.

## 4.5 Scratch

The radar product runs METplus in `radar.metplus_work_dir` (default
`<diag_dir>/metplus_scratch/`), with its logs under `logs/`.
