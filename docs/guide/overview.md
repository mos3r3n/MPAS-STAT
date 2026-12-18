# Overview

MPAS-STAT has five tools. The verification tools (§1, §2, §2.6) measure
how good forecasts and analyses are; the ensemble DA tools (§6, §7) use the
members of an ensemble Kalman filter to change a forecast or to attribute
its error to observations.

| Tool | Question it answers | Input | Output | Chapter |
|---|---|---|---|---|
| Model space | How far is the forecast from the verifying analysis? | MPAS `forecast` and `init` files | `mpasstat.<date>.nc` | {doc}`model_space` |
| Observation space | How far are the background, analysis and forecast from the observations? | IODA `obsout_da_*.h5`, `obsout_hofx_*.h5` | `obsstat_<obs>.<date>.nc` | {doc}`obs_space` |
| Radar | How well is the reflectivity field placed and shaped? | IODA reflectivity, METplus | `radarstat_<obs>.<valid>.nc` | {doc}`radar` |
| Preemptive forecast | What would new observations change in a forecast that is already running? | Ensemble forecast, members' H(x) | updated MPAS member files | {doc}`preempt` |
| EFSO | Which observations reduced the forecast error, and by how much? | LETKF obsout files, forecasts | `efso.<date>.nc` | {doc}`efso` |

## Verification: two stages

Model space, observation space and radar each run in two stages, so the
expensive part is done once per cycle and the figures can be redrawn as
often as needed:

```
 statistics stage                             graphics stage
 raw model / IODA files      ──────────►      statistics files     ──────────►   figures
 (one run per experiment                      (one per experiment                (all experiments
  and cycle; PBS scripts)                      and cycle)                         and cycles together)
```

1. **Statistics.** Read one experiment's files for one cycle (and lead),
   compute every statistic, write one netCDF file.
2. **Graphics.** Read the files of all experiments over a period, pool the
   cycles (§5.2), compare the experiments with bootstrap confidence
   intervals and draw the figures.

Both sides write statistics files with the same group layout and draw them
with the same plotting code, so figures look and read the same way (§3).

## Ensemble DA tools

Preemptive forecasts and EFSO read the members' H(x) from the ensemble
DA's obsout files and the members' forecasts. A preemptive forecast is
written as MPAS files, so §1 verifies it as one more experiment; EFSO
writes one file of impacts per cycle and draws its own figures.

## Where to go next

| To … | Read |
|---|---|
| install and run a first case | {doc}`/installation`, {doc}`/quickstart` |
| start from a configuration close to your task | {doc}`/examples` |
| see every figure | {doc}`/gallery` |
| read a figure: labels, % differences, significance | {doc}`conventions` |
| find a file | {doc}`output` |
| understand the numbers | {doc}`methods` |
