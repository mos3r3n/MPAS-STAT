# 7. Observation impact (EFSO)

Ensemble forecast sensitivity to observations (EFSO) estimates how much each
assimilated observation reduced or increased the forecast error, without
rerunning the assimilation (Kalnay et al. 2012). It follows the MPAS-EFSO code of
Tao Sun (NSF NCAR), rewritten around the local analyses of the LETKF.

## 7.1 Method

With `e_a` and `e_b` the errors of the forecasts from the analysis and from the
background, the change of forecast error in an energy norm `C` is

```
ΔJ = ½ (e_aᵀ C e_a − e_bᵀ C e_b) = ½ (e_a − e_b)ᵀ C (e_a + e_b)
```

`e_a − e_b` is the effect of the analysis increment, which is a sum over
observations. The impact of observation *l*, with departure `d` and error `σ`, is

```
method: ensemble     ½ d_l/σ_l² Σ ρ [ Yᵃ Xᵃ(V)ᵀ / (N−1) ]_l C (e_a + e_b)
method: preemptive   ½ d_l/σ_l² Σ ρ [ Yᵇ P̃ Xᵇ(V)ᵀ ]_l C (e_a + e_b),   P̃ = [(N−1)I + Yᵇᵀ(ρ∘R⁻¹)Yᵇ]⁻¹
```

`X(V)` are the members' forecast perturbations at the verification time, and `ρ`
the localization. **Negative impact = the observation reduced the error.** The norm is

```
½ [ u² + v² + (c_p/T_r) T² + R_d T_r (p_s/p_r)² + w L²/(c_p T_r) q² ]
```

averaged over the target by area and layer mass (T_r = 280 K, p_r = 1000 hPa).
Impacts are stored separately for the kinetic (KE), potential (PE) and moist (ME) parts.

## 7.2 Which method

| | `ensemble` | `preemptive` |
|---|---|---|
| Forecast ensemble | from the analysis members | from the previous cycle, the members of `hofx0_<i>` |
| HofX of the analysis members | needed | not needed |
| Mean forecast from the analysis | from the members, or a file | computed with the preemptive update (§6), or a file |
| Assumption | linear from the analysis on | linear from the previous cycle on |
| Sum of impacts = actual ΔJ | approximately | exactly, unless `analysis_forecast` is a file |

`ensemble` is the standard choice if you run the analysis ensemble forward.
`preemptive` (compare "PEFSO", arXiv:2609.12296) answers the question before any
new forecast has run, and needs fewer files, but its linear assumption covers a
longer period. The requirements of §6.2 apply: member `i` must be the same model
run in both inputs.

## 7.3 Verifying against observations

`verify_against: observations` replaces the energy norm with the misfit to
observations valid at the verification time (Sommer and Weissmann 2016; Hu et al.
2025):

```
J = ½ Σ_v w_v [ (H(x) − y_v) / σ_v ]²,     Σ_v w_v = 1
```

The impact formulas of §7.1 stay the same, with the members' HofX at the
verifying observations in place of `X(V)`. The result has no unit: −0.01 means that
the mean squared normalized misfit fell by 0.02. The `term` dimension of the output
holds the verifying sensors and variables, so you can see *what* each observation
improved. Multiply by twice the number of verifying observations to compare with
formulas that use a plain sum.

| Input | `ensemble` | `preemptive` |
|---|---|---|
| `verify_obs_files` | members' HofX of the forecast from the analysis. For a forecast of one cycle this is the **next cycle's background obsout file**, so no extra run is needed | members' HofX of the forecast from the previous cycle |
| `verify_background_files` | HofX of the mean forecast from the background | not needed |
| `background_forecast` | for the mean wind, if `advection_factor` > 0 | the same |

Only observations that passed QC in both files are used, matched by position,
level and time.

- **Why.** The analysis shares the model's errors, which makes observations look too
  beneficial at short lead times (Kotsuki et al. 2019). Observations do not, and they
  can be the quantities that matter, such as 2-m temperature or wind.
- **Watch out.** The score only covers the places, levels and variables that are
  observed. A bias that the assimilated and verifying observations share still looks
  like a benefit, so prefer independent verifying data (e.g. sondes).
- Dense data dominate the sum. `verify_weighting: source` gives each sensor and
  variable the same weight.
- Verifying observations need a pressure or height, so radiances are left out, and
  so is GNSS-RO. Reflectivity is possible, but its errors are far from Gaussian.

## 7.4 Running it

```bash
mpas-stat-efso efso.yaml                          # one node, n_processes
mpiexec -n 16 mpas-stat-efso efso.yaml            # several nodes (pip install ".[mpi]")
mpas-stat-efso-plot -c configs/efso_graphic.yaml  # figures over many cycles
```

`scripts/run_efso.ksh` loops over the cycles. Templates: {doc}`/configuration`.

**How the work is split.** Looping over observations and searching the cells
around each one costs observations × cells × levels × members. Here the energy
terms of all cells are first gathered on the coarse grid on which LETKF weights
are interpolated (Yang et al. 2009), with the exact transpose of that
interpolation. Each coarse point then serves all observations in range with matrix
products. Members (reading and gathering) and points (impacts) are independent
work items, shared out over ranks and processes.

On one core, for 655,362 cells, 55 levels, 80 members and 200,000 observations
(synthetic arrays, file reading not included), gathering took 3.4 minutes and the
impacts 0.3 minutes (`ensemble`) or 1.7 minutes (`preemptive`).

- Reading the members usually dominates. Use up to one rank or process per member.
- The processes of a rank share its arrays and write their results to shared memory;
  ranks do not. Prefer a few ranks per
  node with several processes each.
- Set `OMP_NUM_THREADS=1`.

## 7.5 Output

`efso.<date>.nc` holds, for each observation, its position, departure, error,
source (`sensor:variable`) and `impact(term, observation)` in J/kg, together with
`actual_change(term)`. With `verify_against: observations` the terms are the
verifying sensors and variables, and there is no unit (§7.3). The log compares the sum of the impacts with the actual
change. `summary_file` lists totals by sensor and variable.

## 7.6 Test case

```bash
python examples/efso/synthetic_case.py --out efso_case          # about 1 minute
```

The vortex case of §6.7 with three kinds of temperature observation. The `sfc`
observations are **2 K too warm on purpose**, and the assimilation does not know it:
the case tests whether EFSO finds bad data. It says nothing about real surface data.

```{figure} ../gallery/efso_summary.png
:width: 95%

Impact on the 12 h forecast error over twelve cycles, with bootstrap intervals.
The accurate sondes help most per observation, the many aircraft data most in
total, and the biased `sfc` data increase the error.
```

```{figure} ../gallery/efso_denial.png
:width: 55%

EFSO against data denial (the same update without that sensor), one symbol per
cycle.
```

EFSO gives the right order and, on average, the right sign, but smaller amplitudes
than data denial, and in two of twelve cycles the wrong sign for `sfc`. The two do
not measure the same thing: EFSO splits the impact with all observations present,
while denial lets the others make up for the missing ones. Use EFSO to find
suspicious data, and data denial to confirm.

```{figure} ../gallery/efso_verification.png
:width: 55%

The same impacts verified against the true state (energy norm) and against 300
independent sonde temperatures at 12 h.
```

Both references agree on the sondes and aircraft, but against sondes the biased `sfc`
data look almost neutral. In this case they do their damage through the moisture
field (+1.8 J/kg, and nothing for temperature), and sonde *temperatures* cannot see
that. Verified against temperatures between 1000 and 850 hPa only, `sfc` is harmful
again. Choose verifying data that cover the variables and levels you care about.

```{figure} ../gallery/efso_map.png
:width: 95%

Impact summed in boxes, from `mpas-stat-efso-plot`.
```

`mpas-stat-efso-plot` also draws one figure per platform and term in
`<out_dir>/maps/efso_map_<platform>_<term>.png`, for KE, PE, ME and Total: a map
for every variable or channel, then their sum in the last panel. A variable or
channel without valid impacts for that term (winds in ME, for example) gets no
panel. The maps have coastlines when Cartopy is installed. Settings:
`platform_maps`, `map_terms`, `map_columns`, `coastline_resolution` and
`map_bin_width` (see `configs/efso_graphic.yaml`).

## 7.7 Interpreting the results

- Even good observations are beneficial only part of the time, often little more
  than half. Judge averages over many cycles, not single values.
- The verifying analysis is not the truth. At short lead times its errors are
  correlated with the forecast's, which favours observations that agree with the model.
- Use the localization of the assimilation. If the sum of the impacts is far from
  the actual change, localization is the first thing to check.
- Radiances need `ydiag_files` for a vertical position: UFO's
  `pressure_level_at_peak_of_weightingfunction_<channel>`, the CRTM layer k
  (1 = model top) with the largest |dTau/d ln p|. That derivative is taken between
  layers k and k+1, so the peak is placed halfway (in ln p) between those two model
  levels of the nearest column. Without `ydiag_files` radiances are localized only
  horizontally.
- Surface data (`sfc`) take their level from the pressure, else the height, else the
  elevation of the station in `MetaData`.
- GNSS-RO bending angle (`gnssrobndropp1d`) is placed at the tangent point: its
  latitude, longitude and `MetaData/height`, turned into a pressure with the
  standard atmosphere. Its errors are large below about 5 km, so its impact is
  mostly higher up. Give it the localization of the assimilation, e.g.
  `sensors: {gnssrobndropp1d: {vertical_cutoff_lnp: 0.6}}`.

## 7.8 Code map

| Module | Role |
|---|---|
| `mpas_stat.cli.efso`, `efso_graphics` | Command-line entry points |
| `mpas_stat.efso.config` | Configuration schema |
| `mpas_stat.efso.driver` | Energy norm, gathering, impacts, output |
| `mpas_stat.efso.verification` | Verifying observations, on a common sample |
| `mpas_stat.efso.parallel` | Sums over MPI ranks and processes |
| `mpas_stat.efso.plot` | Figures |
| `mpas_stat.preempt.observations`, `weights` | Shared with §6: observations, localization, weight grid |

## References

- Kalnay, E., Y. Ota, T. Miyoshi and J. Liu, 2012: A simpler formulation of forecast sensitivity to observations: application to ensemble Kalman filters. *Tellus A*, 64, 18462.
- Hu, G., S. L. Dance, A. Fowler, D. Simonin, J. Waller and coauthors, 2025: On methods for assessment of the value of observations in convection-permitting data assimilation and numerical weather forecasting. *Quart. J. Roy. Meteor. Soc.*, doi:10.1002/qj.4933.
- Kotsuki, S., K. Kurosawa and T. Miyoshi, 2019: On the properties of ensemble forecast sensitivity to observations. *Quart. J. Roy. Meteor. Soc.*, 145, doi:10.1002/qj.3534.
- Ota, Y., J. C. Derber, E. Kalnay and T. Miyoshi, 2013: Ensemble-based observation impact estimates using the NCEP GFS. *Tellus A*, 65, 20038.
- Sommer, M., and M. Weissmann, 2016: Ensemble-based approximation of observation impact using an observation-based verification metric. *Tellus A*, 68, 27885.
- Yang, S.-C., E. Kalnay, B. Hunt and N. E. Bowler, 2009: Weight interpolation for efficient data assimilation with the local ensemble transform Kalman filter. *Quart. J. Roy. Meteor. Soc.*, 135, 251–262.
