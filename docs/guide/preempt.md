# 7. Preemptive ensemble forecasts

A preemptive forecast updates a forecast that already exists with
observations that arrived after it started, without running the model
(Etherton 2007; extended to the full ensemble by Madaus and Hakim 2015, and to
flow-dependent localization by Brook, Bishop and Protat 2026).
The output is a set of MPAS files, so §1 verifies it as one more experiment.

```
 T0 ──────────── T1 ───────────────────────── T2
 forecast        observations                 forecast valid time
 starts          y, member H(x)  ──weights──► members' forecasts, updated
```

```{admonition} At a glance
:class: tip

| What | Where |
|---|---|
| Command | `mpas-stat-preempt -c preempt.yaml`, then verify with §1 |
| Template | `configs/preempt_input.yaml`; examples in `examples/preempt/` |
| PBS | `scripts/run_preempt_fcst.ksh` (all init times and leads) |
| Output | updated MPAS member files (§7.6), fit to the observations (§7.3) |
```

## 7.1 Method

An ensemble transform filter writes each analysis member as a combination of
the prior members. With the HofX perturbations `Y'` and observation-error
variances `R` at T1, localized by `ρ`, the weights (LETKF, Hunt et al. 2007)
are

```
A   = [(N−1) I + Y'ᵀ (ρ∘R⁻¹) Y']⁻¹
w̄   = A Y'ᵀ (ρ∘R⁻¹) (y − H(x)‾)            mean
W   = [(N−1) A]^½                           perturbations
```

They contain no model state, so they can be applied to the same members at T2:

```
x_j(T2)  ←  x_j(T2) + Σᵢ x'ᵢ(T2) [ w̄ᵢ + W_ij − δ_ij ]
```

With linear dynamics and no localization this equals assimilating at T1 and
integrating the analyses to T2; `tests/test_preempt.py` checks this against
the Kalman filter equations. With nonlinear dynamics it is an approximation
that gets worse with lead time and with the size of the increment.

A small ensemble needs localization, and it has to link points at *different
times*. There are two choices.

**`localization: distance`** solves the LETKF locally, with Gaspari–Cohn
functions on `R`. The weights are computed on a coarse grid and interpolated to
the cells and levels (Yang et al. 2009). Where no observation is in range, the
forecast is left exactly as it was. `advection_factor` can move the functions
with the mean wind.

**`localization: flow`** follows Brook, Bishop and Protat (2026), a variant of
SENCORP (Bishop and Hodyss 2007). The covariance between any two points in space
and time is

```
P_loc = √(s sᵀ) ∘ (W Wᵀ)^∘3
```

with `s` the raw ensemble variance and `W` the spatially smoothed members,
normalized to unit variance. Cubing the smoothed correlation keeps its sign and
suppresses sampling noise (0.2 becomes 0.008). `W` comes from the forecast
itself at each time, so the localization moves and deforms with the flow, and no
wind or cutoff is needed. `P_loc` is the covariance of a modulated ensemble: the
products of three smoothed members, N(N+1)(N+2)/6 of them once repeats are merged.
The transform is solved with these, and the original N members are updated with
the gain form of Bishop, Whitaker and Lei (2017).

## 7.2 What the input must satisfy

**Member `i` must be the same model integration in both inputs.** The update
uses the covariance between `hofx0_<i>` at T1 and member `i` at T2.

- With cycling DA, only the **first** cycle after T0 qualifies. At later cycles
  the background comes from new analyses, not from the forecast started at T0.
  To use later observations, run HofX on the members of the extended forecast
  and list those files in `obs_files`.
- If the extended forecast is a separate run from the cycling background, it
  must reproduce it up to T1: same initial and boundary perturbations, and the
  **same stochastic-physics seeds** (SPP, SPPT, …). Otherwise the pairing is
  only approximate, and at convection-permitting scale it may be poor.

The code cannot detect a mismatch. To check it, compare member `i` of the two
runs at T1.

The obsout files need `hofx0_1 … hofx0_<n_member>`, `ObsError` and `ombg` (or
`ObsValue`). QC and errors are read as in §2, flag 19 included. GNSS-RO is
not supported, because its HofX group holds a percentage innovation.

## 7.3 Workflow

```bash
mpas-stat-preempt -c preempt.yaml        # one forecast ensemble, one valid time
mpas-stat-model   -c input_preempt.yaml  # verify it like any ensemble forecast
```

`scripts/run_preempt_fcst.ksh` loops over init times and leads and writes
experiment `<exp>_preempt`. Run `scripts/run_verify_model_fcst.ksh` for `<exp>`
and `<exp>_preempt`, then list both in the graphics configuration, `<exp>`
first: the percent differences are the value added by the observations.

The fit to the assimilated observations before and after the update is logged
and written to `obs_summary_file`. Compare `rms_after` with the O−A of your
LETKF: a large gap means that the localization, inflation or errors differ. It
is not a measure of forecast skill.

## 7.4 Configuration

Full template: {doc}`/configuration`.

| Key | Meaning |
|---|---|
| `forecast_file`, `output_file` | Member templates (`mem{:03d}`) at the valid time |
| `grid_file` | Any file of the mesh with `latCell`, `lonCell` |
| `control_file`, `control_output_file` | Optional deterministic forecast, updated with the mean increment |
| `obs_files`, `sensors` | Obsout templates (`{obs}` = sensor) and sensors, optionally with their own `variables` and cutoffs |
| `variables` | Raw MPAS fields to update; default: winds, `theta`, `qv`, pressure and surface fields |
| `update` | `ensemble` (mean and perturbations) or `mean` |
| `rtpp` | Relaxation of the perturbations to the prior |
| `rtbf` | Relaxation of the whole update to the original forecast |
| `influence` | Observation errors are divided by this (above 0, up to 1); lower it with lead time |
| `localization` | `distance` (default) or `flow` (§7.1) |
| `smoothing_km`, `smoothing_epsilon` | `flow`: smoothing scale, and how the update fades where the smoothed spread is small |
| `horizontal_cutoff_km`, `vertical_cutoff_lnp` | `distance`: Gaspari–Cohn localization, zero at the cutoff; 0 = none |
| `advection_factor`, `hours_after_obs` | `distance`: move the localization upstream by factor × mean wind × hours |
| `weight_spacing_km`, `weight_spacing_lnp` | `distance`: weight grid; default a quarter of the smallest cutoff |

## 7.5 Choices that matter

- **Distance or flow.** `flow` suits dense observations of a field the model
  predicts well in space, such as radar reflectivity, and lead times over which
  features move far. Brook et al. used it for reflectivity and found gains over
  the first 2–6 h. Its correlations between *different* variables are cubed too,
  so weakly correlated fields change little. It is one analysis for the whole
  domain: its degrees of freedom are limited by the modulated ensemble, and small
  far-field correlations remain (Bishop and Hodyss 2011). On a large domain with
  many observations, `distance` may be better. Test both.
- **Cost of `flow`.** 30 members give 4,960 modulated members, 40 give 11,480 and
  80 give 88,560. The eigenproblem has the size of the modulated ensemble or of
  the observations, whichever is smaller; above about 15,000 it is impractical.
- **Smoothing scale.** Larger values remove more noise but weaken small features.
  Too large a value loses most of the update. Tune it on independent cycles.
- **Moving localization.** The effect of an observation is carried downstream,
  so a localization fixed in space removes real signal as T2 − T1 grows. Ota et
  al. (2013) found that moving it with the mean wind works well for ensemble
  observation impact. `advection_factor` does the same here. Try 0 and 0.75; it
  does not represent propagation by waves or convection.
- **Lead time.** With a Lorenz-96 model, repeated updates at long leads can be worse
  than the original forecast, and relaxing toward it helps (arXiv:2511.12620).
  Plot skill against lead, and lower `influence` or raise `rtbf` where `<exp>` wins.
- **Differences from Brook et al. (2026).** They smooth a gridded radar field
  with a discrete cosine transform. Here mesh fields are averaged on points
  `smoothing_km` apart and interpolated back, and HofX is averaged over
  neighbouring observations of the same type with a kernel of the same width. The
  perturbation update and `influence` are this package's choices; the paper's
  trained parameters are not copied.
- **Differences from MPAS-JEDI.** Only the observations, HofX and errors come
  from the DA; the weights are recomputed here. Set the cutoffs and `rtpp` to
  match your solver. Prior inflation, RTPS and GETKF vertical modulation are not
  reproduced.
- **Radiances** have no vertical position, so they are localized only
  horizontally and are left out of the fit when vertical localization is on.

## 7.6 Output

The files hold only the updated fields, plus `xtime`, `latCell`, `lonCell` and
`pressure_base` when present. They are for verification and plotting, **not for
restarting the model**: the edge winds `u`, `w` and `rho` are not updated.
Mixing ratios and rain are kept non-negative. Diagnostics such as `refl10cm`
are far from Gaussian, so a linear update of them is of doubtful value.

## 7.7 Test case

`examples/preempt/synthetic_case.py` makes its own data, runs the update and the
model-space statistics, and draws the figures below. It needs no input files.

```bash
python examples/preempt/synthetic_case.py --out preempt_case            # about 3 minutes
python examples/preempt/synthetic_case.py --out preempt_case --quick    # about 20 seconds
```

Temperature and moisture anomalies are carried around a vortex in a weak westerly
flow. The 24 members and the truth have different anomalies and slightly different
winds. 300 aircraft temperatures at 6 h update the forecasts valid at 6–24 h.

```{figure} ../gallery/preempt_single_observation.png
:width: 90%

Ensemble-mean temperature increment at 500 hPa from **one** observation (×), 0, 6
and 12 h later. ○ marks the observed air, moved with the mean wind. Without
localization the increment is right near the air but has spurious signal everywhere
else. A fixed localization removes part of the real signal as the air leaves.
Moving the localization, or taking it from the flow, keeps the signal with the air.
```

```{figure} ../gallery/preempt_forecast_lead.png
:width: 95%

`forecast_lead_diff_0d` with all 300 observations: rms percent difference from the
original forecast, over eight cases. Negative is better.
```

Every update beats the original forecast, and the gain shrinks with lead time.
Moving the distance localization helps more as the lead grows. **Here `flow` is not
the best choice**:

- It has one analysis for the whole domain, while the distance method solves many
  local ones, so it fits 300 scattered observations less closely.
- It is overconfident: for T at 6 h its spread is 0.49 K and its rms error 0.75 K,
  against 0.69 K and 0.65 K for the distance method.
- It updates Qv less, because the correlation with T is cubed.

For T it loses the least skill with lead time. The ranking depends on the observation
density, the ensemble size and the settings, none of which were tuned, and the case
has no convection, model error or radar data. Use it to see how the options behave,
not to choose between them.

## 7.8 Code map

| Module | Role |
|---|---|
| `mpas_stat.cli.preempt` | Command-line entry point |
| `mpas_stat.preempt.config` | Configuration schema |
| `mpas_stat.preempt.observations` | Reads and quality-controls observations and member HofX |
| `mpas_stat.preempt.flow` | Modulated ensemble, gain-form solution and smoothers for `flow` |
| `mpas_stat.preempt.weights` | Local weights, weight grid, interpolation, moving localization |
| `mpas_stat.preempt.driver` | Applies the weights, writes the files and the observation fit |

## References

- Bishop, C. H., and D. Hodyss, 2007: Flow-adaptive moderation of spurious ensemble correlations and its use in ensemble-based data assimilation. *Quart. J. Roy. Meteor. Soc.*, 133, 2029–2044.
- Bishop, C. H., and D. Hodyss, 2011: Adaptive ensemble covariance localization in ensemble 4D-VAR state estimation. *Mon. Wea. Rev.*, 139, 1241–1255.
- Bishop, C. H., J. S. Whitaker and L. Lei, 2017: Gain form of the ensemble transform Kalman filter and its relevance to satellite data assimilation with model space ensemble covariance localization. *Mon. Wea. Rev.*, 145, 4575–4592.
- Brook, J. P., C. H. Bishop and A. Protat, 2026: Rapid corrections of ensemble forecasts using radar imagery: preemptive forecasting using flow-dependent covariance localization. arXiv:2611.34977.
- Etherton, B. J., 2007: Preemptive forecasts using an ensemble Kalman filter. *Mon. Wea. Rev.*, 135, 3484–3495.
- Hunt, B. R., E. J. Kostelich and I. Szunyogh, 2007: Efficient data assimilation for spatiotemporal chaos: a local ensemble transform Kalman filter. *Physica D*, 230, 112–126.
- Madaus, L. E., and G. J. Hakim, 2015: Rapid, short-term ensemble forecast adjustment through offline data assimilation. *Quart. J. Roy. Meteor. Soc.*, doi:10.1002/qj.2549.
- Ota, Y., J. C. Derber, E. Kalnay and T. Miyoshi, 2013: Ensemble-based observation impact estimates using the NCEP GFS. *Tellus A*, 65, 20038.
- Yang, S.-C., E. Kalnay, B. Hunt and N. E. Bowler, 2009: Weight interpolation for efficient data assimilation with the local ensemble transform Kalman filter. *Quart. J. Roy. Meteor. Soc.*, 135, 251–262.
