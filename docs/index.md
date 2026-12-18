# MPAS-STAT

Verification and ensemble data-assimilation tools for **MPAS–JEDI**:
statistics of forecasts and analyses against analyses (model space) and
against observations (observation space), radar reflectivity scores,
preemptive ensemble forecasts and observation impact (EFSO), all drawn
with one graphics engine.

## What do you want to do?

| Task | Tool | Start here |
|---|---|---|
| Compare forecasts with the verifying analysis | Model space, `mpas-stat-model` | {doc}`guide/model_space` |
| Compare background, analysis or forecast with observations (O−B, O−A, O−F) | Observation space, `mpas-stat-obs` | {doc}`guide/obs_space` |
| Score radar reflectivity forecasts as fields (FSS, ETS); not yet tested with METplus | Radar, `mpas-stat-radar` | {doc}`guide/radar` |
| Verify precipitation | planned | {doc}`guide/radar` (§3.2) |
| Tune observation errors or check the ensemble spread | Observation-space diagnostics | {doc}`guide/methods` (§6.6–6.9) |
| Update an ensemble forecast with new observations, without rerunning the model | `mpas-stat-preempt` | {doc}`guide/preempt` |
| Find which observations reduced the forecast error | `mpas-stat-efso` | {doc}`guide/efso` |

New here? {doc}`installation`, then the {doc}`quickstart`, then the
{doc}`gallery` to see what each tool draws. Something looks wrong? See
{doc}`troubleshooting`.

## How this documentation is organized

- **Getting started:** install, run a first case, browse the figures, and
  pick a ready-made configuration.
- **Verification guide (§1–6):** one chapter per product (model space,
  observation space, radar and precipitation), then how to read
  the results (§4), where the files go (§5) and the statistical methods
  behind the numbers (§6).
- **Ensemble DA tools (§7–8):** preemptive forecasts and EFSO, which use the
  members of an ensemble Kalman filter.
- **Reference:** every configuration key, the glossary and the Python API.
- **Development:** tests, conventions and the code layout.

Section numbers (§) are also used in the configuration templates and log
messages. Since December 2026, radar has its own chapter (§3, formerly
§2.6), and the chapters after it moved up by one.

```{toctree}
:maxdepth: 2
:hidden:
:caption: Getting started

installation
quickstart
gallery
examples
```

```{toctree}
:maxdepth: 2
:hidden:
:caption: Verification guide

guide/overview
guide/model_space
guide/obs_space
guide/radar
guide/conventions
guide/output
guide/methods
```

```{toctree}
:maxdepth: 2
:hidden:
:caption: Ensemble DA tools

guide/preempt
guide/efso
```

```{toctree}
:maxdepth: 1
:hidden:
:caption: Reference

configuration
troubleshooting
glossary
api/index
```

```{toctree}
:maxdepth: 1
:hidden:
:caption: Development

development
code_layout
```
