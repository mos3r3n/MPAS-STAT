# 2.9 Cloud verification of infrared radiances

For geostationary infrared imagers (GOES ABI, Himawari AHI), the O−B and
O−F departures are also verified *by cloud*. The approach follows NCAR's
[mpas-jedi-graphics](https://github.com/NCAR/mpas-jedi-graphics): its
conditional verification of ABI brightness temperatures by cloud
fraction, and its all-sky binning by symmetric cloud impact.

Cloud verification answers four questions:

- **Where is the model wrong?** It splits the departures into
  observations where model and observations agree on cloud and those where
  they disagree.
- **How do the usual statistics look in each cloud situation?** Every
  regular statistic and figure is also produced for the four situations,
  next to the all-sky ones.
- **How good are the model clouds?** It scores model cloud occurrence
  against the observed cloud mask.
- **What observation error should all-sky DA assume?** It shows how the
  departures grow with cloud impact, and fits a JEDI error model.

The category tables, scores and SCI binning cover O−B and O−F. The
situation statistics also cover O−A; there the situation is set by the
background cloud, the only model cloud in the files.

## Inputs

| Quantity | Read from |
|---|---|
| Observed and simulated BT | `obsout_<app>_<sensor>.h5` (`ObsValue`, `ombg` or `hofx`) |
| Observed cloud fraction | `MetaData/cloudAmount` in the same file (0–1; percentages are rescaled) |
| Model cloud fraction | `geoval_<app>_<sensor>.nc4`: maximum over levels of `cloud_area_fraction_in_atmosphere_layer` (maximum overlap) |
| Clear-sky BT | `ydiags_<app>_<sensor>.nc4`: `brightness_temperature_assuming_clear_sky_<channel>` (or an `ObsDiag` group in the obsout file) |

The `geoval_*` and `ydiags_*` files sit next to the obsout file, as
MPAS–JEDI writes them when GeoVaLs and ObsDiagnostics output are
requested. Their locations must be in the same order as the obsout file's,
so concatenate all three in the same way. Each part needs only its own
inputs:

- the observed-cloud categories need only `cloudAmount`;
- the joint categories and the scores also need the GeoVaLs;
- the cloud-impact binning also needs the clear-sky BT.

The sensors are registered with `cloud=True` in `sensor_config.py`:
`abi_g16`, `abi_g18`, `abi_g19`, `ahi_himawari8` and `ahi_himawari9`,
channels 7–16. Channels are read through the file's `Channel` coordinate.

## Running it

Add the sensor to `sensors`. Cloud verification is on by default
(`statistics.cloud_verification`; off with `method: legacy`):

```yaml
sensors: [abi_g16]
statistics:
  cloud_verification: true
cloud:
  threshold: 0.2          # cloudy = cloud fraction above this, in obs and model
  sci_width: 2.0          # SCI bin width (K)
  sci_max: 60.0           # last SCI bin edge (K); larger SCI goes in the last bin
  channels: [8, 9, 10, 13]  # channels drawn (default: these, where present); tables have all
  score_channel: 13       # channel whose cloud mask is scored (default 13)
  min_count: 20           # SCI bins with fewer observations are not drawn or fitted
  situations: true        # regular statistics per cloud situation (see below)
  situation_domains: [global]  # domains split into situations
plot_settings:
  write_cloud_tables: true
```

See `examples/obs/13_cloud_verification_abi.yaml`. The statistics files
get a `<diagtype>/channel_<N>/cloud/<domain>/` group. Figures and tables go
to `<graphic_dir>/<sensor>/cloud/`.

## Cloud categories

Each observation is classed by whether the observed and the model cloud
fraction exceed `threshold`:

| | model cloudy | model clear |
|---|---|---|
| **observed cloudy** | both cloudy (hit) | obs-only cloud (miss) |
| **observed clear** | model-only cloud (false alarm) | both clear (correct negative) |

`cloud_categories_omb_<domain>` shows, for every channel, the mean and
RMS of O−B and the count in each category, with one bar per experiment.
How to read it:

- **Both clear:** the clear-sky departures; they should look like a
  clear-sky radiance assimilation.
- **Model-only cloud:** large positive O−B, because the model's cloud is
  colder than the clear scene observed.
- **Obs-only cloud:** large negative O−B.

A better model puts more observations in the agreeing categories, and the
`all` RMS drops with them. For O−F,
`cloud_categories_lead_omf_<domain>` shows the RMS against lead in the
`all`, both-cloudy and both-clear categories.

## Statistics by cloud situation

The regular statistics (count, bias, RMS, STD and the rest of §2.3) are
also computed separately for each cloud situation. The all-sky statistics
are kept as they are.

| Situation | Observed | Model |
|---|---|---|
| `OclrMclr` | clear | clear |
| `OcldMclr` | cloudy | clear |
| `OclrMcld` | clear | cloudy |
| `OcldMcld` | cloudy | cloudy |

Each situation is a domain named `<domain>_<situation>`, for every domain
in `cloud.situation_domains` (default `[global]`). For example,
`global_OcldMclr` holds the observations inside `global` that are cloudy
in the observations and clear in the model. The four situations partition
their domain: their counts add up to the all-sky count, apart from
observations without a cloud fraction.

Because they are domains, they reach every output that loops over
domains:

- time series and statistics tables (`time_series_RMS_global_OclrMclr`);
- the latitude profile, stored as `lat_bin_profile_<situation>` next to
  `lat_bin_profile`, with its profile, difference, time–latitude and
  normalized-departure figures;
- channel correlation and error-consistency diagnostics;
- O−F lead-time figures.

Situations apply to cloud-capable sensors only; other sensors in the same
run keep the plain domain list. Set `cloud.situations: false` to switch
them off. Each situation adds one domain per channel, so the statistics
files and the figure count grow by about four times the
`situation_domains` count.

## Cloud-mask scores

The four joint counts form a 2×2 contingency table, with "cloudy" as the
event. They are pooled over cycles by adding the counts.
`cloud_scores_<omb|omf>_<domain>` shows the scores of the `score_channel`
mask: bars for O−B, lines against lead for O−F.

| Score | Definition | Perfect |
|---|---|---|
| FBIAS | (hits + false alarms) / (hits + misses) | 1 |
| POD | hits / (hits + misses) | 1 |
| FAR | false alarms / (hits + false alarms) | 0 |
| CSI | hits / (hits + misses + false alarms) | 1 |
| GSS | (hits − chance) / (hits + misses + false alarms − chance) | 1 |
| PODF | false alarms / (false alarms + correct negatives) | 0 |
| PODN | correct negatives / (false alarms + correct negatives) | 1 |
| HRATE | hits / total | — |
| ACC | (hits + correct negatives) / total | 1 |

Here chance = (hits + false alarms)(hits + misses) / total. The
definitions are those of mpas-jedi-graphics.

## Symmetric cloud impact

The symmetric cloud impact (Okamoto et al. 2014),

```{math}
\mathrm{SCI} = \tfrac12\left(|BT_{clr} - BT_{obs}| + |BT_{clr} - BT_{bak}|\right),
```

measures how cloudy a scene is in the observations and the model together.
Where the clear-sky BT is missing, BT_bak is used, as mpas-jedi-graphics
does. In all-sky radiance assimilation the O−B spread grows with SCI.

`sci_<omb|omf>_<domain>` shows the following against SCI:
- the O−B standard deviation (solid);
- the mean assumed observation error (dashed);
- a fitted ramp (dotted);
- the number of observations per bin (grey, right axis).

The figure shows whether the assumed error follows the actual departures.

The ramp is UFO's `ObsErrorModelRamp`:
- err0 below x0;
- err1 above x1;
- linear in between.

It is fitted by count-weighted least squares to the O−B standard
deviation. It is written per channel as a ready-to-edit UFO filter to
`<diag_dir>/<exp>/VerifyOBS/ObsErrorEstimates/sci_ramp_<sensor>_<cycles>.yaml`,
using the first domain and O−B. The x variable is
`ObsFunction/SymmCldImpactIR`.

```{admonition} A starting point, not a setting
:class: warning
The O−B standard deviation includes the background error, so the fitted
err0 and err1 are upper bounds on the observation error. Treat the ramp as
a first guess to tune, for example with the Desroziers diagnostics of §5.6
in SCI bins. Check the filter syntax against your UFO version.
```

## Tables

`<graphic_dir>/<sensor>/cloud/` holds:

- `cloud_<sensor>_<cycles>.csv`: per experiment, diagtype, lead, domain,
  channel and category:
  - count, bias, RMS and STD;
  - mean observed and simulated BT;
  - the nine cloud-mask scores.
- `sci_<sensor>_<cycles>.csv`: count, bias, STD and mean assumed error per
  SCI bin.

## Not included yet

mpas-jedi-graphics also has:

- a 4×4 table by cloud layer (low, middle, high), which needs the observed
  cloud-top pressure from a separate ABI product;
- the asymmetric cloud impact of Minamide and Zhang;
- PDFs of observed against simulated BT.

Latitude–longitude maps are drawn for all-sky only; they are not split by
situation.

These can be added on request.
