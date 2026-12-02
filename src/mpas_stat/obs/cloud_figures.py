"""Graphics stage of the IR cloud verification (mpas_stat.obs.cloud):
collect and pool the cloud groups of the statistics files, build the
figure jobs and write the tables.

Outputs under ``<graphic_dir>/<sensor>/cloud/``:

* ``cloud_categories_<omb|omf>_<domain>``, ``cloud_categories_lead_omf_<domain>``,
  ``cloud_scores_<omb|omf>_<domain>``, ``sci_<omb|omf>_<domain>`` (figures);
* ``cloud_<sensor>_<cycles>.csv``: bias, RMS, STD, count and mean observed
  and simulated BT per experiment, diagtype, lead, domain, channel and
  category, with the contingency scores;
* ``sci_<sensor>_<cycles>.csv``: the O−B STD per SCI bin.

and, for each experiment, ``<diag_dir>/<exp>/VerifyOBS/ObsErrorEstimates/
sci_ramp_<sensor>_<cycles>.yaml``: the fitted ramp per channel as a UFO
``ObsErrorModelRamp`` filter, for the first domain.
"""
import csv
import os

import numpy as np

from ..core.timeutils import datetime_to_cycle
from ..graphics.plots_cloud import (
    plot_cloud_categories,
    plot_cloud_categories_lead,
    plot_cloud_scores,
    plot_sci,
)
from . import cloud
from .common import (
    generate_cycles,
    generate_forecast_leads,
    nc_group_name,
    obs_diag_file,
    obs_diag_forecast_file,
    resolve_domains,
    resolve_statistics_settings,
    resolve_time_settings,
)
from .experiments import _build_forecast_experiments, _experiments_for_diagtype
from .sensor_config import display_var_names, get_obs_config

__all__ = ["enabled", "collect", "generate_cloud_graphics", "export_cloud_tables"]


def enabled(config, diag_obs):
    """Cloud verification is on and the sensor is a cloud-capable IR imager."""
    return bool(resolve_statistics_settings(config).get("cloud_verification")
                and get_obs_config(diag_obs).cloud)


def _channels(diag_obs):
    raw = get_obs_config(diag_obs).variables
    return list(zip(display_var_names(diag_obs), raw))


def collect(diag_base_dir, exp, diag_obs, cycles, diagtype, domain, lead=None):
    """{display channel: pooled cloud group} for one experiment, diagtype
    and domain over ``cycles`` (init cycles at ``lead`` for O−F)."""
    if lead is None:
        files = [obs_diag_file(diag_base_dir, exp, diag_obs, c) for c in cycles]
    else:
        files = [obs_diag_forecast_file(diag_base_dir, exp, diag_obs, c, lead) for c in cycles]
    out = {}
    for disp, raw in _channels(diag_obs):
        g = cloud.pool([cloud.read_group(f, diagtype, nc_group_name(raw), domain) for f in files])
        if g is not None and np.nansum(g["CategoryCount"]) > 0:
            out[disp] = g
    return out


def _figure_channels(diag_obs, ccfg):
    """Display names of the channels to draw: ``cloud.channels``, else
    DEFAULT_FIGURE_CHANNELS where the sensor has them, else all."""
    chans = _channels(diag_obs)
    want = ccfg.get("channels") or [c for c in cloud.DEFAULT_FIGURE_CHANNELS
                                     if c in [r for _, r in chans]]
    picked = [d for d, r in chans if r in [int(w) for w in want]]
    return picked or [d for d, _ in chans]


def _score_channel(diag_obs, ccfg):
    chans = _channels(diag_obs)
    want = ccfg.get("score_channel")
    raw = [r for _, r in chans]
    if want is None:
        want = 13 if 13 in raw else raw[0]
    return dict((r, d) for d, r in chans).get(int(want), chans[0][0])


def _cfg(config, out_dir, labels, colors):
    return {"paths": {"out_dir": out_dir},
            "figure_format": config["plot_settings"].get("figure_format", "png"),
            "plot_style": config.get("plot_style", {}),
            "cloud": cloud.settings_of(config),
            "experiments": {"labels": labels, "colors": colors}}


def generate_cloud_graphics(config, diag_obs, graphic_out_dir, diag_base_dir):
    """Figure jobs for O−B (cycling) and O−F (forecast) experiments."""
    if not enabled(config, diag_obs):
        return []
    ccfg = cloud.settings_of(config)
    domains = list(resolve_domains(config).keys())
    apply = config["plot_settings"].get("apply_domains") or domains
    domains = [d for d in domains if d in apply]
    chans = _figure_channels(diag_obs, ccfg)
    score_ch = _score_channel(diag_obs, ccfg)
    jobs = []

    names, labels, colors = _experiments_for_diagtype(config, "omb")
    if names:
        start, end, interval = resolve_time_settings(config, diag_obs)
        cycles = generate_cycles(start, end, interval)
        cfg = _cfg(config, graphic_out_dir, labels, colors)
        for dom in domains:
            data = {n: collect(diag_base_dir, n, diag_obs, cycles, "omb", dom) for n in names}
            if not any(data.values()):
                continue
            jobs.append((plot_cloud_categories, (data, chans, labels, colors, "omb", dom, cfg), {}))
            scores = {n: cloud.scores_from_group(data[n][score_ch]) if data[n].get(score_ch) else {}
                      for n in names}
            jobs.append((plot_cloud_scores, (scores, labels, colors, "omb", dom, score_ch, cfg), {}))
            jobs.append((plot_sci, (data, chans, labels, colors, "omb", dom, cfg), {}))

    names, labels, colors, _ = _build_forecast_experiments(config)
    if names and config.get("forecast"):
        start, end, interval = resolve_time_settings(config, diag_obs, for_forecast=True)
        inits = generate_cycles(start, end, interval)
        leads = generate_forecast_leads(config)
        cfg = _cfg(config, graphic_out_dir, labels, colors)
        for dom in domains:
            data = {n: {ld: collect(diag_base_dir, n, diag_obs, inits, "omf", dom, ld) for ld in leads}
                    for n in names}
            if not any(any(v.values()) for v in data.values()):
                continue
            jobs.append((plot_cloud_categories_lead, (data, chans, leads, labels, colors, dom, cfg), {}))
            scores = {n: {ld: cloud.scores_from_group(data[n][ld][score_ch])
                          for ld in leads if data[n][ld].get(score_ch)} for n in names}
            jobs.append((plot_cloud_scores, (scores, labels, colors, "omf", dom, score_ch, cfg),
                         {"leads": leads}))
            # all leads pooled: the error model of the forecast departures
            pooled = {n: {c: cloud.pool([data[n][ld].get(c) for ld in leads])
                          for c in chans}
                      for n in names}
            pooled = {n: {c: g for c, g in v.items() if g} for n, v in pooled.items()}
            jobs.append((plot_sci, (pooled, chans, labels, colors, "omf", dom, cfg), {}))
    return jobs


def _num(x):
    x = float(x)
    return "" if not np.isfinite(x) else f"{x:.6g}"


def export_cloud_tables(config, diag_obs, diag_base_dir, out_dir):
    """Write the cloud CSV tables and per-experiment ramp YAML; returns paths."""
    if not enabled(config, diag_obs):
        return []
    ccfg = cloud.settings_of(config)
    domains = [d for d in resolve_domains(config)
               if d in (config["plot_settings"].get("apply_domains") or list(resolve_domains(config)))]
    names, _, _ = _experiments_for_diagtype(config, "omb")
    start, end, interval = resolve_time_settings(config, diag_obs)
    cycles = generate_cycles(start, end, interval)
    tasks = [(n, "omb", None, cycles) for n in names]
    fnames, _, _, _ = _build_forecast_experiments(config)
    if fnames and config.get("forecast"):
        fs, fe, fi = resolve_time_settings(config, diag_obs, for_forecast=True)
        inits = generate_cycles(fs, fe, fi)
        tasks += [(n, "omf", ld, inits) for n in fnames for ld in generate_forecast_leads(config)]
        if not cycles:
            cycles = inits
    if not tasks or not cycles:
        return []
    tag = f"{datetime_to_cycle(cycles[0])}-{datetime_to_cycle(cycles[-1])}"

    cat_rows, sci_rows, ramps = [], [], {}
    for exp, diag, lead, cyc in tasks:
        for dom in domains:
            data = collect(diag_base_dir, exp, diag_obs, cyc, diag, dom, lead)
            for ch, g in data.items():
                bias, rms, std = cloud.moments_to_stats(g["CategoryCount"], g["CategoryMean"],
                                                        g["CategoryMeanSquare"])
                scores = cloud.scores_from_group(g)
                base = {"experiment": exp, "sensor": diag_obs, "diagtype": diag,
                        "lead": "" if lead is None else int(lead), "domain": dom, "channel": ch}
                for i, cat in enumerate(g["categories"]):
                    cat_rows.append(dict(base, category=cat, count=int(g["CategoryCount"][i]),
                                         bias=_num(bias[i]), rms=_num(rms[i]), std=_num(std[i]),
                                         obs_mean=_num(g["CategoryObsMean"][i]),
                                         hofx_mean=_num(g["CategoryHofXMean"][i]),
                                         **{s: _num(scores[s]) for s in cloud.SCORES}))
                edges = g["edges"]
                _, _, sstd = cloud.moments_to_stats(g["SCICount"], g["SCIMean"], g["SCIMeanSquare"])
                for k in range(edges.size - 1):
                    if g["SCICount"][k] > 0:
                        sci_rows.append(dict(base, sci_lo=_num(edges[k]), sci_hi=_num(edges[k + 1]),
                                             count=int(g["SCICount"][k]), bias=_num(g["SCIMean"][k]),
                                             std=_num(sstd[k]),
                                             assumed_obs_error=_num(g["SCIObsErrorMean"][k])))
                if diag == "omb" and dom == domains[0]:
                    centers = 0.5 * (edges[:-1] + edges[1:])
                    fit = cloud.fit_ramp(centers, sstd, g["SCICount"], int(ccfg["min_count"]))
                    if fit:
                        ramps.setdefault(exp, {})[ch] = fit

    written = []
    if cat_rows:
        os.makedirs(out_dir, exist_ok=True)
        for path, rows in ((os.path.join(out_dir, f"cloud_{diag_obs}_{tag}.csv"), cat_rows),
                           (os.path.join(out_dir, f"sci_{diag_obs}_{tag}.csv"), sci_rows)):
            if rows:
                with open(path, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
                written.append(path)
    for exp, fits in ramps.items():
        written.append(_write_ramp_yaml(diag_base_dir, exp, diag_obs, tag, domains[0], fits))
    return written


def _write_ramp_yaml(diag_base_dir, exp, diag_obs, tag, domain, fits):
    """sci_ramp_<sensor>_<cycles>.yaml: the fitted ramp as a UFO filter."""
    raw_of = dict(_channels(diag_obs))
    chans = [raw_of[c] for c in fits]
    out_dir = os.path.join(diag_base_dir, exp, "VerifyOBS", "ObsErrorEstimates")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"sci_ramp_{diag_obs}_{tag}.yaml")

    def vec(key):
        return "[" + ", ".join(f"{fits[c][key]:.3f}" for c in fits) + "]"

    ch_list = ", ".join(str(c) for c in chans)
    lines = [
        f"# Symmetric-cloud-impact observation-error ramp for {diag_obs}, experiment {exp},",
        f"# cycles {tag}, domain {domain}: fitted to the O−B standard deviation binned by",
        "# SCI (Okamoto et al. 2014), as computed by MPAS-STAT.",
        "# err0/err1 include the background error, so they are an upper bound on the",
        "# observation error: a starting point for tuning, not a final setting.",
        "filter: Perform Action",
        f"filter variables: [{{name: brightnessTemperature, channels: \"{ch_list}\"}}]",
        "action:",
        "  name: assign error",
        "  error function:",
        "    name: ObsFunction/ObsErrorModelRamp",
        f"    channels: \"{ch_list}\"",
        "    options:",
        f"      channels: \"{ch_list}\"",
        "      xvar:",
        "        name: ObsFunction/SymmCldImpactIR",
        f"        channels: \"{ch_list}\"",
        f"      x0: {vec('x0')}",
        f"      x1: {vec('x1')}",
        f"      err0: {vec('err0')}",
        f"      err1: {vec('err1')}",
    ]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return path
