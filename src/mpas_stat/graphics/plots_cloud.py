"""Figures of the IR cloud verification (see mpas_stat.obs.cloud).

  plot_cloud_categories    O−B (O−F) bias, RMS and count per cloud category
                           (both cloudy, model-only cloud, obs-only cloud,
                           both clear, all), one row per channel, bars per
                           experiment
  plot_cloud_categories_lead
                           O−F RMS against lead in the "all", "both cloudy"
                           and "both clear" categories
  plot_cloud_scores        cloudy/clear contingency scores per experiment
                           (bars), or against lead for O−F (lines)
  plot_sci                 STD of O−B against symmetric cloud impact, with
                           the mean assumed observation error and the
                           fitted ObsErrorModelRamp, and the sample size
"""
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from ..obs.cloud import CATEGORY_LABELS, SCORES, fit_ramp, moments_to_stats
from .style import _save_fig, _section_out_dir, _title_with_panel, apply_pub_style

__all__ = ["plot_cloud_categories", "plot_cloud_categories_lead", "plot_cloud_scores",
           "plot_sci", "SHOWN_CATEGORIES"]

SHOWN_CATEGORIES = ["Ocloud_Mcloud", "Oclear_Mcloud", "Ocloud_Mclear", "Oclear_Mclear", "all"]


def _legend(fig, labels, colors, extra=()):
    handles = [Line2D([0], [0], color=c, lw=6, label=lab) for lab, c in zip(labels, colors)]
    fig.legend(handles=list(handles) + list(extra), loc="upper center",
               ncol=len(handles) + len(extra), frameon=False, bbox_to_anchor=(0.5, 1.0))


def _stats_of(group):
    bias, rms, std = moments_to_stats(group["CategoryCount"], group["CategoryMean"],
                                      group["CategoryMeanSquare"])
    idx = [group["categories"].index(c) for c in SHOWN_CATEGORIES]
    return (np.asarray(bias)[idx], np.asarray(rms)[idx],
            np.asarray(group["CategoryCount"])[idx])


def plot_cloud_categories(data, channels, labels, colors, diag, domain, cfg):
    """data[exp][channel] = pooled cloud group. Rows: channels; columns:
    bias, RMS and count of the departures per cloud category."""
    apply_pub_style(cfg)
    exps = [e for e in data if data[e]]
    chans = [c for c in channels if any(data[e].get(c) for e in exps)]
    if not chans:
        return
    fig, axs = plt.subplots(len(chans), 3, figsize=(13.0, 2.6 * len(chans) + 0.8), squeeze=False)
    x = np.arange(len(SHOWN_CATEGORIES))
    width = 0.8 / max(1, len(exps))
    sign = "O−F" if diag == "omf" else ("O−A" if diag == "oma" else "O−B")
    for ir, ch in enumerate(chans):
        for ie, exp in enumerate(exps):
            g = data[exp].get(ch)
            if not g:
                continue
            bias, rms, count = _stats_of(g)
            for ic, vals in enumerate((bias, rms, count)):
                axs[ir, ic].bar(x + (ie - (len(exps) - 1) / 2) * width, vals, width,
                                color=colors[ie % len(colors)])
        for ic, name in enumerate((f"mean {sign} (K)", f"rms {sign} (K)", "count")):
            ax = axs[ir, ic]
            ax.set_title(_title_with_panel(ir * 3 + ic, f"{ch}: {name}"), fontsize=9)
            ax.set_xticks(x)
            ax.set_xticklabels([CATEGORY_LABELS[c] for c in SHOWN_CATEGORIES] if ir == len(chans) - 1
                               else [""] * len(x), rotation=30, ha="right", fontsize=8)
            ax.axhline(0, color="0.4", lw=0.6)
            ax.grid(axis="y", alpha=0.3)
    _legend(fig, [labels[i] for i, e in enumerate(data) if data[e]], colors)
    fig.suptitle(f"{sign} by cloud category ({domain}): cloudy = cloud fraction > "
                 f"{cfg['cloud']['threshold']:g}", y=1.01, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save_fig(fig, os.path.join(_section_out_dir(cfg, "cloud"), f"cloud_categories_{diag}_{domain}"), cfg)


def plot_cloud_categories_lead(data, channels, leads, labels, colors, domain, cfg):
    """O−F: data[exp][lead][channel] = pooled group. RMS against lead for the
    "all", "both cloudy" and "both clear" categories, one row per channel."""
    apply_pub_style(cfg)
    cats = ["all", "Ocloud_Mcloud", "Oclear_Mclear"]
    exps = [e for e in data if any(data[e].get(ld) for ld in leads)]
    chans = [c for c in channels if any((data[e].get(ld) or {}).get(c) for e in exps for ld in leads)]
    if not chans:
        return
    fig, axs = plt.subplots(len(chans), len(cats), figsize=(12.0, 2.6 * len(chans) + 0.8),
                            squeeze=False, sharex=True)
    for ir, ch in enumerate(chans):
        for ic, cat in enumerate(cats):
            ax = axs[ir, ic]
            for ie, exp in enumerate(exps):
                ys = []
                for ld in leads:
                    g = (data[exp].get(ld) or {}).get(ch)
                    if not g:
                        ys.append(np.nan)
                        continue
                    i = g["categories"].index(cat)
                    _, rms, _ = moments_to_stats(g["CategoryCount"][i:i + 1], g["CategoryMean"][i:i + 1],
                                                 g["CategoryMeanSquare"][i:i + 1])
                    ys.append(rms[0])
                ax.plot(leads, ys, "-o", color=colors[ie % len(colors)], ms=3)
            ax.set_title(_title_with_panel(ir * len(cats) + ic, f"{ch}: {CATEGORY_LABELS[cat]}"),
                         fontsize=9)
            ax.grid(alpha=0.3)
            if ic == 0:
                ax.set_ylabel("rms O−F (K)")
            if ir == len(chans) - 1:
                ax.set_xlabel("Forecast lead time (h)")
    _legend(fig, [labels[i] for i, e in enumerate(data) if e in exps], colors)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save_fig(fig, os.path.join(_section_out_dir(cfg, "cloud"), f"cloud_categories_lead_omf_{domain}"), cfg)


def plot_cloud_scores(scores, labels, colors, diag, domain, channel, cfg, leads=None):
    """Cloudy/clear contingency scores. scores[exp] = {score: value}
    (cycling, bars) or {lead: {score: value}} (O−F with ``leads``, lines)."""
    apply_pub_style(cfg)
    exps = [e for e in scores if scores[e]]
    if not exps:
        return
    perfect = {"FBIAS": 1, "POD": 1, "FAR": 0, "CSI": 1, "GSS": 1, "PODF": 0, "PODN": 1,
               "ACC": 1}
    if leads is None:
        fig, ax = plt.subplots(figsize=(10.0, 4.0))
        x = np.arange(len(SCORES))
        width = 0.8 / len(exps)
        for ie, exp in enumerate(exps):
            ax.bar(x + (ie - (len(exps) - 1) / 2) * width, [scores[exp].get(s, np.nan) for s in SCORES],
                   width, color=colors[ie % len(colors)])
        for i, s in enumerate(SCORES):
            if s in perfect:
                ax.plot([i - 0.45, i + 0.45], [perfect[s]] * 2, color="0.3", lw=1, ls="--")
        ax.set_xticks(x)
        ax.set_xticklabels(SCORES)
        ax.set_ylabel("score")
        ax.grid(axis="y", alpha=0.3)
    else:
        nc = 3
        nr = int(np.ceil(len(SCORES) / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(11.0, 2.6 * nr + 0.6), squeeze=False, sharex=True)
        for k, s in enumerate(SCORES):
            ax = axs.flat[k]
            for ie, exp in enumerate(exps):
                ax.plot(leads, [(scores[exp].get(ld) or {}).get(s, np.nan) for ld in leads], "-o",
                        color=colors[ie % len(colors)], ms=3)
            if s in perfect:
                ax.axhline(perfect[s], color="0.3", lw=0.8, ls="--")
            ax.set_title(_title_with_panel(k, s), fontsize=9)
            ax.grid(alpha=0.3)
            if k // nc == nr - 1:
                ax.set_xlabel("Forecast lead time (h)")
    _legend(fig, [labels[i] for i, e in enumerate(scores) if e in exps], colors,
            [Line2D([0], [0], color="0.3", ls="--", label="perfect")])
    fig.suptitle(f"Cloudy/clear contingency scores ({diag.upper()}, {domain}, {channel}): "
                 f"event = cloud fraction > {cfg['cloud']['threshold']:g} in obs and model",
                 y=1.04 if leads is None else 1.02, fontsize=10)
    fig.tight_layout()
    _save_fig(fig, os.path.join(_section_out_dir(cfg, "cloud"), f"cloud_scores_{diag}_{domain}"), cfg)


def plot_sci(data, channels, labels, colors, diag, domain, cfg):
    """data[exp][channel] = pooled group: STD of the departures against
    symmetric cloud impact, the mean assumed observation error (dashed)
    and the fitted ramp (dotted); grey bars: sample size (right axis)."""
    apply_pub_style(cfg)
    exps = [e for e in data if data[e]]
    chans = [c for c in channels if any(data[e].get(c) for e in exps)]
    if not chans:
        return
    ncol = int(np.ceil(np.sqrt(len(chans))))
    nrow = int(np.ceil(len(chans) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 3.4 * nrow + 0.6), squeeze=False)
    for k in range(len(chans), nrow * ncol):
        axs.flat[k].set_visible(False)
    min_count = int(cfg["cloud"].get("min_count", 20))
    sign = "O−F" if diag == "omf" else "O−B"
    for k, ch in enumerate(chans):
        ax = axs.flat[k]
        axn = ax.twinx()
        for ie, exp in enumerate(exps):
            g = data[exp].get(ch)
            if not g:
                continue
            edges = g["edges"]
            centers = 0.5 * (edges[:-1] + edges[1:])
            count = g["SCICount"]
            _, _, std = moments_to_stats(count, g["SCIMean"], g["SCIMeanSquare"])
            std = np.where(count >= min_count, std, np.nan)
            c = colors[ie % len(colors)]
            ax.plot(centers, std, "-", color=c, lw=1.8)
            if np.any(np.isfinite(g["SCIObsErrorMean"])):
                ax.plot(centers, np.where(count >= min_count, g["SCIObsErrorMean"], np.nan), "--",
                        color=c, lw=1.2)
            fit = fit_ramp(centers, std, count, min_count)
            if fit:
                xs = np.array([0, fit["x0"], fit["x1"], edges[-1]])
                ys = np.array([fit["err0"], fit["err0"], fit["err1"], fit["err1"]])
                ax.plot(xs, ys, ":", color=c, lw=1.4)
            if ie == 0:
                axn.bar(centers, count, width=0.9 * np.diff(edges), color="0.85", zorder=0)
        top = [g["edges"][1:][g["SCICount"] >= min_count].max()
               for g in (data[e].get(ch) for e in exps) if g and np.any(g["SCICount"] >= min_count)]
        if top:
            ax.set_xlim(0, max(top) * 1.05)
        ax.set_zorder(axn.get_zorder() + 1)
        ax.patch.set_visible(False)
        axn.set_yscale("log")
        axn.set_ylabel("count", color="0.5", fontsize=8)
        axn.tick_params(axis="y", colors="0.5", labelsize=7)
        ax.set_title(_title_with_panel(k, f"{ch} (K)"))
        ax.set_xlabel("symmetric cloud impact (K)")
        ax.set_ylabel(f"STD {sign} (K)")
        ax.grid(alpha=0.3)
    extra = [Line2D([0], [0], color="k", ls="--", label="assumed σo"),
             Line2D([0], [0], color="k", ls=":", label="fitted ramp")]
    _legend(fig, [labels[i] for i, e in enumerate(data) if data[e]], colors, extra)
    fig.suptitle(f"{sign} standard deviation against symmetric cloud impact (Okamoto et al. 2014), "
                 f"{domain}", y=1.03, fontsize=11)
    fig.tight_layout()
    _save_fig(fig, os.path.join(_section_out_dir(cfg, "cloud"), f"sci_{diag}_{domain}"), cfg)
