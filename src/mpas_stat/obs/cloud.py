"""Cloud verification of infrared radiances (ABI, AHI), after NCAR's
mpas-jedi-graphics.

Two diagnostics, for O−B and O−F (the background or forecast cloud is
what is being verified; O−A is not used):

Cloud categories (``conditionalVerification`` in mpas-jedi-graphics)
    Every observation is cloudy or clear in the observations and in the
    model, by comparing a cloud fraction with ``cloud.threshold`` (default
    0.2):

    * observed: ``MetaData/cloudAmount`` (0-1; percentages are rescaled);
    * model: the maximum over levels of the GeoVaLs
      ``cloud_area_fraction_in_atmosphere_layer`` (maximum overlap).

    O−B statistics are kept per category: all, observed cloudy / clear,
    and the four joint categories ``Ocloud_Mcloud`` (hit), ``Oclear_Mcloud``
    (false alarm), ``Ocloud_Mclear`` (miss) and ``Oclear_Mclear`` (correct
    negative). Their counts form a 2x2 contingency table, from which
    :func:`contingency_scores` gives FBIAS, POD, FAR, CSI, GSS, PODF, PODN,
    HRATE and ACC, with "cloudy" as the event.

Symmetric cloud impact (Okamoto et al. 2014, QJRMS 140, 1603-1614)
    ``SCI = (abs(BTclr - BTobs) + abs(BTclr - BTbak)) / 2``, with the clear-sky
    brightness temperature BTclr from the ObsDiag variable
    ``brightness_temperature_assuming_clear_sky_<channel>`` (falling back
    to BTbak where missing, as mpas-jedi-graphics does). The standard
    deviation of O−B grows with SCI; binning it by SCI (``cloud.sci_max``,
    ``cloud.sci_width``) shows the error model an all-sky assimilation
    needs, and :func:`fit_ramp` fits the piecewise-linear model that UFO's
    ``ObsErrorModelRamp`` applies.

Each cycle stores counts and first and second moments, so the cycles pool
exactly (:func:`pool`). Inputs: the obsout file, plus ``geoval_*`` and
``ydiags_*`` files next to it (:func:`companion_file`); without them the
model-dependent parts are skipped.
"""
import os

import numpy as np

CATEGORIES = ["all", "Ocloud", "Oclear", "Ocloud_Mcloud", "Oclear_Mcloud",
              "Ocloud_Mclear", "Oclear_Mclear"]
CATEGORY_LABELS = {
    "all": "all", "Ocloud": "obs cloudy", "Oclear": "obs clear",
    "Ocloud_Mcloud": "both cloudy", "Oclear_Mcloud": "model-only cloud",
    "Ocloud_Mclear": "obs-only cloud", "Oclear_Mclear": "both clear",
}
SCORES = ["FBIAS", "POD", "FAR", "CSI", "GSS", "PODF", "PODN", "HRATE", "ACC"]

# per-category / per-SCI-bin result arrays (prefix -> fill value)
_CAT_KEYS = {"cld_cat_count": 0.0, "cld_cat_mean": np.nan, "cld_cat_meansq": np.nan,
             "cld_cat_obs": np.nan, "cld_cat_hofx": np.nan}
_SCI_KEYS = {"cld_sci_count": 0.0, "cld_sci_mean": np.nan, "cld_sci_meansq": np.nan,
             "cld_sci_err": np.nan}
# netCDF names in <diagtype>/<var>/cloud/<domain>/
NC_NAMES = {"cld_cat_count": "CategoryCount", "cld_cat_mean": "CategoryMean",
            "cld_cat_meansq": "CategoryMeanSquare", "cld_cat_obs": "CategoryObsMean",
            "cld_cat_hofx": "CategoryHofXMean", "cld_sci_count": "SCICount",
            "cld_sci_mean": "SCIMean", "cld_sci_meansq": "SCIMeanSquare",
            "cld_sci_err": "SCIObsErrorMean"}

CLRSKY_BT = "brightness_temperature_assuming_clear_sky"
MODEL_CLOUD_FRACTION = "cloud_area_fraction_in_atmosphere_layer"

DEFAULTS = {"threshold": 0.2, "sci_max": 60.0, "sci_width": 2.0, "score_channel": None,
            "min_count": 20, "channels": None, "situations": True,
            "situation_domains": ["global"]}

# cloud situation (common.CLOUD_SITUATIONS) -> joint category
SITUATION_CATEGORY = {"OclrMclr": "Oclear_Mclear", "OcldMclr": "Ocloud_Mclear",
                      "OclrMcld": "Oclear_Mcloud", "OcldMcld": "Ocloud_Mcloud"}
# channels drawn by default: water vapour (8-10) and the clean window (13)
DEFAULT_FIGURE_CHANNELS = [8, 9, 10, 13]


def settings_of(config):
    """The ``cloud`` block of a configuration (``plot_settings.cloud`` or
    top-level ``cloud``) with defaults."""
    user = dict((config.get("plot_settings") or {}).get("cloud") or {})
    user.update(config.get("cloud") or {})
    out = dict(DEFAULTS)
    out.update({k: v for k, v in user.items() if v is not None or k in ("score_channel", "channels")})
    return out


def sci_edges(cfg):
    """SCI bin edges (K) from the ``cloud`` settings."""
    width = float(cfg.get("sci_width", DEFAULTS["sci_width"]))
    top = float(cfg.get("sci_max", DEFAULTS["sci_max"]))
    return np.arange(0.0, top + 0.5 * width, width)


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------

def companion_file(obsout_path, prefix):
    """Path of the ``geoval`` / ``ydiags`` file belonging to an obsout file
    (same directory, ``obsout_`` replaced by ``<prefix>_``, extension .nc4
    or .h5), or None."""
    d, name = os.path.split(obsout_path)
    if not name.startswith("obsout_"):
        return None
    stem = prefix + "_" + os.path.splitext(name)[0][len("obsout_"):]
    for ext in (".nc4", ".h5", ".nc"):
        p = os.path.join(d, stem + ext)
        if os.path.exists(p):
            return p
    return None


def _dataset(f, names):
    """First of ``names`` present in h5py file ``f`` (root or group path)."""
    for n in names:
        if n in f:
            return f[n]
    return None


def _clean(values, lo=-1.0e10, hi=1.0e10):
    v = np.asarray(values, dtype=np.float64)
    return np.where(np.isfinite(v) & (v > lo) & (v < hi), v, np.nan)


def read_cloud_inputs(f, obsout_path, channel_column, channel):
    """Observed cloud fraction, model cloud fraction and clear-sky BT for
    one channel, aligned with the obsout locations (None when absent).

    ``f`` is the open obsout file and ``channel_column`` the column of the
    channel in its 2-D datasets."""
    import h5py
    out = {"cfy": None, "cfx": None, "bt_clear": None}
    cfy = _dataset(f, ["MetaData/cloudAmount"])
    if cfy is not None:
        v = _clean(cfy[:], -1.0, 1.0e3)
        if np.nanmax(v, initial=0.0) > 1.5:          # percent
            v = v / 100.0
        out["cfy"] = v

    geo = companion_file(obsout_path, "geoval")
    if geo is not None:
        with h5py.File(geo, "r") as g:
            ds = _dataset(g, [MODEL_CLOUD_FRACTION, "GeoVaLs/" + MODEL_CLOUD_FRACTION])
            if ds is not None:
                cf = _clean(ds[:], -1.0, 1.0e3)
                cf = cf if cf.ndim == 1 else np.nanmax(np.where(np.isnan(cf), -1.0, cf), axis=1)
                cf = np.where(cf < 0, np.nan, cf)
                if np.nanmax(cf, initial=0.0) > 1.5:
                    cf = cf / 100.0
                out["cfx"] = cf

    name = f"{CLRSKY_BT}_{channel}"
    ds = _dataset(f, [f"ObsDiag/{name}"])
    if ds is None and f"ObsDiag/{CLRSKY_BT}" in f:
        arr = f[f"ObsDiag/{CLRSKY_BT}"]
        ds_vals = arr[:, channel_column] if arr.ndim == 2 else arr[:]
    else:
        ds_vals = ds[:] if ds is not None else None
    if ds_vals is None:
        diag = companion_file(obsout_path, "ydiags")
        if diag is not None:
            with h5py.File(diag, "r") as g:
                d = _dataset(g, [name, "ObsDiag/" + name])
                if d is not None:
                    ds_vals = d[:]
    if ds_vals is not None:
        v = np.asarray(ds_vals, dtype=np.float64)
        out["bt_clear"] = _clean(v.reshape(v.shape[0], -1)[:, 0], 1.0, 1.0e4)
    return out


def symmetric_cloud_impact(bt_obs, bt_bak, bt_clear):
    """Okamoto et al. (2014) SCI; BTclr falls back to BTbak where missing."""
    clr = np.where(np.isfinite(bt_clear), bt_clear, bt_bak)
    return 0.5 * (np.abs(clr - bt_obs) + np.abs(clr - bt_bak))


# --------------------------------------------------------------------------
# Statistics stage
# --------------------------------------------------------------------------

def allocate(results, tags, zero_d_shape, n_sci):
    """Add the cloud result arrays for ``tags`` (shape zero_d + (n,))."""
    for tag in tags:
        for key, fill in _CAT_KEYS.items():
            results[f"{key}_{tag}"] = np.full(zero_d_shape + (len(CATEGORIES),), fill)
        for key, fill in _SCI_KEYS.items():
            results[f"{key}_{tag}"] = np.full(zero_d_shape + (n_sci,), fill)


def category_masks(cfy, cfx, threshold):
    """{category: boolean mask}; joint categories need both fractions."""
    n = cfy.size
    oc, ok_o = cfy > threshold, np.isfinite(cfy)
    masks = {"all": np.ones(n, bool), "Ocloud": ok_o & oc, "Oclear": ok_o & ~oc}
    if cfx is not None:
        mc, ok_m = cfx > threshold, np.isfinite(cfx)
        both = ok_o & ok_m
        masks.update({"Ocloud_Mcloud": both & oc & mc, "Oclear_Mcloud": both & ~oc & mc,
                      "Ocloud_Mclear": both & oc & ~mc, "Oclear_Mclear": both & ~oc & ~mc})
    return masks


def situation_mask(vec, situation, threshold):
    """Boolean mask of one cloud situation ("OclrMclr", ...) for a vector
    with cloud fields; all False when the observed or model cloud
    fraction is missing."""
    cfy, cfx = vec.get("cfy"), vec.get("cfx")
    n = np.asarray(vec["lat"]).size
    if cfy is None or cfx is None:
        return np.zeros(n, bool)
    return category_masks(np.asarray(cfy), np.asarray(cfx), float(threshold))[
        SITUATION_CATEGORY[situation]]


def store(results, tag, idx, iv, vec, qc, cfg):
    """Cloud-category and SCI statistics of one vector and domain."""
    if vec.get("cfy") is None or f"cld_cat_count_{tag}" not in results:
        return
    d = np.asarray(vec["innov"], dtype=np.float64)
    valid = np.isfinite(d) & (np.isfinite(qc) & (qc == 0) if qc is not None else True)
    o = vec.get("bt_obs")
    b = (o - d) if o is not None else None
    base = idx + (iv,)

    masks = category_masks(vec["cfy"], vec.get("cfx"), float(cfg["threshold"]))
    for ic, cat in enumerate(CATEGORIES):
        m = masks.get(cat)
        if m is None:
            continue
        m = m & valid
        n = int(m.sum())
        results[f"cld_cat_count_{tag}"][base + (ic,)] = n
        if n == 0:
            continue
        results[f"cld_cat_mean_{tag}"][base + (ic,)] = d[m].mean()
        results[f"cld_cat_meansq_{tag}"][base + (ic,)] = np.mean(d[m] ** 2)
        if o is not None:
            results[f"cld_cat_obs_{tag}"][base + (ic,)] = np.nanmean(o[m])
            results[f"cld_cat_hofx_{tag}"][base + (ic,)] = np.nanmean(b[m])

    if o is None or vec.get("bt_clear") is None:
        return
    edges = sci_edges(cfg)
    sci = symmetric_cloud_impact(o, b, vec["bt_clear"])
    ok = valid & np.isfinite(sci)
    k = np.clip(np.digitize(sci[ok], edges) - 1, 0, edges.size - 2)   # beyond the top: last bin
    dd = d[ok]
    count = np.bincount(k, minlength=edges.size - 1).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        results[f"cld_sci_count_{tag}"][base] = count
        results[f"cld_sci_mean_{tag}"][base] = np.where(
            count > 0, np.bincount(k, dd, edges.size - 1) / count, np.nan)
        results[f"cld_sci_meansq_{tag}"][base] = np.where(
            count > 0, np.bincount(k, dd * dd, edges.size - 1) / count, np.nan)
        err = vec.get("obserr")
        if err is not None:
            e = np.asarray(err, dtype=np.float64)[ok]
            fe = np.isfinite(e)
            ne = np.bincount(k[fe], minlength=edges.size - 1).astype(float)
            results[f"cld_sci_err_{tag}"][base] = np.where(
                ne > 0, np.bincount(k[fe], e[fe], edges.size - 1) / np.where(ne > 0, ne, 1), np.nan)


def write_group(var_grp, results, diagtype, idx, iv, domains, cfg):
    """Write <var>/cloud/<domain>/ for every domain (nothing when absent)."""
    if f"cld_cat_count_{diagtype}" not in results:
        return
    edges = sci_edges(cfg)
    cgrp = var_grp.createGroup("cloud")
    cgrp.createDimension("nCategories", len(CATEGORIES))
    cgrp.createDimension("nSCIBins", edges.size - 1)
    cgrp.createDimension("nSCIBinEdges", edges.size)
    cgrp.categories = " ".join(CATEGORIES)
    cgrp.threshold = float(cfg["threshold"])
    e = cgrp.createVariable("SCIBinEdges", "f8", ("nSCIBinEdges",))
    e[:] = edges
    e.units = "K"
    for idom, dom in enumerate(domains):
        g = cgrp.createGroup(dom)
        for key, nc_name in NC_NAMES.items():
            dim = "nCategories" if key.startswith("cld_cat") else "nSCIBins"
            v = g.createVariable(nc_name, "f8", (dim,))
            v[:] = results[f"{key}_{diagtype}"][(idx[0], idom) + idx[1:] + (iv,)]


# --------------------------------------------------------------------------
# Graphics stage: pooling, scores, fit
# --------------------------------------------------------------------------

def _read_cloud_groups(ds):
    """{diagtype: {var group: {domain: group dict}}} for every cloud group in ``ds``."""
    out = {}
    for diagtype, dgrp in ds.groups.items():
        for var_group, vgrp in dgrp.groups.items():
            cg = vgrp.groups.get("cloud")
            if cg is None:
                continue
            edges = np.asarray(cg.variables["SCIBinEdges"][:], dtype=np.float64)
            cats = cg.categories.split()
            for dom, g in cg.groups.items():
                d = {name: np.asarray(g.variables[name][:], dtype=np.float64)
                     for name in NC_NAMES.values() if name in g.variables}
                d["edges"], d["categories"] = edges, cats
                out.setdefault(diagtype, {}).setdefault(var_group, {})[dom] = d
    return out


_CACHE = {}
_CACHE_MAX = 256


def _cloud_groups(ncfile):
    """Cached :func:`_read_cloud_groups` of a file, keyed by path and mtime:
    opening a statistics file costs far more than reading its cloud groups,
    and the graphics stage asks for every channel and domain of each file."""
    try:
        key = (os.path.abspath(ncfile), os.path.getmtime(ncfile))
    except OSError:
        return None
    if key not in _CACHE:
        from ..core.ncache import open_nc
        if len(_CACHE) >= _CACHE_MAX:
            _CACHE.pop(next(iter(_CACHE)))
        with open_nc(ncfile) as ds:
            _CACHE[key] = _read_cloud_groups(ds)
    return _CACHE[key]


def read_group(ncfile, diagtype, var_group, domain):
    """{nc name: array, "edges": SCI edges, "categories": [...]} or None."""
    groups = _cloud_groups(ncfile)
    if not groups:
        return None
    return groups.get(diagtype, {}).get(var_group, {}).get(domain)


def pool(groups):
    """Pool per-cycle cloud groups: counts add, means weight by count."""
    groups = [g for g in groups if g]
    if not groups:
        return None
    out = {"edges": groups[0]["edges"], "categories": groups[0]["categories"]}
    for count_name, mean_names in (
            ("CategoryCount", ("CategoryMean", "CategoryMeanSquare", "CategoryObsMean",
                               "CategoryHofXMean")),
            ("SCICount", ("SCIMean", "SCIMeanSquare", "SCIObsErrorMean"))):
        n = sum(np.nan_to_num(g[count_name]) for g in groups)
        out[count_name] = n
        for name in mean_names:
            s = sum(np.where(np.isfinite(g[name]), g[name] * np.nan_to_num(g[count_name]), 0.0)
                    for g in groups)
            w = sum(np.where(np.isfinite(g[name]), np.nan_to_num(g[count_name]), 0.0)
                    for g in groups)
            with np.errstate(invalid="ignore", divide="ignore"):
                out[name] = np.where(w > 0, s / np.where(w > 0, w, 1.0), np.nan)
    return out


def moments_to_stats(count, mean, meansq):
    """(Bias, RMS, STD) from counts and first/second moments."""
    with np.errstate(invalid="ignore"):
        rms = np.sqrt(meansq)
        std = np.sqrt(np.maximum(meansq - mean * mean, 0.0))
    empty = ~(np.asarray(count) > 0)
    return (np.where(empty, np.nan, mean), np.where(empty, np.nan, rms),
            np.where(empty, np.nan, std))


def contingency_scores(hits, false_alarms, misses, negatives):
    """2x2 scores with "cloudy" as the event: hits (both cloudy), false
    alarms (model-only cloud), misses (obs-only cloud) and correct
    negatives (both clear). Same definitions as mpas-jedi-graphics."""
    na, nb, nc, nd = (float(x) for x in (hits, false_alarms, misses, negatives))
    t = na + nb + nc + nd

    def ratio(a, b):
        return a / b if b > 0 else np.nan

    chance = ratio((na + nb) * (na + nc), t)
    return {
        "FBIAS": ratio(na + nb, na + nc), "POD": ratio(na, na + nc),
        "FAR": ratio(nb, na + nb), "CSI": ratio(na, na + nb + nc),
        "GSS": ratio(na - chance, na + nb + nc - chance) if t > 0 else np.nan,
        "PODF": ratio(nb, nb + nd), "PODN": ratio(nd, nb + nd),
        "HRATE": ratio(na, t), "ACC": ratio(na + nd, t),
    }


def scores_from_group(g):
    """Contingency scores from a pooled group's category counts."""
    c = dict(zip(g["categories"], g["CategoryCount"]))
    return contingency_scores(c["Ocloud_Mcloud"], c["Oclear_Mcloud"],
                              c["Ocloud_Mclear"], c["Oclear_Mclear"])


def fit_ramp(centers, std, counts, min_count=20):
    """Fit UFO's ObsErrorModelRamp, err(x) = err0 for x <= x0, err1 for
    x >= x1, linear in between, to the O−B STD binned by SCI (count
    weighted least squares over every bin pair). Returns
    {"x0", "x1", "err0", "err1"} or None with fewer than three usable bins.

    The STD of O−B includes the background error, so err0/err1 are an
    upper bound on the observation error; treat them as a starting point.
    """
    c = np.asarray(centers, float)
    s = np.asarray(std, float)
    w = np.asarray(counts, float)
    ok = np.isfinite(s) & (w >= min_count)
    c, s, w = c[ok], s[ok], w[ok]
    if c.size < 3:
        return None
    best = None
    for i in range(c.size - 1):
        for j in range(i + 1, c.size):
            x0, x1 = c[i], c[j]
            lo, hi = c <= x0, c >= x1
            e0 = np.average(s[lo], weights=w[lo])
            e1 = np.average(s[hi], weights=w[hi])
            model = np.where(lo, e0, np.where(hi, e1, e0 + (e1 - e0) * (c - x0) / (x1 - x0)))
            sse = float(np.sum(w * (s - model) ** 2))
            if best is None or sse < best[0]:
                best = (sse, x0, x1, e0, e1)
    _, x0, x1, e0, e1 = best
    return {"x0": float(x0), "x1": float(x1), "err0": float(e0), "err1": float(e1)}
