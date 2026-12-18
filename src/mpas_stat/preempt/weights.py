"""Local ensemble transform (LETKF) weights on a coarse grid, and their
interpolation to mesh cells.

The update of member ``j`` is a linear combination of the prior members,

    x_a[j] = x[j] + sum_i x'[i] * D[i, j],     D = w_mean 1^T + W - I,

where ``w_mean`` and ``W`` (Hunt et al. 2007) depend only on the
observations and on the members' HofX at the observation time. ``D`` can
therefore be applied to the members' state at any later time. It varies
smoothly in space, so it is computed on a coarse grid and interpolated
(Yang et al. 2009). ``D`` is zero where no observation is in range.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

EARTH_RADIUS_KM = 6371.229


def gaspari_cohn(distance, cutoff):
    """Gaspari-Cohn (1999, eq. 4.10) correlation, zero beyond ``cutoff``."""
    r = np.abs(np.asarray(distance, dtype=np.float64)) / (0.5 * np.asarray(cutoff, dtype=np.float64))
    near = 1.0 + r**2 * (-5.0 / 3.0 + r * (5.0 / 8.0 + r * (0.5 - 0.25 * r)))
    safe = np.maximum(r, 1.0)
    far = 4.0 + safe * (-5.0 + safe * (5.0 / 3.0 + safe * (5.0 / 8.0 + safe * (-0.5 + safe / 12.0)))) \
        - 2.0 / (3.0 * safe)
    return np.where(r <= 1.0, near, np.where(r < 2.0, np.maximum(far, 0.0), 0.0))


def unit_vectors(lat, lon):
    """Unit vectors (n, 3) of points given in degrees."""
    lat, lon = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def _chord(km):
    """Chord length on the unit sphere of a great-circle distance."""
    return 2.0 * np.sin(0.5 * np.minimum(np.asarray(km) / EARTH_RADIUS_KM, np.pi))


def _arc_km(chord):
    """Great-circle distance of a chord length on the unit sphere."""
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.clip(0.5 * np.asarray(chord), 0.0, 1.0))


def local_transform(hofx_pert, departure, rinv, rtpp=0.0, mean_only=False):
    """``D`` for a batch of local analyses sharing the same observations.

    Parameters
    ----------
    hofx_pert : ndarray, shape (nobs, N)
        HofX perturbations from the ensemble mean.
    departure : ndarray, shape (nobs,)
        Observation minus ensemble-mean HofX.
    rinv : ndarray, shape (nbatch, nobs)
        Localization times inverse observation-error variance.
    rtpp : float
        Relaxation of the perturbation weights to the identity.
    mean_only : bool
        Return only the mean weights, shape (nbatch, N).

    Returns
    -------
    ndarray, shape (nbatch, N, N), or (nbatch, N) with ``mean_only``.
    """
    n_member = hofx_pert.shape[1]
    c = rinv[:, None, :] * hofx_pert.T[None, :, :]
    a = c @ hofx_pert
    diag = np.arange(n_member)
    a[:, diag, diag] += n_member - 1.0
    eigval, eigvec = np.linalg.eigh(a)
    eigval = np.maximum(eigval, n_member - 1.0)
    projected = np.einsum("bji,bj->bi", eigvec, c @ departure) / eigval
    w_mean = np.einsum("bij,bj->bi", eigvec, projected)
    if mean_only:
        return w_mean
    root = np.sqrt((n_member - 1.0) / eigval)
    d = (eigvec * root[:, None, :]) @ np.swapaxes(eigvec, 1, 2)
    d[:, diag, diag] -= 1.0
    d *= 1.0 - rtpp
    return d + w_mean[:, :, None]


def weight_points(lat, lon, spacing_km):
    """Quasi-uniform (Fibonacci) points around the mesh cells.

    Returns ``(lat, lon, radius_km)``; every cell has several points within
    ``radius_km``. ``spacing_km`` 0 returns the cells and radius 0.
    """
    lat, lon = np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)
    if not spacing_km:
        return lat.copy(), lon.copy(), 0.0
    radius = 1.6 * spacing_km
    n = max(64, int(np.ceil(4.0 * np.pi * (EARTH_RADIUS_KM / spacing_km) ** 2)))
    # Only the latitude band of the mesh, so that fine spacings stay cheap.
    margin = np.degrees(radius / EARTH_RADIUS_KM)
    z_low = np.sin(np.radians(max(lat.min() - margin, -90.0)))
    z_high = np.sin(np.radians(min(lat.max() + margin, 90.0)))
    i = np.arange(max(0, int(np.floor((1.0 - z_high) * n / 2.0 - 0.5))),
                  min(n, int(np.ceil((1.0 - z_low) * n / 2.0 + 0.5))), dtype=np.float64)
    point_lat = np.degrees(np.arcsin(np.clip(1.0 - (2.0 * i + 1.0) / n, -1.0, 1.0)))
    point_lon = (np.degrees(i * np.pi * (3.0 - np.sqrt(5.0))) + 180.0) % 360.0 - 180.0
    distance, _ = cKDTree(unit_vectors(lat, lon)).query(unit_vectors(point_lat, point_lon))
    keep = distance <= _chord(radius)
    return point_lat[keep], point_lon[keep], radius


def weight_levels(lnp_obs, cutoff, spacing):
    """Levels in ln(pressure) covering every vertically localized
    observation plus its cutoff; one level without vertical localization.
    Values are held constant beyond the ends."""
    active = np.isfinite(lnp_obs) & (cutoff > 0)
    if not np.any(active):
        return np.zeros(1)
    low = np.min(lnp_obs[active] - cutoff[active])
    high = np.max(lnp_obs[active] + cutoff[active])
    step = spacing or 0.25 * float(np.min(cutoff[active]))
    return np.linspace(low, high, int(np.ceil((high - low) / step)) + 1)


def upstream(lat, lon, u, v, hours):
    """Positions (degrees) that a wind ``u``, ``v`` (m/s) reaches the given points from."""
    lat_r, lon_r = np.radians(lat), np.radians(lon)
    east = np.stack([-np.sin(lon_r), np.cos(lon_r), np.zeros_like(lon_r)], axis=-1)
    north = np.stack([-np.sin(lat_r) * np.cos(lon_r), -np.sin(lat_r) * np.sin(lon_r), np.cos(lat_r)], axis=-1)
    speed = np.hypot(u, v)
    angle = speed * hours * 3.6 / EARTH_RADIUS_KM
    direction = -(u[..., None] * east + v[..., None] * north) / np.maximum(speed, 1e-12)[..., None]
    xyz = np.cos(angle)[..., None] * unit_vectors(lat, lon) + np.sin(angle)[..., None] * direction
    return np.degrees(np.arcsin(np.clip(xyz[..., 2], -1.0, 1.0))), np.degrees(np.arctan2(xyz[..., 1], xyz[..., 0]))


@dataclass
class WeightField:
    """``D`` on the weight grid, with its interpolation to any point."""

    lat: np.ndarray
    lon: np.ndarray
    levels: np.ndarray          # ln(pressure in hPa), increasing
    radius_km: float            # interpolation radius; 0 = nearest point
    values: np.ndarray          # (npoint, nlevel, N, N) or (npoint, nlevel, N), float32

    def horizontal(self, lat, lon):
        """Sparse (ntarget, npoint) interpolation matrix: smooth, compact,
        rows sum to one."""
        tree = cKDTree(unit_vectors(self.lat, self.lon))
        target = unit_vectors(lat, lon)
        shape = (len(target), len(self.lat))
        nearest_distance, nearest = tree.query(target)
        if not self.radius_km:
            return csr_matrix((np.ones(shape[0], np.float32), (np.arange(shape[0]), nearest)), shape=shape)
        hits = tree.query_ball_point(target, _chord(self.radius_km))
        counts = np.array([len(h) for h in hits])
        rows = np.repeat(np.arange(shape[0]), counts)
        cols = np.concatenate([np.asarray(h, dtype=np.int64) for h in hits]) if counts.sum() else rows
        distance = _arc_km(np.linalg.norm(target[rows] - unit_vectors(self.lat[cols], self.lon[cols]), axis=1))
        w = np.maximum(1.0 - distance / self.radius_km, 0.0) ** 2
        total = np.bincount(rows, w, minlength=shape[0])
        # A target outside the weight grid (an observation outside the mesh)
        # takes the nearest point.
        lone = np.flatnonzero(total <= 0.0)
        keep = total[rows] > 0.0
        w = np.concatenate([w[keep] / total[rows[keep]], np.ones(len(lone))])
        rows = np.concatenate([rows[keep], lone])
        cols = np.concatenate([cols[keep], nearest[lone]])
        return csr_matrix((w.astype(np.float32), (rows, cols)), shape=shape)

    def at(self, matrix, lnp):
        """Interpolated ``D`` for rows of :meth:`horizontal` at ``lnp``
        (ntarget, nz); shape (ntarget, nz) + ``D``'s own."""
        n_level, member_shape = self.values.shape[1], self.values.shape[2:]
        columns = (matrix @ self.values.reshape(self.values.shape[0], -1)).reshape(
            (matrix.shape[0], n_level) + member_shape)
        rows = np.arange(matrix.shape[0])[:, None]
        if n_level == 1:
            return columns[rows, np.zeros(lnp.shape, dtype=np.int64)]
        position = (np.clip(lnp, self.levels[0], self.levels[-1]) - self.levels[0]) \
            / (self.levels[1] - self.levels[0])
        k = np.minimum(position.astype(np.int64), n_level - 2)
        f = (position - k).astype(np.float32).reshape(k.shape + (1,) * len(member_shape))
        return (1.0 - f) * columns[rows, k] + f * columns[rows, k + 1]


def compute_weights(obs, lat, lon, levels, radius_km=0.0, rtpp=0.0, mean_only=False,
                    center_lat: Optional[np.ndarray] = None, center_lon: Optional[np.ndarray] = None,
                    n_threads=1) -> WeightField:
    """Solve one local analysis per weight point and level.

    ``obs`` is a :class:`mpas_stat.preempt.observations.ObsVector`.
    ``center_lat``/``center_lon`` (npoint, nlevel) move the centre of the
    localization away from the point itself (see :func:`upstream`).
    """
    n_point, n_level, n_member = len(lat), len(levels), obs.hofx_pert.shape[1]
    values = np.zeros((n_point, n_level) + ((n_member,) if mean_only else (n_member, n_member)), np.float32)
    obs_xyz = unit_vectors(obs.lat, obs.lon)
    tree = cKDTree(obs_xyz)
    unlimited = bool(np.any(obs.h_cutoff <= 0))
    reach = 2.1 if unlimited else float(_chord(obs.h_cutoff.max()))

    # (nlevel, nobs) vertical localization; 1 for observations without a level.
    v_loc = np.ones((n_level, len(obs.lat)))
    active = np.isfinite(obs.lnp) & (obs.v_cutoff > 0)
    v_loc[:, active] = gaspari_cohn(levels[:, None] - obs.lnp[None, active], obs.v_cutoff[None, active])
    moved = center_lat is not None
    base = unit_vectors(lat, lon)

    def rho_h(xyz, idx):
        distance = _arc_km(np.linalg.norm(obs_xyz[idx] - xyz, axis=1))
        cutoff = obs.h_cutoff[idx]
        return np.where(cutoff > 0, gaspari_cohn(distance, np.where(cutoff > 0, cutoff, 1.0)), 1.0)

    def solve(p, level_idx, xyz):
        idx = np.asarray(tree.query_ball_point(xyz, reach), dtype=np.int64)
        if idx.size == 0:
            return
        rho = rho_h(xyz, idx)[None, :] * v_loc[np.ix_(level_idx, idx)]
        used = np.any(rho > 1e-6, axis=0)
        filled = np.any(rho > 1e-6, axis=1)
        if not np.any(used):
            return
        idx, rho = idx[used], rho[np.ix_(filled, used)]
        values[p, level_idx[filled]] = local_transform(
            obs.hofx_pert[idx], obs.departure[idx], rho / obs.error[idx] ** 2, rtpp, mean_only)

    def one_point(p):
        if moved:
            centers = unit_vectors(center_lat[p], center_lon[p])
            for k in range(n_level):
                solve(p, np.array([k]), centers[k])
        else:
            solve(p, np.arange(n_level), base[p])

    with ThreadPoolExecutor(max_workers=max(1, n_threads)) as pool:
        for _ in pool.map(one_point, range(n_point)):
            pass
    return WeightField(np.asarray(lat), np.asarray(lon), np.asarray(levels), radius_km, values)
