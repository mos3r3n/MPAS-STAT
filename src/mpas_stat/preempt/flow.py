"""Flow-dependent covariance localization for preemptive forecasts.

After Brook, Bishop and Protat (2026, arXiv:2611.34977), a variant of
SENCORP (Bishop and Hodyss 2007): the covariance between any two points,
at the same or at different times, is

    P_loc = sqrt(s s^T) o (W W^T)^o3,

with ``s`` the raw ensemble variance and ``W`` the spatially smoothed
members normalized to unit variance. Cubing the smoothed correlation keeps
its sign and removes most sampling noise. Because ``W`` is taken from the
forecast itself at each time, the localization moves and deforms with the
flow.

``P_loc`` is the covariance of a modulated ensemble: all products of three
smoothed members. Products that differ only in order are equal, so
N(N+1)(N+2)/6 of the N^3 are kept, scaled by the root of their
multiplicity. The original N members are updated with the gain form of the
ETKF (Bishop, Whitaker and Lei 2017).
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.spatial import cKDTree

from .weights import EARTH_RADIUS_KM, WeightField, unit_vectors, weight_points

_ROWS = 4096                # rows of the modulated ensemble held at once

# Per-dimension standard deviation of the two-step mesh smoother, as a
# fraction of the smoothing scale; the observation smoother uses the same.
_KERNEL_STD = 0.72
_OBS_LNP_STD = 0.05         # observations smoothed together are at nearly the same level


def unique_triples(n_member):
    """Member indices ``a <= b <= c`` and the root of the number of ordered
    triples each one stands for (1, 3 or 6)."""
    a, b, c = np.meshgrid(*[np.arange(n_member)] * 3, indexing="ij")
    keep = (a <= b) & (b <= c)
    a, b, c = a[keep], b[keep], c[keep]
    count = np.where((a == b) & (b == c), 1, np.where((a == b) | (b == c), 3, 6))
    return a, b, c, np.sqrt(count).astype(np.float32)


def modulate(w, triples):
    """Third-order modulated ensemble of ``w`` (rows, N): (rows, M), with
    ``M M^T`` equal to the element-wise cube of ``w w^T``."""
    a, b, c, root = triples
    return w[:, a] * w[:, b] * w[:, c] * root


def normalize(smoothed, epsilon):
    """Smoothed perturbations (rows, N) with unit variance. ``epsilon``, a
    fraction of the mean smoothed variance, fades out rows without spread."""
    variance = np.sum(smoothed**2, axis=1, keepdims=True)
    floor = epsilon * np.mean(variance) + np.finfo(np.float32).tiny
    return smoothed / np.sqrt(variance + floor)


@dataclass
class FlowWeights:
    """Coefficients of the modulated members: column 0 gives the mean
    increment, the others (absent for a mean-only update) the members'
    perturbation increments."""

    triples: tuple
    coefficients: np.ndarray    # (M, 1 + N) or (M, 1)

    def increments(self, w, sigma):
        """Increments (rows, 1 + N) for normalized members ``w`` (rows, N)
        and raw standard deviation ``sigma`` (rows,)."""
        # Same as modulate(w) @ coefficients, without forming the modulated
        # ensemble: the triples are sorted, so those starting with member a
        # multiply the last columns of the pair products.
        n = w.shape[1]
        n_pair = n * (n + 1) // 2
        coefficients = self.coefficients * self.triples[3][:, None]
        out = np.zeros((len(w), coefficients.shape[1]), np.float32)
        for lo in range(0, len(w), _ROWS):
            rows = slice(lo, lo + _ROWS)
            columns = np.asfortranarray(w[rows])
            pairs = np.empty((len(columns), n_pair), np.float32, order="F")
            start = 0
            for i in range(n):
                np.multiply(columns[:, i:i + 1], columns[:, i:], out=pairs[:, start:start + n - i])
                start += n - i
            stop = 0
            for a in range(n):
                count = (n - a) * (n - a + 1) // 2
                out[rows] += columns[:, a:a + 1] * (pairs[:, n_pair - count:] @ coefficients[stop:stop + count])
                stop += count
        return sigma[:, None] * out


def solve(w_obs, sigma_obs, hofx_pert, departure, error, mean_only=False) -> FlowWeights:
    """Gain-form ETKF with the modulated ensemble, for all observations together.

    Parameters
    ----------
    w_obs : ndarray, shape (nobs, N)
        Normalized smoothed HofX perturbations.
    sigma_obs : ndarray, shape (nobs,)
        Raw ensemble standard deviation of HofX.
    hofx_pert : ndarray, shape (nobs, N)
        Raw HofX perturbations.
    departure, error : ndarray, shape (nobs,)
        Observation minus mean HofX, and observation-error standard deviation.
    """
    n_obs, n_member = w_obs.shape
    triples = unique_triples(n_member)
    n_mod = len(triples[0])
    w_obs = w_obs.astype(np.float32)
    scale = (sigma_obs / error).astype(np.float32)
    rhs = departure[:, None] if mean_only else np.column_stack([departure, hofx_pert])
    rhs = rhs / error[:, None]

    def rows_of_s(rows):
        return scale[rows, None] * modulate(w_obs[rows], triples)

    chunks = [slice(lo, lo + _ROWS) for lo in range(0, n_obs, _ROWS)]
    if n_obs <= n_mod:
        # Eigenvectors in observation space; no modulated ensemble needed.
        gram = (w_obs.astype(np.float64) @ w_obs.T) ** 3 * np.outer(scale, scale)
        right = rhs
    else:
        gram = np.zeros((n_mod, n_mod))
        right = np.zeros((n_mod, rhs.shape[1]))
        for rows in chunks:
            s = rows_of_s(rows)
            gram += s.T @ s
            right += s.T @ rhs[rows]
    gamma, vectors = np.linalg.eigh(gram)
    gamma = np.maximum(gamma, 0.0)[:, None]
    projected = vectors.T @ right
    projected[:, :1] /= gamma + 1.0
    if not mean_only:
        # -(1 - (g+1)^-1/2) / g, written without the division by zero.
        root = np.sqrt(gamma + 1.0)
        projected[:, 1:] *= -1.0 / (root * (root + 1.0))
    result = vectors @ projected
    if n_obs <= n_mod:
        coefficients = np.zeros((n_mod, rhs.shape[1]))
        for rows in chunks:
            coefficients += rows_of_s(rows).T @ result[rows]
    else:
        coefficients = result
    return FlowWeights(triples, coefficients.astype(np.float32))


def smooth_observations(obs, smoothing_km):
    """HofX perturbations averaged over neighbouring observations of the
    same sensor and variable, with a Gaussian kernel as wide as the mesh
    smoother's."""
    if not smoothing_km:
        return obs.hofx_pert
    out = np.empty_like(obs.hofx_pert)
    std = _KERNEL_STD * smoothing_km / EARTH_RADIUS_KM
    for source in np.unique(obs.source):
        rows = np.flatnonzero(obs.source == source)
        lnp = np.where(np.isfinite(obs.lnp[rows]), obs.lnp[rows], 0.0)
        position = np.column_stack([unit_vectors(obs.lat[rows], obs.lon[rows]) / std, lnp / _OBS_LNP_STD])
        tree = cKDTree(position)
        for lo in range(0, len(rows), _ROWS):
            part = slice(lo, lo + _ROWS)
            near = cKDTree(position[part]).sparse_distance_matrix(tree, 3.0, output_type="coo_matrix").tocsr()
            # The point itself has distance 0, which a sparse matrix may drop.
            near.data = np.exp(-0.5 * near.data**2)
            own = np.arange(near.shape[0])
            near = near.tolil()
            near[own, own + lo] = 1.0
            near = near.tocsr()
            total = np.asarray(near.sum(axis=1)).ravel()
            out[rows[part]] = (near @ obs.hofx_pert[rows]) / total[:, None]
    return out


class MeshSmoother:
    """Two-step smoother for mesh fields: averages on points ``smoothing_km``
    apart, interpolated back to the cells. The averages are accumulated
    block by block, so no full field of all members is ever held."""

    def __init__(self, lat, lon, smoothing_km, area=None):
        self.lat, self.lon = lat, lon
        point_lat, point_lon, radius = weight_points(lat, lon, smoothing_km)
        self._points = WeightField(point_lat, point_lon, np.zeros(1), radius,
                                   np.zeros((len(point_lat), 1, 1), np.float32))
        self.area = np.ones(len(lat)) if area is None else np.asarray(area, dtype=np.float64)
        self.n_point = len(point_lat)
        self._total = np.zeros(self.n_point)

    def matrix(self, cells) -> csr_matrix:
        """Interpolation from the points to the cells of a slice."""
        return self._points.horizontal(self.lat[cells], self.lon[cells])

    def accumulate(self, sums, cells, values) -> None:
        """Add one block of ``values`` (ncell, ...) to ``sums`` (npoint, ...)."""
        weight = (diags(self.area[cells]) @ self.matrix(cells)).T.tocsr()
        self._total += np.asarray(weight.sum(axis=1)).ravel()
        sums += (weight @ values.reshape(len(values), -1)).reshape(sums.shape)

    def finish(self, sums):
        """Averages from the accumulated sums."""
        shape = (-1,) + (1,) * (sums.ndim - 1)
        return (sums / np.maximum(self._total, np.finfo(float).tiny).reshape(shape)).astype(np.float32)
