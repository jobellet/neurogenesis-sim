"""Receptive fields: where in its input space each cell is driven from (NumPy).

The input is a matrix of responses, one row per stimulus and one column per cell, with the position of every stimulus. The
rows may be input cells and the responses synaptic weights (`wiring_matrix`: the anatomical field), or spots of light and
spike counts (the functional field, `spot_stimuli`). Only positive responses count; subtract a baseline first if there is
one. Measures are moments of the response-weighted positions, exact for a Gaussian field of any size, with no fit.

Cost O(stimuli x cells). Fields cut off by the edge of the input sheet are measured as they are, so they look smaller and
shifted inwards.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np


def field_moments(stimuli, responses, min_stimuli: int = 3) -> Dict[str, np.ndarray]:
    """Moments of the receptive field of every cell. `stimuli` (S, D) positions with D = 1, 2 or 3; `responses` (S, cells).

    Returns `centre` (cells, D); `size`, the s.d. of the field averaged over the axes (the sigma of an isotropic Gaussian);
    `elongation`, the longest over the shortest s.d. (1 = round; nan for D = 1 or a field on a line); `orientation`, the
    angle of the long axis in [0, pi) radians (D = 2, else nan); `stimuli`, the number of effective stimuli. nan for a cell with
    fewer than `min_stimuli` of them."""
    x = np.asarray(stimuli, np.float64)
    x = x[:, None] if x.ndim == 1 else x
    r = np.maximum(np.asarray(responses, np.float64), 0.0)
    if r.ndim != 2 or len(r) != len(x):
        raise ValueError(f"field_moments: responses must have shape ({len(x)}, cells), got {r.shape}")
    dims, cells = x.shape[1], r.shape[1]
    used = np.count_nonzero(r, axis=0)
    ok = used >= max(1, int(min_stimuli))
    centre, size = np.full((cells, dims), np.nan), np.full(cells, np.nan)
    elongation, orientation = np.full(cells, np.nan), np.full(cells, np.nan)
    if ok.any():
        w = r[:, ok] / r[:, ok].sum(0)
        c = w.T @ x
        cov = np.einsum("sk,sa,sb->kab", w, x, x) - c[:, :, None] * c[:, None, :]
        lam, vec = np.linalg.eigh(cov)
        lam = np.maximum(lam, 0.0)
        centre[ok], size[ok] = c, np.sqrt(lam.mean(1))
        if dims > 1:
            thin = lam[:, 0] <= 1e-9 * lam[:, -1]
            elongation[ok] = np.where(thin, np.nan, np.sqrt(lam[:, -1] / np.where(thin, 1.0, lam[:, 0])))
        if dims == 2:
            orientation[ok] = np.arctan2(vec[:, 1, 1], vec[:, 0, 1]) % np.pi
    return dict(centre=centre, size=size, elongation=elongation, orientation=orientation, stimuli=used)


def topography(positions, centres) -> Dict[str, float]:
    """How well the field centres follow the cells' positions: the best affine map (shift, scale, rotation, shear) from
    `positions` (cells, D) to `centres`. Returns `r2`, the share of the variance of the centres it explains (1 = a perfect
    map, near 0 = no order), `scatter`, the r.m.s. distance of a centre from its place in the map, and `cells`. nan with
    fewer than D + 2 cells or when all centres are equal."""
    x, c = np.asarray(positions, np.float64), np.asarray(centres, np.float64)
    ok = np.isfinite(c).all(1) & np.isfinite(x).all(1)
    x, c = x[ok], c[ok]
    if len(x) < x.shape[1] + 2:
        return dict(r2=float("nan"), scatter=float("nan"), cells=len(x))
    a = np.column_stack([x, np.ones(len(x))])
    rest = c - a @ np.linalg.lstsq(a, c, rcond=None)[0]
    total = float(np.sum((c - c.mean(0)) ** 2))
    return dict(r2=float(1 - np.sum(rest ** 2) / total) if total > 1e-12 else float("nan"),
                scatter=float(np.sqrt(np.mean(np.sum(rest ** 2, axis=1)))), cells=len(x))


def wiring_matrix(pre, post, weight, inputs, cells) -> np.ndarray:
    """Summed weights from every cell of `inputs` (rows) to every one of `cells` (columns): direct synapses only."""
    inputs, cells = np.asarray(inputs, np.int64), np.asarray(cells, np.int64)
    pre, post = np.asarray(pre, np.int64), np.asarray(post, np.int64)
    size = int(max([inputs.max(initial=-1), cells.max(initial=-1), pre.max(initial=-1), post.max(initial=-1)])) + 1
    row, col = np.full(size, -1, np.int64), np.full(size, -1, np.int64)
    row[inputs], col[cells] = np.arange(len(inputs)), np.arange(len(cells))
    m = (row[pre] >= 0) & (col[post] >= 0)
    out = np.zeros((len(inputs), len(cells)))
    np.add.at(out, (row[pre[m]], col[post[m]]), np.asarray(weight, np.float64)[m])
    return out


def spot_stimuli(positions, spots: int = 8, radius: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Spots on a regular grid over the inputs. `positions` (inputs, D); `spots` per axis; a spot covers the inputs within
    `radius` (default 0.75 of the largest grid spacing). Returns the centres (S, D) and the mask (S, inputs); spots that cover
    no input are left out."""
    x = np.asarray(positions, np.float64)
    lo, hi = x.min(0), x.max(0)
    n = int(spots)
    axes = [np.linspace(a, b, n) if b > a else np.array([a]) for a, b in zip(lo, hi)]
    grid = np.stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")], axis=1)
    if radius is None:
        radius = 0.75 * float(np.max(hi - lo)) / max(1, n - 1)
    near = np.sum((grid[:, None, :] - x[None, :, :]) ** 2, axis=2) <= float(radius) ** 2
    keep = near.any(1)
    return grid[keep], near[keep]
