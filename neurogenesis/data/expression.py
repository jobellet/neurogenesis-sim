"""Measured gene-expression grids as fields (roadmap task J8), registered to a model's geometry.

    grid, origin, spacing = read_expression_grid("section_data_set.zip", "energy")      # or .mhd, .nrrd, .npz
    atlas = expression_field(grid, origin, spacing, missing=-1, smooth=100.0, percentile=99)
    m, b = box_transform(model_geometry.bounding_box(), atlas_geometry.bounding_box())
    project.fields["geneA"] = Transformed(atlas, m, b)                                   # sampled at model positions

A stage then uses the field like any other: a rule of `differentiate`, a morphogen of `express`, a density. Voxel i spans
origin + [i, i + 1] x voxel size, as in `structure_geometry`, so expression and annotation volumes in the same frame match.
Registration is by boxes (`box_transform`) or by landmarks (`fit_transform`), for example the centres of the same structures
in two atlases of different ages (`structure_centres`); both are linear maps, and nothing here warps a volume. Dataset
manifests, gene names and licences live with the examples that use them.
"""
from __future__ import annotations

import tempfile
import zipfile
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple, Union

import numpy as np

from ..fields.core import GridField
from ..fields.ops import _gaussian_filter
from .atlas import Ontology, read_volume


def read_expression_grid(path: Union[str, Path], name: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(values (X, Y, Z), origin (3,), voxel size (3,)) of a grid file, or of the member `name` (without its suffix) of a zip
    archive of MetaImage or NRRD files. `name` may be left out when the archive holds one grid."""
    path = Path(path)
    if path.suffix.lower() != ".zip":
        return read_volume(path)
    with zipfile.ZipFile(path) as z:
        files = {Path(m).name: m for m in z.namelist() if not m.endswith("/")}
        grids = sorted(f for f in files if Path(f).suffix in (".mhd", ".nrrd"))
        chosen = [f for f in grids if name is None or Path(f).stem == name]
        if len(chosen) != 1:
            raise ValueError(f"{path}: {'no grid' if not chosen else 'several grids'} named {name!r}; the archive holds {grids}")
        with tempfile.TemporaryDirectory() as folder:
            stem = Path(chosen[0]).stem
            for f, member in files.items():                   # the header and its data file, under their plain names
                if Path(f).stem == stem:
                    (Path(folder) / f).write_bytes(z.read(member))
            return read_volume(Path(folder) / chosen[0])


def fill_missing(data: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Voxels that are not `valid` take the mean of their valid face neighbours, layer by layer from the measured voxels."""
    out, known = np.where(valid, data, 0.0).astype(np.float64), np.asarray(valid, bool).copy()
    if not known.any():
        raise ValueError("the grid has no measured voxel")
    while not known.all():
        total, count = np.zeros(out.shape), np.zeros(out.shape)
        for axis in range(out.ndim):
            for a, b in ((slice(1, None), slice(None, -1)), (slice(None, -1), slice(1, None))):
                here = tuple(a if k == axis else slice(None) for k in range(out.ndim))
                there = tuple(b if k == axis else slice(None) for k in range(out.ndim))
                total[here] += out[there] * known[there]
                count[here] += known[there]
        new = ~known & (count > 0)
        out[new] = total[new] / count[new]
        known |= new
    return out


def expression_field(volume: np.ndarray, origin: Sequence[float], spacing: Sequence[float], missing: Optional[float] = -1.0,
                     smooth: float = 0.0, percentile: Optional[float] = None, mask: Optional[np.ndarray] = None) -> GridField:
    """`GridField` (linear interpolation between voxel centres) of a measured grid.

    Voxels equal to `missing` (or not finite) were not measured: they are filled from their neighbours, and with `smooth`
    (Gaussian SD in the grid's length unit) they do not lower the average of the measured ones. `percentile` maps 0 to 0 and
    that percentile of the measured values to 1, with values clipped to [0, 1]; without it the values keep their unit. `mask`
    (same shape) limits the measured voxels and the percentile to a region, for example one annotated structure."""
    v = np.asarray(volume, np.float64)
    spacing, origin = np.asarray(spacing, np.float64)[:v.ndim], np.asarray(origin, np.float64)[:v.ndim]
    valid = np.isfinite(v)
    if missing is not None:
        valid &= v != missing
    if mask is not None:
        if np.shape(mask) != v.shape:
            raise ValueError(f"the mask has shape {np.shape(mask)}, the grid {v.shape}")
        valid &= np.asarray(mask, bool)
    if not valid.any():
        raise ValueError("the grid has no measured voxel (all are missing or outside the mask)")
    data = np.where(valid, v, 0.0)
    if smooth > 0:
        weight = _gaussian_filter(valid.astype(np.float64), smooth / spacing)
        near = weight > 1e-6
        data = np.where(near, _gaussian_filter(data, smooth / spacing) / np.where(near, weight, 1.0), 0.0)
        valid = near
    if percentile is not None:
        inside = valid if mask is None else valid & np.asarray(mask, bool)
        top = float(np.percentile(data[inside], percentile))
        if top <= 0:
            raise ValueError(f"percentile {percentile} of the measured values is {top}: nothing to scale to 1")
        data = np.clip(data / top, 0.0, 1.0)
    return GridField(fill_missing(data, valid), origin + spacing / 2, spacing, "linear")


def structure_centres(volume: np.ndarray, ontology: Optional[Ontology], structures: Iterable[Union[int, str]],
                      origin: Sequence[float], spacing: Sequence[float]) -> np.ndarray:
    """(K, 3) centres of mass of annotated structures (with their descendants): landmarks for `fit_transform`."""
    out = []
    for s in structures:
        ids = [int(s)] if ontology is None else ontology.descendants(s)
        at = np.argwhere(np.isin(volume, np.asarray(ids, dtype=volume.dtype)))
        if len(at) == 0:
            raise ValueError(f"no voxel is labelled with {s!r}")
        out.append((at.mean(0) + 0.5) * np.asarray(spacing, float)[:3] + np.asarray(origin, float)[:3])
    return np.asarray(out)


def box_transform(source, target, uniform: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """(matrix, offset) that takes the box `source` = (min, max) into the box `target`, centre on centre. `uniform` keeps the
    proportions: the largest side of the source fits the largest side of the target, as in `fit_to_box`."""
    (a, b), (c, d) = [np.asarray(x, np.float64) for x in source], [np.asarray(x, np.float64) for x in target]
    if np.any(b <= a) or np.any(d <= c):
        raise ValueError("box_transform needs boxes with a positive size along every axis")
    scale = np.full(len(a), (d - c).max() / (b - a).max()) if uniform else (d - c) / (b - a)
    return np.diag(scale), (c + d) / 2 - scale * (a + b) / 2


def fit_transform(source: np.ndarray, target: np.ndarray, kind: str = "affine") -> Tuple[np.ndarray, np.ndarray]:
    """(matrix, offset) with target = source @ matrix.T + offset, by least squares over landmark pairs. `similarity`: one
    scale and a rotation, no reflection (Umeyama 1991, IEEE Trans Pattern Anal Mach Intell; at least 3 landmarks in 3D);
    `affine`: any linear map (at least 4 in 3D, not in one plane)."""
    x, y = np.asarray(source, np.float64), np.asarray(target, np.float64)
    if x.shape != y.shape or x.ndim != 2:
        raise ValueError(f"landmarks must be two (n, d) arrays of the same shape, got {x.shape} and {y.shape}")
    mx, my = x.mean(0), y.mean(0)
    x0, y0 = x - mx, y - my
    rank, d = np.linalg.matrix_rank(x0), x.shape[1]
    if kind == "affine":
        if rank < d:
            raise ValueError(f"an affine map in {d}D needs {d + 1} landmarks that do not lie in one plane (use 'similarity')")
        m = np.linalg.lstsq(x0, y0, rcond=None)[0].T
    elif kind == "similarity":
        if rank < d - 1:
            raise ValueError(f"a similarity in {d}D needs {d} landmarks that do not lie on one line")
        u, s, vt = np.linalg.svd(y0.T @ x0)
        sign = np.ones(d)
        sign[-1] = np.sign(np.linalg.det(u) * np.linalg.det(vt))
        m = (s * sign).sum() / (x0 ** 2).sum() * (u * sign) @ vt
    else:
        raise ValueError(f"unknown kind {kind!r} (affine, similarity)")
    return m, my - m @ mx
