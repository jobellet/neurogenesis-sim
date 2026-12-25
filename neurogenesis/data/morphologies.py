"""Reconstructed morphologies in the formats of NeuroM and navis, as an `ArborStore` (roadmap task J7).

    store = read_morphologies(["a.swc", "b.asc", "c.h5"], units={"voxel_size": [1, 1, 1]})      # cell 0, 1, 2
    store = from_neurom(neurom.load_morphology("a.asc"));  store = from_navis(navis_neuron_or_list)

SWC needs no package. Neurolucida (.asc) and HDF5 (.h5) files are read by NeuroM (extra `morphology`; BSD-3-Clause, on
MorphIO, Apache-2.0). Every other format that navis reads (.nml, .nmx, .json, .parquet) and neurons fetched from connectome
servers go through navis (GPL-3.0, so in no extra: `pip install navis`). `units`, the compartment map and the
simplification are those of `import_connectome_skeletons`. Compartment numbers follow SWC (1 soma, 2 axon, 3 dendrite; 4 is
kept and named in `labels`).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Union

import numpy as np

from ..arbors import SOMA, ArborStore, read_swc
from ..interop.core import require
from .skeletons import finish_skeletons

NAMES = {4: "apical_dendrite"}
_NAVIS_READERS = {".nml": "read_nml", ".nmx": "read_nmx", ".json": "read_json", ".parquet": "read_parquet"}


def _navis():
    try:
        import navis
    except ImportError as e:
        raise ImportError("this needs navis, a GPL-3.0 package that no extra installs: pip install navis") from e
    return navis


def _soma(soma) -> Optional[tuple]:
    """(centre, radius) of a MorphIO or NeuroM soma, None without one. An outline gives its mean distance from the centre."""
    points = np.asarray(soma.points, np.float64)
    if len(points) == 0:
        return None
    centre = points[:, :3].mean(0)
    diameters = getattr(soma, "diameters", None)
    radii = points[:, 3] if diameters is None else np.asarray(diameters, np.float64) / 2.0
    outline = "CONTOUR" in str(getattr(soma, "type", "")).upper() or not np.any(radii > 0)
    if outline and len(points) > 1:
        return centre, float(np.linalg.norm(points[:, :3] - centre, axis=1).mean())
    return centre, float(radii.max())


def from_neurom(morphology, cell: int = 0) -> ArborStore:
    """The arbor of a NeuroM or MorphIO morphology. The soma becomes one node, to which the first point of every neurite is
    attached; without a soma every neurite is a root. The point that a section repeats from its parent is dropped."""
    m = morphology.to_morphio() if hasattr(morphology, "to_morphio") else morphology
    xyz, radius, parent, kind = [], [], [], []
    soma = _soma(m.soma)
    n = 0
    if soma is not None:
        xyz.append(soma[0][None]), radius.append([soma[1]]), parent.append([-1]), kind.append([SOMA])
        n = 1
    last: Dict[int, int] = {}                                 # section id -> its last node
    for s in m.iter():                                        # depth first: a parent comes before its children
        points, r = np.asarray(s.points, np.float64), np.asarray(s.diameters, np.float64) / 2.0
        up = (0 if soma is not None else -1) if s.is_root else last[s.parent.id]
        if not s.is_root:
            points, r = points[1:], r[1:]
        k = len(points)
        if k:
            xyz.append(points), radius.append(r), kind.append([int(s.type)] * k)
            parent.append([up] + list(range(n, n + k - 1)))
            n += k
        last[s.id] = n - 1 if k else up
    if n == 0:
        return ArborStore()
    kind = np.concatenate(kind)
    return ArborStore(np.concatenate(xyz), np.concatenate(radius), np.concatenate(parent), kind, np.full(n, cell),
                      {k: v for k, v in NAMES.items() if k in kind})


def from_navis(neurons, cells: Optional[Sequence[int]] = None) -> ArborStore:
    """The arbors of a navis skeleton or of a list of them; neuron i becomes cell `cells[i]` (default i). Unknown radii
    (negative or missing) become 0."""
    listed = [neurons] if hasattr(neurons, "nodes") and not hasattr(neurons, "neurons") else list(neurons)
    cells = range(len(listed)) if cells is None else cells
    if len(cells) != len(listed):
        raise ValueError(f"{len(listed)} neurons but {len(cells)} cell indices")
    out = []
    for neuron, cell in zip(listed, cells):
        t = neuron.nodes
        ids, up = t["node_id"].to_numpy(np.int64), t["parent_id"].to_numpy(np.int64)
        order = np.argsort(ids)
        at = np.clip(np.searchsorted(ids[order], up), 0, max(0, len(ids) - 1))
        parent = np.where((up >= 0) & (ids[order][at] == up), order[at], -1) if len(ids) else up
        radius = np.nan_to_num(t["radius"].to_numpy(np.float64)) if "radius" in t else np.zeros(len(t))
        kind = np.zeros(len(t), np.int64)
        if "label" in t:
            kind = np.asarray([int(x) if str(x).lstrip("-").isdigit() else 0 for x in t["label"]], np.int64)
        kind = np.where((kind >= -128) & (kind <= 127), kind, 0)
        out.append(ArborStore.ordered(t[["x", "y", "z"]].to_numpy(np.float64), np.maximum(radius, 0.0), parent, kind,
                                      np.full(len(t), cell), {k: v for k, v in NAMES.items() if k in kind}))
    return ArborStore.concatenate(out)


def to_navis(store: ArborStore, cell: int):
    """The arbor of one cell as a navis skeleton (`pip install navis`), for the analyses and plots of navis."""
    navis = _navis()
    import pandas
    s = store.select_cells([cell])
    table = pandas.DataFrame(dict(node_id=np.arange(s.n_nodes), label=s.compartment.astype(int), x=s.xyz[:, 0], y=s.xyz[:, 1],
                                  z=s.xyz[:, 2], radius=s.radius, parent_id=s.parent))
    skeleton = navis.Skeleton if hasattr(navis, "Skeleton") else navis.TreeNeuron    # the name before navis 2
    return skeleton(table, id=int(cell))


def read_morphologies(paths: Iterable[Union[str, Path]], units: Optional[Dict[str, Any]] = None,
                      cells: Optional[Sequence[int]] = None, max_nodes_per_cell: Optional[int] = None,
                      rdp_tolerance: float = 0.0, compartment_map: Optional[Dict[int, int]] = None) -> ArborStore:
    """One file per cell, in any mix of formats; file i becomes cell `cells[i]` (default i). The frame (`units`), the
    compartment map and the simplification are applied as in `import_connectome_skeletons`."""
    paths = [Path(p) for p in paths]
    cells = list(range(len(paths)) if cells is None else cells)
    if len(cells) != len(paths):
        raise ValueError(f"{len(paths)} files but {len(cells)} cell indices")
    stores = []
    for path, cell in zip(paths, cells):
        kind = path.suffix.lower()
        if kind == ".swc":
            stores.append(read_swc(path, cell=cell))
        elif kind in (".asc", ".h5"):
            stores.append(from_neurom(require("neurom", "morphology").load_morphology(str(path)), cell))
        elif kind in _NAVIS_READERS:
            found = getattr(_navis(), _NAVIS_READERS[kind])(str(path))
            n = 1 if hasattr(found, "nodes") and not hasattr(found, "neurons") else len(found)
            stores.append(from_navis(found, [cell] * n))
        else:
            raise ValueError(f"{path}: unknown morphology format (use .swc, .asc, .h5, {', '.join(_NAVIS_READERS)})")
    return finish_skeletons(ArborStore.concatenate(stores), units, compartment_map, rdp_tolerance, max_nodes_per_cell)
