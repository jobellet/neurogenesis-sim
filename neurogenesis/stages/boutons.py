"""Connection multiplicity and placement on arbor compartments (C19)."""
from __future__ import annotations

import re
import warnings
from typing import Any, Dict, List, Tuple

import numpy as np

from neurogenesis.arbors import COMPARTMENTS, NODE_BYTES, ArborStore
from neurogenesis.params import Param, resolve, worst_case
from neurogenesis.stages.base import register_stage
from neurogenesis.tissue import SparseConnectivity, Tissue


def _type_pair(key) -> Tuple[Any, Any]:
    """(pre type, post type) from a pair, or from "1->2" / "1,2" (JSON keys are strings)."""
    a, b = re.split(r"\s*(?:->|,)\s*", key.strip()) if isinstance(key, str) else key
    as_int = lambda v: int(v) if isinstance(v, str) and re.fullmatch(r"[+-]?\d+", v) else v
    return as_int(a), as_int(b)


def _draw_contacts(dist, count: int, rng: np.random.Generator) -> np.ndarray:
    if isinstance(dist, (int, float, np.integer)):
        return np.full(count, int(dist), np.int32)
    if isinstance(dist, dict) and dist.get("type") == "truncated_poisson":
        mean = dist.get("mean", 1.0)
        if mean <= 0:
            raise ValueError("truncated_poisson mean must be > 0")
        vals = rng.poisson(mean, size=count)              # rejection sampling of a Poisson restricted to >= 1
        while np.any(vals < 1):
            invalid = vals < 1
            vals[invalid] = rng.poisson(mean, size=np.sum(invalid))
        return vals.astype(np.int32)
    if isinstance(dist, list):                            # probabilities of 0, 1, 2, ... contacts
        probs = np.array(dist, dtype=np.float32)
        probs /= np.sum(probs)
        return np.maximum(1, rng.choice(len(probs), p=probs, size=count)).astype(np.int32)
    raise ValueError(f"cluster_boutons: unknown contact distribution {dist!r}; use an integer, a list of probabilities "
                     f"or {{'type': 'truncated_poisson', 'mean': m}}")


class _NodeSampler:
    """Draws arbor nodes of given cells within a compartment and a range of path length to the soma, each node with a
    probability proportional to the length of its segment (nodes of length 0, e.g. a soma, count equally)."""

    def __init__(self, m: ArborStore):
        self.m, self.names = m, {**{v: k for k, v in m.labels.items()}, **COMPARTMENTS}
        self.path, self.seg = m.path_length_to_root(), m.segment_lengths()

    def compartment(self, label) -> int:
        if isinstance(label, str) and label not in self.names:
            raise ValueError(f"cluster_boutons: unknown compartment {label!r}; known: {sorted(self.names)}")
        return int(self.names[label]) if isinstance(label, str) else int(label)

    def draw(self, cells: np.ndarray, target: Dict[str, Any], rng: np.random.Generator) -> np.ndarray:
        """One node per entry of `cells` (-1 where the cell has no such node)."""
        ok = (self.m.compartment == self.compartment(target["compartment"]))
        ok &= (self.path >= float(target.get("min_distance", 0.0))) & (self.path <= float(target.get("max_distance", np.inf)))
        nodes = np.flatnonzero(ok)
        nodes = nodes[np.argsort(self.m.cell[nodes], kind="stable")]
        owner = self.m.cell[nodes]
        lo, hi = np.searchsorted(owner, cells, side="left"), np.searchsorted(owner, cells, side="right")
        out = np.full(len(cells), -1, np.int64)
        has = hi > lo
        if not has.any():
            return out
        cum = np.concatenate([[0.0], np.cumsum(self.seg[nodes])])
        a, b = lo[has], hi[has]
        total, u = cum[b] - cum[a], rng.random(int(has.sum()))
        by_length = np.clip(np.searchsorted(cum, cum[a] + u * total, side="right") - 1, a, b - 1)
        out[has] = nodes[np.where(total > 0, by_length, np.minimum(a + (u * (b - a)).astype(np.int64), b - 1))]
        return out


def _targets(spec) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """Placement of one type pair -> its targets and fractions. {"soma": 0.3, "dendrite": 0.7}, or a list of
    {"compartment", "fraction", "min_distance", "max_distance"}."""
    items = [{"compartment": k, "fraction": v} for k, v in spec.items()] if isinstance(spec, dict) else [dict(s) for s in spec]
    f = np.array([float(s.get("fraction", 1.0)) for s in items])
    if len(f) == 0 or np.any(f < 0) or f.sum() <= 0:
        raise ValueError(f"cluster_boutons: placement fractions must be >= 0 with a positive sum, got {spec!r}")
    return items, f / f.sum()


@register_stage("cluster_boutons")
class ClusterBoutons:
    """Cell-type specific connection multiplicity, and placement of the contacts on arbor compartments (e.g. boutons of
    one cell type on the soma, those of another on distal dendrites; Somogyi et al. 1982; Markram et al. 1997, J Physiol).

    `contacts`: contact count per synapse, drawn per (pre type, post type) pair from an integer, a list of probabilities
    of 0, 1, 2, ... contacts, or {"type": "truncated_poisson", "mean": m}; other pairs have one contact. The count goes to
    the per-synapse `contacts` array and multiplies the weight (a linear rule, not a measured distribution), clipped to
    `w_clip` (512).
    `placement` (needs arbors, ignored without them): per type pair, the fraction of contacts on each compartment, as
    {"soma": 0.3, "dendrite": 0.7} or as a list of {"compartment", "fraction", "min_distance", "max_distance"} with path
    lengths to the soma, so proximal and distal dendrites can differ. A compartment is a standard name, a label of the
    arbor store, or an integer. Sets `post_node` and `dendritic_distance`; the node is drawn in proportion to segment
    length. If the postsynaptic cell lacks the drawn compartment, another listed one is drawn; if it has none of them, the
    synapse keeps its node, and a warning gives the count.
    `split` (default False): True turns a synapse of n contacts into n synapses with the unscaled weight, one contact and
    one place each; False keeps one synapse, all its contacts at one place.
    Keys of both dicts are pairs or, for JSON, "1->2". With neither param the stage is a no-op.
    """

    @classmethod
    def cost(cls, N: int, E: int, params: Dict[str, Any]) -> tuple[int, int]:
        if params.get("placement") is None:
            return E * 4, E * 10
        nodes = int(worst_case(params.get("expected_nodes"), N * 50))
        return E * 60 + nodes * (NODE_BYTES + 40), E * 60 + nodes * 40

    def run(self, tissue: Tissue, params: Dict[str, Param], genome: Dict[str, Any], fields: Dict[str, Any], rng: np.random.Generator) -> Tissue:
        c = tissue.connectivity
        E = len(c.pre)
        contacts_param = resolve(params.get("contacts"), genome, fields)
        placement = resolve(params.get("placement"), genome, fields)
        if E == 0 or (contacts_param is None and placement is None):
            return tissue
        pre_types, post_types = tissue.cell_type[c.pre], tissue.cell_type[c.post]
        pairs = lambda key: np.flatnonzero((pre_types == key[0]) & (post_types == key[1]))

        if contacts_param is not None:
            contacts = np.ones(E, dtype=np.int32)
            for key, dist in contacts_param.items():
                sel = pairs(_type_pair(key))
                if len(sel):
                    contacts[sel] = _draw_contacts(dist, len(sel), rng)
            if bool(resolve(params.get("split", False), genome, fields)):
                rows = np.repeat(np.arange(E), np.maximum(contacts, 1))
                tissue.connectivity = c = c.take(rows)
                c.contacts = np.ones(len(rows), np.int32)
                pre_types, post_types = pre_types[rows], post_types[rows]
            else:
                wc = int(resolve(params.get("w_clip", 512), genome, fields))
                c.contacts = contacts
                c.weight = np.clip(c.weight * contacts, -wc, wc).astype(c.weight.dtype)

        m = tissue.morphology
        if placement is not None and m is not None and m.n_nodes:
            self._place(c, m, {_type_pair(k): _targets(v) for k, v in placement.items()}, pairs, rng)
        return tissue

    @staticmethod
    def _place(c: SparseConnectivity, m: ArborStore, placement, pairs, rng: np.random.Generator) -> None:
        sampler = _NodeSampler(m)
        node = np.full(len(c.pre), -1, np.int32) if c.post_node is None else c.post_node.astype(np.int32).copy()
        dist = (np.full(len(c.pre), np.nan, np.float32) if c.dendritic_distance is None
                else c.dendritic_distance.astype(np.float32).copy())
        missing = 0
        for key, (targets, fraction) in placement.items():
            sel = pairs(key)
            if len(sel) == 0:
                continue
            open_ = np.tile(fraction, (len(sel), 1))              # fractions still possible for each contact
            todo = np.arange(len(sel))
            while len(todo):
                left = open_[todo].sum(1)
                missing += int(np.sum(left <= 0))
                todo = todo[left > 0]
                if len(todo) == 0:
                    break
                cum = np.cumsum(open_[todo], axis=1)
                choice = np.minimum((rng.random(len(todo))[:, None] * cum[:, -1:] >= cum).sum(1), len(targets) - 1)
                again = []
                for k, target in enumerate(targets):
                    mine = todo[choice == k]
                    if len(mine) == 0:
                        continue
                    n = sampler.draw(c.post[sel[mine]], target, rng)
                    found = n >= 0
                    node[sel[mine[found]]] = n[found]
                    dist[sel[mine[found]]] = sampler.path[n[found]]
                    open_[mine[~found], k] = 0.0
                    again.append(mine[~found])
                todo = np.sort(np.concatenate(again))
        c.post_node, c.dendritic_distance = node, dist
        if missing:
            warnings.warn(f"cluster_boutons: {missing} contacts have no listed compartment on their postsynaptic cell and "
                          f"were not placed", UserWarning, stacklevel=4)
