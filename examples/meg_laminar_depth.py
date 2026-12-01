"""At which cortical depth does MEG see a laminar input? A column patch with layer 2/3 and layer 5 pyramidal cells
(ball-and-stick, apical dendrite towards the pial surface) and layer 4 stellate cells (closed field, no dipole).

The laminar MEG framework of Szul et al. (2026, Nat Commun 17:10128) and Helbling (2025, Imaging Neurosci 3) generates
data from a dipole patch placed on one of several depth surfaces and infers the surface whose forward model fits best.
In a neuron, a synaptic current does not sit at one depth: it enters at the synapse and flows along the dendrite back to
the soma. MEG sees the primary current between the two. This example asks where the depth-surface model comparison
places three inputs:
  - "L4 input": synapses at layer IV depth (on stellate cells and on the apical dendrites of layer 5 cells passing
    through layer IV);
  - "L1 input": synapses at layer I depth on the apical tufts of layer 2/3 and layer 5 cells (as from feedback);
  - "L2/3 input": synapses at layer II/III depth on the dendrites of layer 2/3 and layer 5 cells;
  - "L2/3 + L5 perisomatic": synapses within 0.1 mm of the somata.

Steps: a volley of afferent spikes through `synaptic_dipoles` (per-synapse moments from `cable_dipole`) gives each
cell's moment and first moment; `sphere_meg` gives the sensor field with each cell's dipole at the centre of its
primary current; the patch is then fitted with a uniform dipole patch on each of 11 equidistant depth surfaces (one
free amplitude each, the same lateral extent; the best fit has the least residual: equal model complexity, white noise).
An input whose net moment is under `MIN_RELATIVE_MOMENT` of the strongest input's (per synapse) has no defined depth:
its currents cancel within the cells, and the fitted surface would only reflect the remaining quadrupole. Everything
is repeated over a range of soma conductances and dendritic space constants (`SWEEP`), the least certain values.

Assumptions, all stated in `GEOMETRY` and `CELLS` below and illustrative, not fitted: cortical thickness 2.5 mm and
laminar boundaries of a generic sensory cortex; passive ball-and-stick cells without basal or oblique dendrites; current
-based synapses; a column patch of 5 mm diameter in a sulcal wall (column axis tangential to the head, which MEG sees),
70 mm from the centre of a spherical head, 102 radial sensors at 115 mm. The inference step is a least-squares analogue
of the published model comparison, not the published software (SPM, MSP, free energy).

Run: python examples/meg_laminar_depth.py [--cells-per-class 400] [--out results.json]
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from neurogenesis.analysis import extracellular as ex

GEOMETRY = {
    "thickness_mm": 2.5,
    # laminar boundaries (mm below the pial surface), illustrative for a sensory cortex
    "laminae": {"I": (0.0, 0.25), "II/III": (0.25, 1.0), "IV": (1.0, 1.35), "V": (1.35, 1.9), "VI": (1.9, 2.5)},
    "patch_diameter_mm": 5.0,
    "patch_radius_from_centre_mm": 70.0,
    "sensor_radius_mm": 115.0,
    "n_sensors": 102,
    "n_surfaces": 11,
}
CELLS = {
    # soma depth (mm), apical length (mm; the tip reaches soma depth - length), space constant (mm), soma ratio
    "L2/3 pyramidal": {"soma_mm": 0.6, "apical_mm": 0.55, "lam_mm": 0.6, "soma_ratio": 1.0},
    "L5 pyramidal": {"soma_mm": 1.6, "apical_mm": 1.5, "lam_mm": 0.9, "soma_ratio": 1.0},
    "L4 stellate": {"soma_mm": 1.2, "apical_mm": 0.0},                       # closed field
}
INPUTS = {
    "L1 input": {"depth_mm": (0.05, 0.25)},
    "L2/3 input": {"depth_mm": (0.25, 1.0)},
    "L4 input": {"depth_mm": (1.0, 1.35)},
    "perisomatic": {"within_mm_of_soma": 0.1},
}


MIN_RELATIVE_MOMENT = 0.2
SWEEP = {"soma_ratio": [1.0, 3.0, 10.0], "lam_scale": [0.5, 1.0, 2.0]}


def lamina(depth_mm: float) -> str:
    for name, (lo, hi) in GEOMETRY["laminae"].items():
        if lo <= depth_mm < hi:
            return name
    return "VI" if depth_mm >= GEOMETRY["thickness_mm"] else "I"


def build_column(cells_per_class: int, seed: int):
    """Cells on a disc (lateral positions, m), with class index and soma depth (m)."""
    rng = np.random.default_rng(seed)
    names = list(CELLS)
    cls = np.repeat(np.arange(len(names)), cells_per_class)
    rad = GEOMETRY["patch_diameter_mm"] / 2 * 1e-3 * np.sqrt(rng.random(len(cls)))
    ang = 2 * np.pi * rng.random(len(cls))
    lateral = np.stack([rad * np.cos(ang), rad * np.sin(ang)], 1)
    soma = np.array([CELLS[names[c]]["soma_mm"] for c in cls]) * 1e-3
    return names, cls, lateral, soma


def input_synapses(kind: str, names, cls, soma, synapses_per_cell: int, seed: int):
    """Afferent synapses: one afferent cell per synapse, onto every cell whose dendrite reaches the input depth.
    Returns post (cell index), distance along the dendrite (m), and m0, m1 per synapse."""
    rng = np.random.default_rng(seed)
    spec = INPUTS[kind]
    post, dist, m0, m1 = [], [], [], []
    for c, name in enumerate(names):
        p = CELLS[name]
        idx = np.flatnonzero(cls == c)
        if "within_mm_of_soma" in spec:
            lo_d, hi_d = 0.0, spec["within_mm_of_soma"]
        else:
            top = p["soma_mm"] - p["apical_mm"]                                  # depth of the dendritic tip
            lo, hi = spec["depth_mm"]
            if p["apical_mm"] == 0.0:                                           # stellate: input if soma in range
                if not lo <= p["soma_mm"] <= hi:
                    continue
                lo_d, hi_d = 0.0, 0.0
            else:
                lo, hi = max(lo, top), min(hi, p["soma_mm"])
                if lo >= hi:
                    continue
                lo_d, hi_d = p["soma_mm"] - hi, p["soma_mm"] - lo               # distance from the soma
        x = rng.uniform(lo_d, hi_d, (len(idx), synapses_per_cell)) * 1e-3
        post.append(np.repeat(idx, synapses_per_cell))
        dist.append(x.ravel())
        if p["apical_mm"] == 0.0:
            a, b = np.zeros(x.size), np.zeros(x.size)
        else:
            a, b = ex.cable_dipole(x.ravel(), p["apical_mm"] * 1e-3, p["lam_mm"] * 1e-3, p["soma_ratio"])
        m0.append(a)
        m1.append(b)
    return (np.concatenate(post), np.concatenate(dist), np.concatenate(m0), np.concatenate(m1))


def place_in_head(lateral, depth_m):
    """Positions (m) of points at lateral offsets and depths below the pial surface, in a sulcal wall: the column axis
    (towards the pial surface) is +x, tangential to the head; the patch centre is on the z axis."""
    r = GEOMETRY["patch_radius_from_centre_mm"] * 1e-3
    pos = np.zeros((len(lateral), 3))
    pos[:, 0] = -depth_m
    pos[:, 1] = lateral[:, 0]
    pos[:, 2] = r + lateral[:, 1]
    return pos


def run(cells_per_class: int = 400, synapses_per_cell: int = 20, seed: int = 0, ticks: int = 40,
        soma_ratio: float = None, lam_scale: float = 1.0) -> dict:
    """One configuration: `soma_ratio` (all pyramidal cells; None keeps `CELLS`) and `lam_scale` (space constants
    times this)."""
    global CELLS
    saved = CELLS
    CELLS = {k: dict(v) for k, v in saved.items()}
    for v in CELLS.values():
        if v["apical_mm"] > 0:
            v["lam_mm"] *= lam_scale
            if soma_ratio is not None:
                v["soma_ratio"] = soma_ratio
    try:
        return _run(cells_per_class, synapses_per_cell, seed, ticks)
    finally:
        CELLS = saved


def _run(cells_per_class, synapses_per_cell, seed, ticks):
    names, cls, lateral, soma = build_column(cells_per_class, seed)
    n = len(cls)
    axis = np.tile([1.0, 0.0, 0.0], (n, 1))
    pos = place_in_head(lateral, soma)
    sensors, orient = ex.cap_sensors(GEOMETRY["n_sensors"], GEOMETRY["sensor_radius_mm"] * 1e-3, max_polar_deg=70)
    surf_depths = np.linspace(0, GEOMETRY["thickness_mm"], GEOMETRY["n_surfaces"]) * 1e-3
    grid = np.stack(np.meshgrid(*[np.linspace(-1, 1, 15)] * 2), -1).reshape(-1, 2)
    grid = grid[(grid ** 2).sum(1) <= 1] * GEOMETRY["patch_diameter_mm"] / 2 * 1e-3
    models = [ex.sphere_lead_field(place_in_head(grid, np.full(len(grid), dd)), np.tile([1.0, 0, 0], (len(grid), 1)),
                                   sensors, orient).sum(1) for dd in surf_depths]
    out = {"geometry": GEOMETRY, "cells": CELLS, "cells_per_class": cells_per_class,
           "synapses_per_cell": synapses_per_cell, "seed": seed, "inputs": {}}
    for k, kind in enumerate(INPUTS):
        post, dist, m0, m1 = input_synapses(kind, names, cls, soma, synapses_per_cell, seed + 1 + k)
        e = len(post)
        afferent = n + np.arange(e)                                         # one afferent cell per synapse
        res = ex.synaptic_dipoles(np.full(e, 5), afferent, afferent, post, np.ones(e), np.zeros(e, int), m0, m1,
                                  n_cells=n + e, ticks=ticks, tau_ms=5.0, current_per_weight=1e-11)
        q, q1 = res["moment"][:, :n].astype(np.float64), res["first_moment"][:, :n].astype(np.float64)
        t_peak = int(np.abs(q.sum(1)).argmax())
        q_t, q1_t = q[t_peak], q1[t_peak]
        total = q_t.sum()
        # centre of the primary current along the column axis (+x points to the pial surface): soma height + m1 / m0
        centre_depth = float(-(q1_t - soma * q_t).sum() / total) if total != 0 else float("nan")
        field = ex.sphere_meg(q[t_peak:t_peak + 1], pos, axis, sensors, orient, first_moment=q1[t_peak:t_peak + 1])[0]
        resid = []
        for lf in models:
            amp = float(lf @ field / (lf @ lf))
            resid.append(float(((field - amp * lf) ** 2).sum() / (field ** 2).sum()))
        best = int(np.argmin(resid))
        per_class = {}
        for c, name in enumerate(names):
            sel = cls == c
            per_class[name] = {"moment_nAm": float(q_t[sel].sum() * 1e9),
                               "synapses": int(np.isin(post, np.flatnonzero(sel)).sum())}
        syn_depth = soma[post] * 1e3 - dist * 1e3
        out["inputs"][kind] = {
            "synapse_depth_mm": [float(syn_depth.min()), float(syn_depth.max())],
            "synapse_laminae": sorted({lamina(v) for v in syn_depth}),
            "moment_nAm": float(total * 1e9),
            "moment_per_synapse_fAm": float(total / e * 1e15),
            "per_class": per_class,
            "current_centre_depth_mm": centre_depth * 1e3,
            "current_centre_lamina": lamina(centre_depth * 1e3),
            "best_surface_depth_mm": float(surf_depths[best] * 1e3),
            "best_surface_lamina": lamina(surf_depths[best] * 1e3),
            "best_relative_residual": resid[best],
            "relative_residual_by_surface": resid,
        }
    top = max(abs(r["moment_per_synapse_fAm"]) for r in out["inputs"].values())
    for r in out["inputs"].values():
        r["depth_defined"] = bool(abs(r["moment_per_synapse_fAm"]) >= MIN_RELATIVE_MOMENT * top)
    out["cells"] = CELLS
    return out


def sweep(cells_per_class: int = 400, synapses_per_cell: int = 20, seed: int = 0) -> dict:
    """`run` for every soma ratio and space-constant scale in `SWEEP`."""
    runs = []
    for sr in SWEEP["soma_ratio"]:
        for ls in SWEEP["lam_scale"]:
            r = run(cells_per_class, synapses_per_cell, seed, soma_ratio=sr, lam_scale=ls)
            runs.append({"soma_ratio": sr, "lam_scale": ls, "inputs": r["inputs"]})
    return {"geometry": GEOMETRY, "cells": CELLS, "sweep": SWEEP, "min_relative_moment": MIN_RELATIVE_MOMENT,
            "cells_per_class": cells_per_class, "synapses_per_cell": synapses_per_cell, "seed": seed, "runs": runs}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cells-per-class", type=int, default=400)
    ap.add_argument("--synapses-per-cell", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    res = sweep(args.cells_per_class, args.synapses_per_cell, args.seed)
    for run_ in res["runs"]:
        print(f"soma ratio {run_['soma_ratio']:g}, space constants x {run_['lam_scale']:g}")
        for kind, r in run_["inputs"].items():
            where = (f"current centre {r['current_centre_depth_mm']:.2f} mm ({r['current_centre_lamina']}), best surface "
                     f"{r['best_surface_depth_mm']:.2f} mm ({r['best_surface_lamina']})" if r["depth_defined"]
                     else "no defined depth (currents cancel within the cells)")
            print(f"  {kind:12s} synapses in {'/'.join(r['synapse_laminae']):14s} {r['moment_per_synapse_fAm']:+7.2f} "
                  f"fA·m per synapse; {where}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
    return res


if __name__ == "__main__":
    main()
