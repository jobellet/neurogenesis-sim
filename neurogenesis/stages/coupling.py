"""Early local coupling between neighbouring cells (C20): `gap_junction_couple`.

Before chemical synapses mature, neighbouring cells of a developing circuit are coupled by gap junctions, which carry
early synchronous activity (Yuste, Peinado & Katz 1992, Science; Kandler & Katz 1995, Curr Opin Neurobiol).
THIS IS NOT AN ELECTRICAL SYNAPSE. A gap junction passes a current g (V_i - V_j) at every moment, below threshold too. The
kernels pass spikes only (roadmap K5), so the stage uses an approximation: a pair of excitatory chemical synapses, one in
each direction, with the shortest delay. It carries spikes from cell to cell. It does not pass subthreshold voltage, does
not pull two voltages together, and does not pass hyperpolarisation.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from neurogenesis.params import resolve, worst_case
from neurogenesis.spatial import CellList
from neurogenesis.stages.base import register_stage
from neurogenesis.stages.guidance import select_cells
from neurogenesis.tissue import MAX_DELAY_TICKS, Tissue


@register_stage("gap_junction_couple")
class GapJunctionCouple:
    """Couples neighbouring cells within a developmental window by reciprocal excitatory synapses (approximation of gap
    junctions, see the module text: spikes pass, subthreshold currents do not).

    `radius` (space units) and `probability` (1.0) choose the pairs: each pair of selected cells within `radius` is
    coupled with this probability. `cells`: selector {region, cell_type, expressing, threshold}. `same_type` (True):
    couple cells of the same `cell_type` only. `weight` (100, toolbox units, > 0), `delay` (1 tick, the shortest the
    toolbox stores). `max_partners` (none): cells keep at most this many partners, closest first.
    Window: a cell is coupled only while its age is in [`open`, `close`) (both unset: always). The age is `now` minus the
    cell's `clock` ("birth_time", default, "birth_stage" or "generation"); `now` defaults to the largest clock value.
    Each call first removes the couplings made by earlier calls, then makes those of the present window, so calling the
    stage again later in the schedule closes the window. Couplings are marked in the per-synapse array `coupling` and are
    not plastic.
    Randomness: one draw per candidate pair. O(N k). Neutral default: `radius` 0 = no-op."""

    @classmethod
    def cost(cls, N: int, E: int, params: Dict[str, Any]) -> Tuple[int, int]:
        if float(worst_case(params.get("radius"), 0.0)) <= 0:
            return 0, 0
        k = float(worst_case(params.get("max_partners"), 0)) or float(worst_case(params.get("expected_partners"), 12))
        return int(N * 64 + N * k * 60), int(N * 40 + N * k * 40 + E)

    def run(self, tissue: Tissue, params: Dict[str, Any], genome: Dict[str, Any], fields: Dict[str, Any],
            rng: np.random.Generator) -> Tissue:
        r = lambda k, d=None: d if params.get(k) is None else resolve(params[k], genome, fields)
        radius = float(r("radius", 0.0))
        if radius <= 0:
            return tissue
        weight, delay, p = int(round(float(r("weight", 100)))), int(round(float(r("delay", 1)))), float(r("probability", 1.0))
        if weight <= 0:
            raise ValueError("gap_junction_couple: weight must be > 0 (the coupling is excitatory)")
        if not 1 <= delay <= MAX_DELAY_TICKS:
            raise ValueError(f"gap_junction_couple: delay {delay} out of [1, {MAX_DELAY_TICKS}]")
        c = tissue.connectivity
        if c.coupling is not None and c.coupling.any():
            tissue.connectivity = c = c.take(~c.coupling)

        cells = select_cells(tissue, params.get("cells"))
        lo, hi = r("open"), r("close")
        if lo is not None or hi is not None:
            clock_name = str(r("clock", "birth_time"))
            if clock_name not in ("birth_time", "birth_stage", "generation"):
                raise ValueError(f"gap_junction_couple: unknown clock {clock_name!r}")
            clock = getattr(tissue, clock_name).astype(np.float64)
            now = float(r("now")) if params.get("now") is not None else float(clock[tissue.alive].max(initial=0.0))
            age = now - clock[cells]
            cells = cells[(age >= (-np.inf if lo is None else float(lo))) & (age < (np.inf if hi is None else float(hi)))]
        if len(cells) < 2:
            return tissue
        pos = np.asarray(tissue.positions, np.float64)[cells]
        i, j, d = CellList(pos, radius).query_radius(pos, radius, return_distances=True)
        keep = i < j
        if bool(r("same_type", True)):
            keep &= tissue.cell_type[cells[i]] == tissue.cell_type[cells[j]]
        i, j, d = i[keep], j[keep], d[keep]
        order = np.lexsort((j, i))                                  # the draw of a pair does not depend on the search order
        i, j, d = i[order], j[order], d[order]
        keep = rng.random(len(i)) < p
        i, j, d = i[keep], j[keep], d[keep]
        kmax = r("max_partners")
        if kmax is not None and len(i):
            count, chosen = np.zeros(len(cells), np.int64), np.zeros(len(i), bool)
            for e in np.lexsort((j, i, d)):                          # closest pairs first; both cells need a free place
                if count[i[e]] < kmax and count[j[e]] < kmax:
                    chosen[e] = True
                    count[i[e]] += 1
                    count[j[e]] += 1
            i, j = i[chosen], j[chosen]
        n = 2 * len(i)
        if n:
            a, b = cells[i], cells[j]
            tissue.connectivity = c.append(np.concatenate([a, b]), np.concatenate([b, a]), np.full(n, weight),
                                           np.full(n, delay), plastic=np.zeros(n, bool), coupling=np.ones(n, bool))
        return tissue
