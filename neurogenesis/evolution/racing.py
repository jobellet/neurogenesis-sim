"""Racing: two-step evaluation of a population (efficiency item EF1, docs/ROADMAP.md).

Every genome is evaluated on the first `first` seeds of a generation; only the best fraction `keep` of the population
is evaluated on the remaining seeds. Noisy fitnesses need many seeds to rank the best genomes, but the clearly bad ones
are recognised from a few, so most of the simulation of a generation can be saved.

`racing(evaluate, first, keep)` wraps an `evaluate(genomes, seeds) -> (fitness, infos)` function (the interface of
`neurogenesis.evolution.evolve`) and returns one with the same interface. It assumes that the fitness returned by
`evaluate` is the mean of independent per-seed values (the usual case: food per second averaged over lives), so that the
means over two sets of seeds combine by their sizes. The finalists get their mean over all seeds; the other genomes get
their mean over the first seeds minus a constant that places them below every finalist (so that any selection by
fitness picks finalists first), and their info dict says `finalist: False`.

Neutral parameters: keep >= 1 or first >= len(seeds) calls `evaluate` once with every seed and returns its result
unchanged (no-op). Deterministic: no random numbers; ties are broken by the population order (stable sort).
Cost: (first + ceil(keep x pop) x (n_seeds - first) / pop) / n_seeds of the full evaluation.

Checked on three finished runs of an evolution study (final populations of 64 genomes, 18 lives each, the elites
re-ranked by racing on the same lives): with first = 3 and keep = 0.25, 7 or 8 of the 8 elites kept, the others replaced
by genomes whose full-fitness 95 % intervals overlap theirs, for 37.5 % of the simulated time.
"""
from __future__ import annotations

import math

import numpy as np


def finalists(partial, keep):
    """Indices of the best ceil(keep x n) genomes by their partial fitness (stable: ties keep the population order)."""
    partial = np.asarray(partial, float)
    k = max(1, min(len(partial), int(math.ceil(keep * len(partial)))))
    return np.argsort(-partial, kind="stable")[:k]


def racing(evaluate, first=3, keep=0.25):
    """Wrap `evaluate(genomes, seeds) -> (fitness, infos)` into a racing evaluation with the same interface."""
    if first < 1:
        raise ValueError("first must be >= 1")
    if not 0 < keep:
        raise ValueError("keep must be > 0")

    def evaluate_racing(genomes, seeds):
        seeds = tuple(seeds)
        if keep >= 1 or first >= len(seeds):
            return evaluate(genomes, seeds)
        f1, i1 = evaluate(genomes, seeds[:first])
        f1 = np.asarray(f1, float)
        fin = finalists(f1, keep)
        f2, i2 = evaluate([genomes[j] for j in fin], seeds[first:])
        f2 = np.asarray(f2, float)
        n1, n2 = first, len(seeds) - first
        full = (n1 * f1[fin] + n2 * f2) / (n1 + n2)
        out = f1.copy()
        spread = float(np.nanmax(np.abs(np.r_[f1, full]))) if len(f1) else 0.0
        floor = float(np.nanmin(full)) - 2.0 * spread - 1.0           # every non-finalist ranks below every finalist
        out = np.where(np.isfinite(out), floor + (out - np.nanmax(f1)), out)
        out[fin] = full
        infos = []
        pos = {int(j): q for q, j in enumerate(fin)}
        for j in range(len(genomes)):
            d = dict(i1[j]) if i1 and isinstance(i1[j], dict) else {}
            d["racing"] = dict(finalist=j in pos, partial=float(f1[j]), n_seeds=len(seeds) if j in pos else first)
            if j in pos and i2 and isinstance(i2[pos[j]], dict):
                d.update({k: v for k, v in i2[pos[j]].items() if k != "racing"})
            infos.append(d)
        return out, infos

    evaluate_racing.racing = dict(first=first, keep=keep)
    return evaluate_racing


def racing_cost(pop, n_seeds, first=3, keep=0.25):
    """Fraction of the full evaluation (genome x seed evaluations) that racing simulates."""
    if keep >= 1 or first >= n_seeds:
        return 1.0
    k = max(1, min(pop, int(math.ceil(keep * pop))))
    return (pop * first + k * (n_seeds - first)) / (pop * n_seeds)
