"""EF1 racing: neutral parameters are a no-op, determinism, finalists, cost, and use inside evolve()."""
import numpy as np

from neurogenesis.evolution import evolve, finalists, racing, racing_cost


def _evaluate(calls=None):
    def ev(genomes, seeds):                      # fitness = mean over seeds of a deterministic per-seed value
        if calls is not None:
            calls.append((len(genomes), len(seeds)))
        f = np.array([np.mean([g["x"] + 0.01 * ((7 * s + int(100 * g["x"])) % 5) for s in seeds]) for g in genomes])
        return f, [dict(x=g["x"]) for g in genomes]
    return ev


def _pop(n=12):
    return [dict(x=float(v)) for v in np.linspace(0, 1, n)[::-1].copy()[np.random.default_rng(3).permutation(n)]]


def test_neutral_parameters_are_a_noop():
    ev = _evaluate()
    G, seeds = _pop(), tuple(range(10, 18))
    f0, i0 = ev(G, seeds)
    for kw in (dict(first=3, keep=1.0), dict(first=8, keep=0.25), dict(first=20, keep=0.5)):
        f, i = racing(ev, **kw)(G, seeds)
        assert np.array_equal(f, f0) and i == i0


def test_deterministic_and_finalists_first():
    G, seeds = _pop(), tuple(range(10, 18))
    r = racing(_evaluate(), first=2, keep=0.25)
    f1, i1 = r(G, seeds)
    f2, i2 = r(G, seeds)
    assert np.array_equal(f1, f2) and i1 == i2
    fin = [j for j, d in enumerate(i1) if d["racing"]["finalist"]]
    assert len(fin) == 3
    assert min(f1[fin]) > max(np.delete(f1, fin))                 # finalists rank above every other genome
    full, _ = _evaluate()(G, seeds)
    assert np.allclose(f1[fin], full[fin])                         # finalists get their mean over all seeds


def test_cost_and_number_of_evaluations():
    calls = []
    G, seeds = _pop(16), tuple(range(18))
    racing(_evaluate(calls), first=3, keep=0.25)(G, seeds)
    assert calls == [(16, 3), (4, 15)]
    assert abs(racing_cost(16, 18, 3, 0.25) - (16 * 3 + 4 * 15) / (16 * 18)) < 1e-12
    assert racing_cost(16, 18, 3, 1.0) == 1.0


def test_finalists_stable_ties():
    assert list(finalists([1.0, 2.0, 2.0, 0.5], 0.5)) == [1, 2]


def test_inside_evolve():
    base = {"g": {"a": 0.5, "b": 0.5}}
    genes = ((("g", "a"), 0.0, 1.0), (("g", "b"), 0.0, 1.0))

    def ev(genomes, seeds):
        f = np.array([-(g["g"]["a"] - 0.8) ** 2 - (g["g"]["b"] - 0.2) ** 2 for g in genomes])
        return f, [{} for _ in genomes]
    P1, h1 = evolve(base, genes, racing(ev, first=2, keep=0.5), pop=16, gens=5, seeds_per_gen=6, sigma=0.1)
    P2, h2 = evolve(base, genes, racing(ev, first=2, keep=0.5), pop=16, gens=5, seeds_per_gen=6, sigma=0.1)
    assert np.array_equal(P1, P2)
    assert h1[-1]["best"] >= h1[0]["best"]
