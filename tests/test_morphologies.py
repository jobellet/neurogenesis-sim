"""Morphologies through NeuroM and navis (J7): the same tree from every reader, frames, and the way back."""
import numpy as np
import pytest

from neurogenesis.arbors import ArborStore, read_swc, write_swc
from neurogenesis.data.morphologies import from_navis, from_neurom, read_morphologies, to_navis

SWC = """# a soma, a dendrite with one branch point, an apical dendrite and an axon
1 1 0 0 0 5 -1
2 3 0 6 0 1 1
3 3 0 10 0 1 2
4 3 -3 14 0 0.5 3
5 3 3 14 0 0.5 3
6 2 0 -6 0 0.4 1
7 2 0 -20 0 0.3 6
8 4 6 0 0 1 1
9 4 30 0 2 1 8
"""
ASC = """("CellBody" (CellBody) (5 0 0 0) (0 5 0 0) (-5 0 0 0) (0 -5 0 0))
((Dendrite) (0 6 0 2) (0 10 0 2) ((-3 14 0 1) | (3 14 0 1)))
((Axon) (0 -6 0 0.8) (0 -20 0 0.6))
((Apical) (6 0 0 2) (30 0 2 2))
"""


@pytest.fixture
def swc(tmp_path):
    p = tmp_path / "cell.swc"
    p.write_text(SWC)
    return p


def _edges(s: ArborStore):
    """The tree without the order of its nodes."""
    at = [tuple(np.round(x, 4).tolist()) + (round(float(r), 4), int(c)) for x, r, c in zip(s.xyz, s.radius, s.compartment)]
    return sorted((at[i], at[p] if p >= 0 else None) for i, p in enumerate(s.parent.tolist()))


def _key(s):
    return sorted(map(repr, _edges(s)))


def test_every_reader_gives_the_same_tree(swc, tmp_path):
    import morphio
    import navis
    import neurom
    ref = read_swc(swc)
    assert ref.n_nodes == 9
    asc = tmp_path / "cell.asc"
    asc.write_text(ASC)
    for store in (from_neurom(neurom.load_morphology(str(swc))), from_neurom(morphio.Morphology(str(swc))),
                  from_navis(navis.read_swc(str(swc))), read_morphologies([swc]), read_morphologies([asc])):
        assert _key(store) == _key(ref)
    morphio.mut.Morphology(str(asc)).write(str(tmp_path / "cell.h5"))
    assert _key(read_morphologies([tmp_path / "cell.h5"])) == _key(ref)
    assert from_neurom(morphio.Morphology(str(swc))).labels == {4: "apical_dendrite"}


def test_several_cells_frame_and_compartments(swc, tmp_path):
    asc = tmp_path / "b.asc"
    asc.write_text(ASC)
    units = {"voxel_size": [0.5, 0.5, 0.5], "origin": [10.0, 0.0, 0.0], "mirror": [1]}
    s = read_morphologies([swc, asc], units=units, cells=[4, 2], compartment_map={4: 3})
    assert np.bincount(s.cell).tolist() == [0, 0, 9, 0, 9] and set(s.compartment.tolist()) == {1, 2, 3}
    a, b = s.select_cells([4]), s.select_cells([2])
    assert _key(a) == _key(b)
    raw = read_swc(swc)
    assert np.allclose(np.sort(a.xyz[:, 0]), np.sort(raw.xyz[:, 0] * 0.5 + 10)) and np.allclose(a.radius.max(), 2.5)
    assert np.allclose(np.sort(a.xyz[:, 1]), np.sort(-raw.xyz[:, 1] * 0.5))
    assert read_morphologies([swc], max_nodes_per_cell=7).n_nodes <= 9
    with pytest.raises(ValueError, match="cell indices"):
        read_morphologies([swc], cells=[0, 1])
    with pytest.raises(ValueError, match="unknown morphology format"):
        read_morphologies([tmp_path / "cell.stl"])


def test_navis_round_trip_and_lists(swc):
    import navis
    ref = read_swc(swc)
    n = to_navis(ref, 0)
    assert isinstance(n, navis.core.BaseNeuron) and n.n_nodes == 9
    assert n.cable_length == pytest.approx(ref.segment_lengths().sum(), rel=1e-5)
    assert _key(from_navis(n)) == _key(ref)
    two = from_navis(navis.NeuronList([n, navis.read_swc(str(swc))]), cells=[3, 1])
    assert np.bincount(two.cell).tolist() == [0, 9, 0, 9]
    assert from_navis([]).n_nodes == 0


def test_morphology_without_a_soma(tmp_path):
    import morphio
    p = tmp_path / "axon.swc"
    p.write_text("1 2 0 0 0 1 -1\n2 2 0 5 0 1 1\n3 2 0 9 0 1 2\n")
    s = from_neurom(morphio.Morphology(str(p)))
    assert _key(s) == _key(read_swc(p)) and np.sum(s.parent < 0) == 1


def test_written_swc_is_read_by_the_others(swc, tmp_path):
    import neurom
    out = tmp_path / "out.swc"
    write_swc(read_swc(swc), out)
    assert _key(from_neurom(neurom.load_morphology(str(out)))) == _key(read_swc(swc))
