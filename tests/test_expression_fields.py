"""Gene-expression grids as fields (J8): file formats, missing voxels, registration, and stages driven by them."""
import zipfile

import numpy as np
import pytest

from neurogenesis.data.atlas import Ontology, structure_geometry
from neurogenesis.data.expression import (box_transform, expression_field, fill_missing, fit_transform, read_expression_grid,
                                          structure_centres)
from neurogenesis.fields import GridField, Transformed, field_from_dict
from neurogenesis.stages.base import run_schedule


def _write_mhd(folder, name, vol, spacing=(100, 100, 100)):
    (folder / f"{name}.raw").write_bytes(vol.astype("<f4").tobytes(order="F"))
    (folder / f"{name}.mhd").write_text(
        f"ObjectType = Image\nNDims = 3\nDimSize = {' '.join(map(str, vol.shape))}\nElementType = MET_FLOAT\n"
        f"ElementSpacing = {' '.join(map(str, spacing))}\nElementByteOrderMSB = False\nElementDataFile = {name}.raw\n")


def test_grid_in_a_zip(tmp_path):
    vol = np.random.default_rng(0).random((4, 5, 6)).astype(np.float32)
    for name, v in (("energy", vol), ("density", vol * 2)):
        _write_mhd(tmp_path, name, v)
    with zipfile.ZipFile(tmp_path / "g.zip", "w") as z:
        for f in ("energy.mhd", "energy.raw", "density.mhd", "density.raw"):
            z.write(tmp_path / f, f"grid/{f}")
    v, origin, spacing = read_expression_grid(tmp_path / "g.zip", "energy")
    assert np.array_equal(v, vol) and spacing.tolist() == [100, 100, 100] and origin.tolist() == [0, 0, 0]
    assert np.array_equal(read_expression_grid(tmp_path / "density.mhd")[0], vol * 2)
    for name in (None, "intensity"):
        with pytest.raises(ValueError, match="density.mhd"):
            read_expression_grid(tmp_path / "g.zip", name)


def test_voxel_centres_match_the_annotation_frame():
    vol = np.zeros((5, 5, 5))
    vol[2, 3, 1] = 7.0
    f = expression_field(vol, (100, 0, 0), (10, 20, 30), missing=None)
    g = structure_geometry((vol > 0).astype(int), None, [1], (100, 0, 0), (10, 20, 30))
    centre = np.mean(g.bounding_box(), axis=0)
    assert f.values(centre[None])[0] == pytest.approx(7.0)
    assert f.values(centre[None] + [5, 0, 0])[0] == pytest.approx(3.5)                   # half way to the next voxel


def test_missing_voxels_do_not_count():
    x = np.linspace(1, 2, 12)
    vol = np.broadcast_to(x[:, None, None], (12, 6, 6)).copy()
    holes = np.random.default_rng(1).random(vol.shape) < 0.3
    vol[holes] = -1.0
    vol[0, 0, 0] = np.nan
    pts = np.argwhere(np.ones(vol.shape)) + 0.5
    for smooth in (0.0, 1.0):
        got = expression_field(vol, (0, 0, 0), (1, 1, 1), smooth=smooth).values(pts)
        assert got.min() > 0.95 and np.corrcoef(got, pts[:, 0])[0, 1] > 0.99
    naive = expression_field(np.nan_to_num(vol, nan=-1.0), (0, 0, 0), (1, 1, 1), missing=None, smooth=1.0).values(pts)
    assert naive.mean() < 1.2 < got.mean()                                               # the test can see the error
    with pytest.raises(ValueError, match="no measured voxel"):
        expression_field(np.full((3, 3, 3), -1.0), (0, 0, 0), (1, 1, 1))


def test_fill_missing_and_percentile():
    d = np.zeros((1, 1, 7))
    d[0, 0, [0, 6]] = 2.0, 8.0
    out = fill_missing(d, d > 0)[0, 0]
    assert out.tolist() == [2, 2, 2, 5, 8, 8, 8]
    vol = np.arange(1000.0).reshape(10, 10, 10)
    f = expression_field(vol, (0, 0, 0), (1, 1, 1), percentile=90)
    assert f.data.max() == 1.0 and np.mean(f.data == 1.0) == pytest.approx(0.1, abs=0.01)
    half = np.zeros((10, 10, 10), bool)
    half[:5] = True
    g = expression_field(vol, (0, 0, 0), (1, 1, 1), percentile=100, mask=half)
    assert g.data[4, 9, 9] == 1.0 and g.data[0, 0, 0] == 0.0
    with pytest.raises(ValueError, match="nothing to scale"):
        expression_field(np.zeros((3, 3, 3)), (0, 0, 0), (1, 1, 1), percentile=99)


def test_transforms_recover_a_known_map():
    rng = np.random.default_rng(2)
    x = rng.random((8, 3)) * 100
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    b = np.array([5.0, -3.0, 40.0])
    m, o = fit_transform(x, 1.7 * x @ q.T + b, "similarity")
    assert np.allclose(m, 1.7 * q) and np.allclose(o, b)
    a = rng.normal(size=(3, 3))
    m, o = fit_transform(x, x @ a.T + b)
    assert np.allclose(m, a) and np.allclose(o, b)
    noisy, _ = fit_transform(x, 1.7 * x @ q.T + b + rng.normal(0, 0.5, x.shape), "similarity")
    assert np.allclose(noisy @ noisy.T, np.eye(3) * (noisy @ noisy.T)[0, 0]) and np.linalg.det(noisy) > 0
    with pytest.raises(ValueError, match="one plane"):
        fit_transform(x * [1, 1, 0], x)
    m, o = box_transform(((0, 0, 0), (10, 10, 5)), ((100, 100, 100), (300, 200, 200)))
    assert np.allclose(np.diag(m), 20) and np.allclose(m @ [5, 5, 2.5] + o, [200, 150, 150])
    m, o = box_transform(((0, 0, 0), (10, 10, 5)), ((100, 100, 100), (300, 200, 200)), uniform=False)
    assert np.allclose(m @ [10, 10, 5] + o, [300, 200, 200])


def test_registration_between_two_atlases():
    """The same structures at two sizes: landmarks give the map, and a gene measured in one is read in the other."""
    onto = Ontology.from_json([{"id": 1, "acronym": "r", "children": [{"id": i, "acronym": f"s{i}"} for i in range(2, 7)]}])
    young = np.zeros((20, 20, 20), int)
    for i, (x, y, z) in zip(range(2, 7), ((2, 2, 2), (14, 3, 4), (3, 14, 5), (5, 4, 15), (13, 13, 13))):
        young[x:x + 4, y:y + 4, z:z + 4] = i
    old = np.kron(young, np.ones((2, 2, 2), int))[:, :, ::-1]                             # twice the size, one axis mirrored
    names = [f"s{i}" for i in range(2, 7)]
    a = structure_centres(old, onto, names, (0, 0, 0), (1, 1, 1))
    b = structure_centres(young, onto, names, (0, 0, 0), (1, 1, 1))
    gene = expression_field((young == 4).astype(float), (0, 0, 0), (1, 1, 1), missing=None)
    in_old = Transformed(gene, *fit_transform(a, b))
    inside = (np.argwhere(old == 4) + 0.5)
    # the outermost half voxels are interpolated with the empty voxels around the structure: 0.75 per axis there
    assert in_old.values(inside).min() == pytest.approx(0.75 ** 3) and in_old.values(inside).max() == pytest.approx(1.0)
    assert in_old.values(np.argwhere(old == 6) + 0.5).max() < 0.01


def test_transformed_field_is_saved_with_a_project():
    f = Transformed(GridField(np.arange(27.0).reshape(3, 3, 3), [0, 0, 0], [1, 1, 1], "linear"), np.eye(3) * 0.5, [0.1, 0, 0])
    g = field_from_dict(f.to_dict())
    p = np.random.default_rng(0).random((20, 3)) * 4
    assert np.array_equal(f.values(p), g.values(p)) and f.bind({}) is f
    with pytest.raises(ValueError, match="matrix"):
        Transformed(f, np.eye(2), [0, 0, 0])


def test_measured_expression_decides_cell_types():
    vol = np.zeros((10, 10, 10))
    vol[5:] = 4.0
    atlas = expression_field(vol, (0, 0, 0), (100, 100, 100), percentile=99)
    m, b = box_transform(((0, 0, 0), (50, 50, 50)), ((0, 0, 0), (1000, 1000, 1000)))
    project = {
        "name": "p", "seed": 1, "geometry": {"box": {"type": "Box", "center": [25, 25, 25], "size": [50, 50, 50]}},
        "fields": {"geneA": Transformed(atlas, m, b).to_dict()},
        "schedule": [
            {"name": "seed", "operator": "seed_cells", "params": {"N": 300, "geometry": "box"}},
            {"name": "genes", "operator": "express", "params": {"K": 1, "decay": 1.0, "activation": "hill", "hill_n": 4.0, "hill_k": 0.5,
                                            "morphogens": [{"field": {"type": "Field", "name": "geneA"}, "weights": [1.0]}]}},
            {"name": "types", "operator": "differentiate", "params": {"types": [{"type_id": 2}, {"type_id": 1, "condition": "field_geneA > 0.5"}]}}]}
    t = run_schedule(project, {}, seed=1)
    assert np.array_equal(t.cell_type == 1, t.positions[:, 0] > 25.0) and 100 < np.sum(t.cell_type == 1) < 200
    high = t.expression[:, 0] > 0.5
    assert np.array_equal(high, t.cell_type == 1) and t.expression[high, 0].mean() > 0.85
