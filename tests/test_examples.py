"""The examples run and do what they claim."""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_topographic_map_example(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "examples" / "topographic_map.py"), "--cpu", "--out", str(tmp_path)],
                       capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    lines = [l for l in r.stdout.splitlines() if l.startswith("stimulus")]
    u0, u1 = (float(l.rsplit(" ", 1)[1]) for l in lines)
    assert u0 < 0.3 and u1 > 0.7                                           # the map is topographic
    assert (tmp_path / "network.json").exists() and (tmp_path / "module.json").exists()


def test_layered_sheet_example(tmp_path):
    import json
    r = subprocess.run([sys.executable, str(ROOT / "examples" / "layered_sheet.py"), "--cpu", "--out", str(tmp_path)],
                       capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "project.json").exists()
    assert (tmp_path / "network.json").exists()
    assert (tmp_path / "stats.json").exists()

    with open(tmp_path / "stats.json", "r", encoding="utf-8") as f:
        stats = json.load(f)

    # Validate cell types (excitatory across layers + superficial inhibitory interneurons)
    cells_per_type = stats["cells_per_type"]
    assert len(cells_per_type) == 4
    assert all(c > 0 for c in cells_per_type)
    assert stats["total_cells"] == sum(cells_per_type)

    # Validate both excitatory and inhibitory synapses exist
    assert stats["inhibitory_synapses"] > 0
    assert stats["excitatory_synapses"] > 0
    assert stats["inhibitory_synapses"] + stats["excitatory_synapses"] == stats["total_synapses"]

    # Validate layer-to-layer connection matrix
    conn_matrix = stats["connection_matrix"]
    assert len(conn_matrix) == 4 and all(len(row) == 4 for row in conn_matrix)
    assert stats["total_synapses"] > 0
    assert sum(sum(row) for row in conn_matrix) == stats["total_synapses"]

    # Validate delay distribution
    assert stats["delay_min"] >= 1
    assert stats["delay_max"] <= 31
    assert stats["delay_min"] <= stats["delay_mean"] <= stats["delay_max"]

    # Validate birth cycle predicts laminar depth (rank correlation >= 0.8)
    assert stats["birth_order_rank_corr"] >= 0.8


def test_layered_sheet_birth_order_predicts_layer_across_seeds(tmp_path):
    """Birth cycle consistently predicts laminar depth (inside-out, Spearman r >= 0.8) across 5 seeds."""
    from neurogenesis.stages.base import run_schedule
    sys.path.insert(0, str(ROOT))
    from examples.layered_sheet import build_project, _spearmanr

    proj = build_project()
    proj_dict = proj.to_dict()

    correlations = []
    for seed in [42, 101, 7, 1234, 999]:
        tissue = run_schedule(proj_dict, genome=proj.genome, seed=seed)
        corr, _ = _spearmanr(tissue.generation, tissue.positions[:, 2])
        correlations.append(corr)
        # Verify both excitatory and inhibitory synapses are formed in every seed
        assert np.sum(tissue.connectivity.weight < 0) > 0
        assert np.sum(tissue.connectivity.weight > 0) > 0

    assert all(c >= 0.8 for c in correlations)
    assert np.mean(correlations) >= 0.85




def _run_example(name, tmp_path, *args):
    import json
    r = subprocess.run([sys.executable, str(ROOT / "examples" / name), "--cpu", "--out", str(tmp_path), *args],
                       capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "project.json").exists() and (tmp_path / "network.json").exists()
    return json.loads((tmp_path / "stats.json").read_text())


def test_hand_built_network_example(tmp_path):
    """G2.4: a fully hand-built ring compiles, validates (Dale) and propagates activity in order."""
    stats = _run_example("hand_built_network.py", tmp_path)
    assert stats["neurons"] == 17 and stats["synapses"] > 12
    assert stats["propagates_in_order"]


def test_hand_drawn_column_example(tmp_path):
    """G2.1: cells per layer follow the hand-drawn thicknesses; genes set the inhibitory fraction of each layer."""
    stats = _run_example("hand_drawn_column.py", tmp_path)
    counts = np.asarray(stats["cells_per_layer"], float)
    np.testing.assert_allclose(counts / counts.sum(), [0.3, 0.3, 0.4], atol=0.06)
    f = stats["inhibitory_fraction"]
    assert f[0] < 0.15 and 0.2 < f[1] < 0.6 and f[2] > 0.7               # genes -3, 0, +1.5
    assert stats["genes"] == [["inhibitory_bias", "L0"], ["inhibitory_bias", "L1"], ["inhibitory_bias", "L2"]]


def test_hand_drawn_column_genes_change_fates():
    sys.path.insert(0, str(ROOT))
    from examples.hand_drawn_column import build_project, layer_stats
    from neurogenesis.stages.base import run_schedule
    p = build_project(inh_genes=(3.0, 3.0, -3.0))
    f = layer_stats(run_schedule(p.to_dict(), p.genome, 1))["inhibitory_fraction"]
    assert f[0] > 0.8 and f[1] > 0.8 and f[2] < 0.15


def test_pinwheel_sheet_example(tmp_path):
    """G2.2: density follows the hand-placed pinwheels and the map's pinwheels are recovered."""
    stats = _run_example("pinwheel_sheet.py", tmp_path)
    assert stats["density_ratio"] > 1.5
    assert sorted(stats["pinwheel_charges"]) == [-0.5, -0.5, 0.5, 0.5]
    found = np.asarray(stats["pinwheels_found"])
    centres = np.array([[3.0, 3.0], [7.0, 7.0], [3.0, 7.0], [7.0, 3.0]])
    assert np.all(np.min(np.linalg.norm(found[:, None] - centres[None], axis=-1), axis=0) < 0.2)


def test_evolved_development_example(tmp_path):
    """G2.3: a fully genetic schedule (genes collected automatically) improves under island evolution."""
    stats = _run_example("evolved_development.py", tmp_path)
    assert stats["final_best"] > stats["first_best"] + 0.3
    assert ["div"] in stats["genes"] and ["p0"] in stats["genes"] and ["div2"] in stats["genes"]
    assert stats["cells_type1"] > 0 and stats["synapses"] > 0


def test_cross_scale_discovery_example(tmp_path):
    """Flagship Track 2: receptor expression and pharmacology evolve to match LFP alpha resonance."""
    stats = _run_example("cross_scale_discovery.py", tmp_path)
    assert stats["final_best"] > stats["first_best"] + 0.2
    assert "drug_dose" in stats["best_genome"] and "g_ampa" in stats["best_genome"]
    assert (tmp_path / "project.json").exists()
    assert (tmp_path / "network.json").exists()


def test_retinothalamic_step_by_step_cli(tmp_path):
    """Retina -> relay CLI stage-slicing: steps 0->1 and 1->2 advance correctly through --from-stage and --until-stage."""
    import subprocess
    r1 = subprocess.run([sys.executable, str(ROOT / "examples" / "retinothalamic.py"), "--cpu", "--seed", "0",
                         "--small", "--from-stage", "start", "--until-stage", "proliferate",
                         "--out", str(tmp_path / "step_01.ngb")], capture_output=True, text=True, cwd=tmp_path)
    assert r1.returncode == 0, r1.stderr
    assert (tmp_path / "step_01.ngb").exists()
    r2 = subprocess.run([sys.executable, str(ROOT / "examples" / "retinothalamic.py"), "--cpu", "--seed", "0",
                         "--small", "--in", str(tmp_path / "step_01.ngb"),
                         "--from-stage", "proliferate", "--until-stage", "express",
                         "--out", str(tmp_path / "step_02.ngb")], capture_output=True, text=True, cwd=tmp_path)
    assert r2.returncode == 0, r2.stderr
    assert (tmp_path / "step_02.ngb").exists()


def test_retinothalamic_example(tmp_path):
    """Retina -> relay example: the four conditions develop (small tissue, 2 seeds) and every metric is finite."""
    import json
    r = subprocess.run([sys.executable, str(ROOT / "examples" / "retinothalamic.py"), "--cpu", "--small", "--seeds", "2",
                        "--out", str(tmp_path)], capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    stats = json.loads((tmp_path / "stats.json").read_text())
    assert (tmp_path / "project.json").exists()
    assert set(stats["summary"]) == {"WT", "b2KO", "TTX", "EphAKO"}
    for cond, rows in stats["per_seed"].items():
        assert len(rows) == 2
        for row in rows:
            assert all(np.isfinite(row[k]) for k in ("mosaic_nnri", "r_x", "r_y", "topo_error", "separation")), (cond, row)
            assert row["n_rgc"] > 10 and row["n_retinal_synapses"] > 0
    assert stats["summary"]["WT"]["r_x"][0] > 0.5 and abs(stats["summary"]["EphAKO"]["r_x"][0]) < 0.3


def test_retinothalamic_map_from_expression():
    """--map-source expression: the expression_gradient rule reads EphA / EphB (B = 0), so WT has a map and the EphA
    knockout (gene at 0 in every cell) loses its x axis; the default B projects are not affected."""
    sys.path.insert(0, str(ROOT))
    from examples.retinothalamic import build_project, run, summary
    from neurogenesis.stages.base import run_schedule
    p = build_project("EphAKO", 0, n_prog=45, n_relay=100, n_waves=1, wave_ticks=250, map_source="expression")
    t = run_schedule(p.to_dict(), p.genome, 0)
    assert t.expression_names == ["fate", "EphA", "EphB"] and not t.expression[:, 1].any()
    assert "expression_gradient" not in str(build_project("WT", 0).to_dict())
    s = summary(run(range(2), small=True, conditions=("WT", "EphAKO"), map_source="expression"))
    assert s["WT"]["r_x"][0] > 0.5 and s["WT"]["r_y"][0] > 0.5 and abs(s["EphAKO"]["r_x"][0]) < 0.3


def test_retinothalamic_map_from_ligand_matching():
    """--map-source ligand: EphA (+ EphA3) / EphB matched to relay ephrin gradients by the ligand_matching rule. WT has
    a map, the EphA knockout loses x, the EphA3 knock-in in half the RGCs duplicates the x map (knock-in axons offset in
    both retinal thirds, each population in order); the B and expression projects carry no EphA3 gene."""
    sys.path.insert(0, str(ROOT))
    from examples.retinothalamic import build_project, run, summary
    from neurogenesis.stages.base import run_schedule
    p = build_project("EphA3ki", 0, n_prog=45, n_relay=100, n_waves=1, wave_ticks=250, map_source="ligand")
    t = run_schedule(p.to_dict(), p.genome, 0)
    assert t.expression_names == ["fate", "EphA", "EphB", "EphA3"]
    on = t.expression[t.region == 0, 3] > 0.01
    assert 0.3 < on.mean() < 0.7                                     # interspersed half of the retinal cells
    for ms in ("B", "expression"):
        d = str(build_project("WT", 0, map_source=ms).to_dict())
        assert "ligand_matching" not in d and "EphA3" not in d
    with pytest.raises(ValueError, match="ligand"):
        build_project("EphA3ki", 0)
    s = summary(run(range(2), small=True, conditions=("WT", "EphAKO", "EphA3ki"), map_source="ligand"))
    assert s["WT"]["r_x"][0] > 0.5 and s["WT"]["r_y"][0] > 0.5 and abs(s["EphAKO"]["r_x"][0]) < 0.3
    assert "offset_nasal" not in s["WT"]
    ki = s["EphA3ki"]
    assert ki["offset_nasal"][0] > 0.15 and ki["offset_temporal"][0] > 0.15
    assert ki["r_x_ki"][0] > 0.4 and ki["r_x_wt"][0] > 0.4


def test_retinothalamic_waves_reach_the_stage():
    """The example's refinement stage honours its `waves` settings from a schedule (wave speed changes the weights)."""
    sys.path.insert(0, str(ROOT))
    from examples.retinothalamic import build_project
    from neurogenesis.stages.base import run_schedule
    sums = []
    for speed in (0.4, 100.0):
        p = build_project("WT", 0, n_prog=45, n_relay=100, n_waves=1, wave_ticks=250).to_dict()
        names = [s["name"] for s in p["schedule"]]
        p["schedule"] = p["schedule"][:names.index("refine_0") + 1]
        p["schedule"][-1]["params"]["waves"]["speed"] = speed
        sums.append(int(np.abs(run_schedule(p, p["genome"], 0).connectivity.weight).sum()))
    assert sums[0] != sums[1]


def test_retinothalamic_with_an_atlas_shaped_relay(tmp_path):
    """The relay can take its shape from an annotation atlas (synthetic here): cut a structure, fit it into the
    model's relay box, grow the example in it; every relay cell lies inside the atlas shape."""
    import json
    vol = np.zeros((30, 20, 16), np.uint16)
    i, j, k = np.meshgrid(np.arange(30), np.arange(20), np.arange(16), indexing="ij")
    vol[((i - 15) / 12.0) ** 2 + ((j - 10) / 7.0) ** 2 + ((k - 8) / 5.0) ** 2 <= 1] = 7      # toy nucleus
    np.savez(tmp_path / "atlas.npz", annotation=vol, origin=np.zeros(3), voxel_size=np.full(3, 20.0))
    (tmp_path / "onto.json").write_text(json.dumps({"msg": [{"id": 1, "acronym": "root", "children": [
        {"id": 7, "acronym": "TOY", "name": "toy nucleus", "children": []}]}]}))
    r = subprocess.run([sys.executable, str(ROOT / "examples" / "atlas_relay_mask.py"), "--annotation",
                        str(tmp_path / "atlas.npz"), "--ontology", str(tmp_path / "onto.json"), "--structure", "TOY",
                        "--out", str(tmp_path / "mask.npz")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    sys.path.insert(0, str(ROOT))
    from examples.retinothalamic import RELAY, build_project, measure, volume_matched_box
    from neurogenesis.geometry.voxel import VoxelMaskGeometry
    from neurogenesis.stages.base import run_schedule
    mask = tmp_path / "mask.npz"
    p = build_project("WT", 0, n_prog=45, n_relay=100, n_waves=1, wave_ticks=250, relay_mask=mask)
    t = run_schedule(p.to_dict(), p.genome, 0)
    geom = VoxelMaskGeometry.from_npz(str(mask))
    assert np.all(geom.contains(t.positions[t.cell_type == RELAY]))
    m = measure(t, relay_mask=mask)
    assert m["n_retinal_synapses"] > 0 and m["r_x"] > 0.5 and m["r_y"] > 0.5
    assert np.isfinite(m["topo_error_feasible"])
    center, size = volume_matched_box(mask)
    assert np.isclose(np.prod(size), geom.mask.sum() * np.prod(geom.pitch), rtol=1e-6)
    box = dict(center=center.tolist(), size=size.tolist())
    bp = build_project("WT", 0, n_prog=45, n_relay=100, n_waves=1, wave_ticks=250, relay_box=box)
    bt = run_schedule(bp.to_dict(), bp.genome, 0)
    blo = center - size / 2
    assert np.all((bt.positions[bt.cell_type == RELAY] >= blo) &
                  (bt.positions[bt.cell_type == RELAY] <= blo + size))
    bm = measure(bt, relay_box=box)
    assert np.isfinite(bm["topo_error_feasible"])


def test_allen_annotation_unpack_and_manifest(tmp_path):
    """The P4 atlas manifest is valid, and the unpack script writes only annotation.mhd / .raw from a (toy) zip that
    neurogenesis.data.atlas then reads."""
    import zipfile
    from neurogenesis.data import load_manifest
    from neurogenesis.data.atlas import read_volume
    m = load_manifest(ROOT / "examples" / "datasets" / "allen-devmouse-p4.json")
    assert {f["name"] for f in m["files"]} == {"P4_DevMouse2012_annotation.zip", "structure_graph_17.json"}
    assert all(len(f["sha256"]) == 64 and f["size"] > 0 for f in m["files"])
    vol = np.arange(4 * 3 * 2, dtype="<u4").reshape(2, 3, 4)                   # file order: x fastest
    mhd = ("ObjectType = Image\nNDims = 3\nBinaryData = True\nBinaryDataByteOrderMSB = False\nCompressedData = False\n"
           "Offset = 0 0 0\nElementSpacing = 16 16 20\nDimSize = 4 3 2\nElementType = MET_UINT\n"
           "ElementDataFile = annotation.raw\n")
    with zipfile.ZipFile(tmp_path / "toy.zip", "w") as z:
        z.writestr("annotation.mhd", mhd)
        z.writestr("annotation.raw", vol.tobytes())
        z.writestr("../outside.txt", "not extracted")
    r = subprocess.run([sys.executable, str(ROOT / "examples" / "allen_unpack_annotation.py"), str(tmp_path / "toy.zip"),
                        "--out", str(tmp_path / "out")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["annotation.mhd", "annotation.raw"]
    assert not (tmp_path / "outside.txt").exists()
    v, origin, spacing = read_volume(tmp_path / "out" / "annotation.mhd")
    assert v.size == 24 and set(np.unique(v)) == set(range(24)) and np.allclose(spacing, [16, 16, 20])


# Synthetic stand-in for the RetinalMap files (same layout, old Mac line endings, made-up numbers): the real data are
# GPL-2.0 and fetched with a manifest (examples/datasets/hjorth2015-retinalmap.json), so tests never need them.
_GRAD_HEAD = ("Species,Structure,Axis,Stage,Method,Molecule,Present,C0,C1,C2,C3,Status,WT,Isl2homozygous,"
              "Isl2heterozygous,ephrinA2mm,ephrinA5mm,ephrinA2mmA5mm,TKO,Beta2KO,Math5,Source,Notes,Age,plotColour")
_GRAD_ROWS = [
    "Mouse,Retina,NT,P1,mRNA,EphA4,1,1.0,0,0,1,Made,1,1,1,1,1,1,1,1,1,toy,,,[0 0 0]",
    "Mouse,Retina,NT,P1,mRNA,EphA5,1,0,2.0,2.5,1,Made,1,1,1,1,1,1,1,1,1,toy,,,[0 0 0]",
    "Mouse,Retina,NT,P1,mRNA,EphA3-Isl2,1,2.0,0,0,1,Made,0,0.4,0,0,0,0,0,0,0,toy,,,[0 0 0]",
    "Mouse,Retina,NT,P1,mRNA,EphA3-Isl2,1,1.0,0,0,1,Made,0,0,0.4,0,0,0,0,0,0,toy,,,[0 0 0]",
    "Mouse,SC,AP,P1,In-situ,ephrinA5,1,0,1.0,2.0,1,Made,1,1,1,1,0,0,0,1,1,toy,,,[0 0 0]",
    "N/A,Retina,DV,,,EphB,1,0,1,1,1,,1,1,1,1,1,1,1,1,1,,,,[0 0 0]",
    "N/A,SC,ML,,,ephrinB,1,0,1,1,0,,1,1,1,1,1,1,1,1,1,,,,[0 0 0]",
]
_TZ = {"wt.csv": "10,90\r50,50\r90,10", "ki.ki.csv": "10,45,90\r50,30,65\r90,5,40",
       "ki.+.csv": "10,75,92,NaN\r50,35,55,NaN\r90,NaN,NaN,8"}


def _fake_retinalmap(root, zipped):
    import zipfile
    files = {"RetinalMap-master/gradients/Eph-ephrins-both-axis-JH.csv": "\r".join([_GRAD_HEAD] + _GRAD_ROWS)}
    files.update({f"RetinalMap-master/LemkeIsl2Injections/{k}": v for k, v in _TZ.items()})
    if not zipped:
        for name, txt in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(txt)
        return root
    inner = root / "RetinalMap-master.zip"
    with zipfile.ZipFile(inner, "w") as z:
        for name, txt in files.items():
            z.writestr(name, txt)
    d = root / "ds"
    d.mkdir()
    with zipfile.ZipFile(d / "modeldb-183251.zip", "w") as z:       # ModelDB layout: the repository zip inside
        z.write(inner, "weblink/RetinalMap-master.zip")
    return d


def test_retinocollicular_knockin_loads_and_compares(tmp_path):
    """The knock-in example reads the RetinalMap layout (nested zip or unpacked, Mac line endings), builds the
    measured-gradient sheets, grows the map with ligand_matching, and compares termination zones: WT is ordered
    (nasal -> posterior), the knock-in's Isl2+ zones are anterior to its Isl2- zones, both inputs give the same result."""
    sys.path.insert(0, str(ROOT))
    from examples.retinocollicular_knockin import load_gradients, load_tz, run, summary
    zipped = _fake_retinalmap(tmp_path, zipped=True)
    (tmp_path / "plain").mkdir()
    plain = _fake_retinalmap(tmp_path / "plain", zipped=False)
    assert len(load_gradients(zipped)) == len(_GRAD_ROWS)
    het = load_tz(zipped, "Isl2heterozygous")
    assert het.shape == (3, 4) and np.isnan(het[2, 1]) and np.isclose(het[2, 3], 0.08)
    a = run(zipped, range(2), small=True)
    b = run(plain, range(2), small=True)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    wt = np.asarray(a["WT"]["per_seed"][0]["tz"])[:, 1]
    assert wt[0] > 0.7 and wt[-1] < 0.3
    ki = np.asarray([p["tz"] for p in a["Isl2homozygous"]["per_seed"]])
    assert np.all(ki[:, :, 0] < ki[:, :, 1])
    s = summary(a)
    assert s["WT"]["rmse"][0] < 0.15 and np.isfinite(s["Isl2heterozygous"]["rmse"][0])
    assert np.isnan(s["Isl2homozygous"]["collapse_data"]) and np.isclose(s["Isl2heterozygous"]["collapse_data"], 0.9)


def test_retinocollicular_knockin_cli(tmp_path):
    d = _fake_retinalmap(tmp_path, zipped=True)
    r = subprocess.run([sys.executable, str(ROOT / "examples" / "retinocollicular_knockin.py"), "--data", str(d),
                        "--small", "--seeds", "2", "--competition", "0.5", "--out", str(tmp_path / "out")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    stats = json.loads((tmp_path / "out" / "stats.json").read_text())
    assert stats["competition"] == 0.5 and set(stats["summary"]) == {"WT", "Isl2homozygous", "Isl2heterozygous"}
    assert (tmp_path / "out" / "tz.png").stat().st_size > 1000


def test_retinocollicular_knockin_energy_model_cli(tmp_path):
    """--model energy: the stochastic_wiring stage on the measured-gradient sheets (small, synthetic RetinalMap files);
    stats record the model and its settings, WT is ordered (nasal -> posterior)."""
    d = _fake_retinalmap(tmp_path, zipped=True)
    r = subprocess.run([sys.executable, str(ROOT / "examples" / "retinocollicular_knockin.py"), "--data", str(d),
                        "--model", "energy", "--small", "--seeds", "1", "--out", str(tmp_path / "out")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    stats = json.loads((tmp_path / "out" / "stats.json").read_text())
    assert stats["model"] == "energy" and stats["energy_settings"]["steps_per_target"] == 300
    wt = np.asarray(stats["results"]["WT"]["per_seed"][0]["tz"], float)[:, 1]
    assert wt[0] > wt[-1] + 0.3


def test_two_maps_collapse_finds_where_two_clusters_merge():
    """two_maps_collapse (method of Hjorth et al. 2015): strips with two well separated, bell-shaped target clusters
    count as two maps; the collapse point is the first strip with one cluster."""
    sys.path.insert(0, str(ROOT))
    from examples.retinocollicular_knockin import two_maps_collapse
    from neurogenesis.tissue import SparseConnectivity, Tissue
    n = 400
    rx = (np.arange(n) + 0.5) / n
    t = Tissue.empty()
    t.add_cells(n + 100, positions=np.r_[np.c_[rx, np.zeros((n, 2))], np.c_[np.linspace(0, 1, 100), np.zeros(100), np.full(100, 10.0)]],
                region=np.repeat([0, 1], [n, 100]))
    bump = [-6, -4, -3, -2, -2, -1, -1, -1, 0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 4, 6]    # bell-shaped TZ (target offsets)
    pre, post = [], []
    for i, x in enumerate(rx):                                   # two TZs 0.4 apart below x = 0.6, one above
        targets = [20 + o for o in bump] + [60 + o for o in bump] if x < 0.6 else [40 + o for o in bump]
        pre += [i] * len(targets)
        post += [n + j for j in targets]
    t.connectivity = SparseConnectivity(np.array(pre, np.int32), np.array(post, np.int32), np.ones(len(pre), np.int32),
                                        np.ones(len(pre), np.int32))
    cp, flags = two_maps_collapse(t, n_bins=20)
    assert 0.6 <= cp <= 0.65 and flags[:12] == [1.0] * 12 and flags[12:] == [0.0] * 8


def test_elife_retina_ephrin_reader(tmp_path):
    """The .xlsx reader (zipfile + XML, no spreadsheet library) and the eLife 59754 layout: WT N / C / T means per
    gene (synthetic numbers); the measured shape is applied with the file's amplitude at the nasal sample."""
    import zipfile
    sys.path.insert(0, str(ROOT))
    from examples.retinocollicular_knockin import load_elife_retina_ephrin, retina_ephrin_elife, load_gradients
    strings = ["Efna2", "Efna3", "Efna5", "WT", "N", "C", "T"]
    def c(ref, v):
        return f'<c r="{ref}" t="s"><v>{strings.index(v)}</v></c>' if isinstance(v, str) else f'<c r="{ref}"><v>{v}</v></c>'
    cols = "BCDEFGHIJ"
    head = [c("B1", "Efna2"), c("E1", "Efna3"), c("H1", "Efna5")]
    grp = [c("B2", "WT"), c("E2", "WT"), c("H2", "WT")]
    pos = [c(f"{cols[i]}3", "NCT"[i % 3]) for i in range(9)]
    vals = {"Efna2": (1, 0.8, 0.6), "Efna3": (1, 1, 1), "Efna5": (1, 0.5, 0.25)}
    rows = []
    for k in range(2):                                      # two animals, same numbers
        cells = []
        for gi, g in enumerate(("Efna2", "Efna3", "Efna5")):
            for j in range(3):
                if j == 0 and k == 1:
                    continue                                # nasal left blank after the first row, as in the source
                cells.append(c(f"{cols[3 * gi + j]}{4 + k}", vals[g][j]))
        rows.append(f'<row r="{4 + k}">' + "".join(cells) + "</row>")
    sheet = ('<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
             f'<row r="1">{"".join(head)}</row><row r="2">{"".join(grp)}</row><row r="3">{"".join(pos)}</row>'
             + "".join(rows) + "</sheetData></worksheet>")
    sst = ('<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
           + "".join(f"<si><t>{t}</t></si>" for t in strings) + "</sst>")
    f = tmp_path / "elife-59754-fig1-data1-v1.xlsx"
    with zipfile.ZipFile(f, "w") as z:
        z.writestr("xl/worksheets/sheet1.xml", sheet)
        z.writestr("xl/sharedStrings.xml", sst)
    nct = load_elife_retina_ephrin(tmp_path)
    assert nct == {"Efna2": (1.0, 0.8, 0.6), "Efna3": (1.0, 1.0, 1.0), "Efna5": (1.0, 0.5, 0.25)}
    d = _fake_retinalmap(tmp_path / "rm", zipped=False) if (tmp_path / "rm").mkdir() is None else None
    rows_ = [dict(r) for r in load_gradients(d)]
    x = np.array([1 / 6, 0.5, 5 / 6])
    out = retina_ephrin_elife(rows_ + [dict(Species="Mouse", Structure="Retina", Axis="NT", Molecule="ephrinA5",
                                            Present=1.0, C0=0.0, C1=1.0, C2=0.0, C3=0.0, WT=1.0, Isl2homozygous=1.0,
                                            Isl2heterozygous=1.0)], nct, x)
    assert np.allclose(out, [1.0, 0.5, 0.25])               # only ephrin-A5 present in the toy file, amplitude 1


def test_meg_laminar_depth_example(tmp_path):
    """The CLI runs; layer I input onto apical tufts has a defined MEG depth below lamina I (its current runs down the
    dendrite), layer IV input onto passing dendrites a much smaller net moment; same seed, same result."""
    sys.path.insert(0, str(ROOT))
    from examples.meg_laminar_depth import run
    r = run(cells_per_class=60, synapses_per_cell=5)
    l1, l4 = r["inputs"]["L1 input"], r["inputs"]["L4 input"]
    assert l1["synapse_laminae"] == ["I"] and l1["depth_defined"] and l1["best_surface_lamina"] != "I"
    assert abs(l4["moment_per_synapse_fAm"]) < 0.5 * abs(l1["moment_per_synapse_fAm"])
    assert r["inputs"]["L1 input"]["moment_per_synapse_fAm"] < 0 < l1["current_centre_depth_mm"]
    assert run(cells_per_class=60, synapses_per_cell=5) == r
    out = subprocess.run([sys.executable, str(ROOT / "examples" / "meg_laminar_depth.py"), "--cells-per-class", "30",
                          "--synapses-per-cell", "3", "--out", str(tmp_path / "r.json")],
                         capture_output=True, text=True, cwd=tmp_path)
    assert out.returncode == 0, out.stderr
    assert len(json.loads((tmp_path / "r.json").read_text())["runs"]) == 9


def test_meg_folded_sheet_example():
    """Coarse sheet: the flat sheet is the reference (relative field 1); a strip across deep folds cancels more than on
    a flat sheet; a beam along the folds ranges widely with its position on the fold."""
    sys.path.insert(0, str(ROOT))
    from examples.meg_folded_sheet import run
    r = run(spacing_mm=0.4)
    s = {(x["wavelength_mm"], x["amplitude_mm"], x["shape"], x["sensors"]): x for x in r["summary"]}
    for key, x in s.items():
        if key[1] == 0.0:
            assert x["relative_to_flat"][1] == pytest.approx(1.0)
    strip_flat, strip_deep = s[(2.0, 0.0, "strip", "SQUID-like")], s[(2.0, 2.0, "strip", "SQUID-like")]
    assert strip_deep["cancellation_index"][0] < 0.6 * strip_flat["cancellation_index"][0]
    beam = s[(2.0, 1.0, "beam", "SQUID-like")]
    assert beam["positions"] == 8 and beam["relative_to_flat"][2] > 3 * beam["relative_to_flat"][1]


def test_meg_v1_laminar_example_sphere():
    """Sphere-model quick run: CSD, MEG and the depth comparison are produced; without noise the laminar family chosen
    by MEG follows the centre of the primary current in most windows; MEG's first granular decision comes after the
    onset of the layer IV synaptic input; deterministic."""
    sys.path.insert(0, str(ROOT))
    from examples import meg_v1_laminar as m
    r = m.run("sphere")
    s = m.summary(r)
    clean = [x for x in s if x["snr_db"] == "None"][0]
    assert clean["meg_equals_current_centre"] > 0.75
    t_l4 = clean["synapse_sequence"][0]
    assert t_l4[1] == "granular"
    granular = [t for t, lab in clean["meg_sequence"] if lab == "granular"]
    assert granular and granular[0] > t_l4[0]
    p = r["patches"][0]
    assert 5 < p["peak_moment_nAm"] < 20 and len(p["csd"]) == m.TICKS
    assert m.summary(m.run("sphere")) == s


def _fake_neuron(path, depth_um, apical_um, basal_um=150.0):
    """A pyramidal-like SWC: soma, an apical dendrite towards -y (the slice's pia side) with an oblique branch, and a
    basal dendrite."""
    rows = [(1, 1, 0.0, 0.0, 0.0, 8.0, -1)]
    k = 1
    for i in range(1, 41):
        k += 1
        rows.append((k, 4, 0.0, -apical_um * i / 40, 0.0, 1.5, k - 1))
    branch = k - 20
    for i in range(1, 11):
        k += 1
        rows.append((k, 4, 8.0 * i, rows[branch - 1][3] - 2.0 * i, 0.0, 0.8, branch if i == 1 else k - 1))
    for i in range(1, 16):
        k += 1
        rows.append((k, 3, 3.0 * i, basal_um * i / 15, 0.0, 0.8, 1 if i == 1 else k - 1))
    Path(path).write_text("\n".join(" ".join(str(v) for v in r) for r in rows))


def test_meg_human_neurons_example_on_synthetic_cells(tmp_path):
    """The analysis runs on SWC files in the Allen layout (no download): per-class table and population; apical input
    to a deep cell has its current centre between the synapses and the soma, below the input lamina."""
    sys.path.insert(0, str(ROOT / "examples"))
    import meg_human_neurons as m
    (tmp_path / "swc").mkdir()
    meta = []
    for i, (layer, nd, ap) in enumerate([("3", 0.2, 500), ("3", 0.3, 700), ("3", 0.25, 600), ("5", 0.6, 1500),
                                         ("5", 0.65, 1600), ("5", 0.55, 1400)]):
        _fake_neuron(tmp_path / "swc" / f"{i}.swc", nd, ap)
        meta.append(dict(specimen__id=i, structure__layer=layer, tag__dendrite_type="spiny", csl__normalized_depth=nd,
                         structure__acronym="MTG", donor__id=0))
    (tmp_path / "cells.json").write_text(json.dumps(meta))
    r = m.run(tmp_path, variants=False)
    tab = r["variants"]["reference"]["classes"]
    l5 = tab["V"]["II/III"]
    assert l5["n"] == 3 and l5["p_median_nAm_per_mA"] < 0
    assert l5["centre_median"] > 0.38                                  # below lamina II/III: between input and soma
    assert set(r["variants"]["reference"]["population"]) == {"L4 pyramidal-like", "L4 closed field"}
