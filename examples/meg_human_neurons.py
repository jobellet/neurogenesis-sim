"""What does laminar MEG measure? Real human neurons, a realistic head, and controls.

Laminar MEG (Bonaiuto et al. 2018, NeuroImage 167:372; Szul et al. 2026, Nat Commun 17:10128) compares source models
placed at different cortical depths and reports the depth that fits best. MEG sees the current inside neurons: a
synaptic current enters at the synapse and flows along the dendrites to where it leaves the membrane. This study
measures, with reconstructed human neurons, whether the reported depth is the depth of the input or the centre of
that intracellular (primary) current:
  1. passive cable currents of 156 human neurons (Allen Cell Types Database, mostly middle temporal gyrus), each at
     its own recorded depth in a column of the same area, for input to each lamina (`tree_currents`);
  2. the published single-patch depth comparison (`depth_log_evidence`) on their fields in a realistic head (fsaverage,
     3-layer BEM, MNE-Python), at a patch of the middle temporal gyrus.
Controls:
  A. the method's own source model (a patch on one depth surface) is assigned to the right surface;
  B. the field of every dendritic segment (averaged over rotations about the column, as in a population) equals that
     of one dipole at the current centre;
  C. membrane resistance, axial resistance, spines and frequency varied over plausible ranges;
  D. the current centre is a physical quantity: for any tree it is the second moment of the transmembrane currents over
     twice the first (`csd_current_centre`, tested in `tests/test_extracellular.py`).
Laminar boundaries are taken from the recorded soma depths of the cells' layers (`laminae_from_cells`).

Run:
    python examples/meg_human_neurons.py --cells-dir <dir> [--fetch] [--subjects-dir <fsaverage parent>] --out r.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from neurogenesis.analysis import extracellular as ex
from neurogenesis.arbors import read_swc

THICKNESS_MM = 2.8               # cortical thickness without a head model (human temporal cortex, approximate);
                                  # with one, the thickness of the chosen column
LAMINAE = {"I": (0.0, 0.08), "II/III": (0.08, 0.45), "IV": (0.45, 0.56), "V": (0.56, 0.74), "VI": (0.74, 1.0)}
LAYER_TO_LAMINA = {"1": "I", "2": "II/III", "3": "II/III", "4": "IV", "5": "V", "6": "VI"}
CLASSES = ["II/III", "IV", "V", "VI", "interneuron"]
REGION = "middletemporal"         # fsaverage aparc label of the head-model patch
MEMBRANE = dict(rm=3.89, ri=2.03, cm=0.005)    # human L2/3 pyramidal cells, Eyal et al. 2016 (SI units)
SPINE_FACTOR = 2.0                # spiny dendrites beyond 60 µm from the soma
VARIANTS = {
    "reference": {},
    "Rm x 0.5": dict(rm=MEMBRANE["rm"] * 0.5), "Rm x 2": dict(rm=MEMBRANE["rm"] * 2),
    "Ri x 0.5": dict(ri=MEMBRANE["ri"] * 0.5), "Ri x 2": dict(ri=MEMBRANE["ri"] * 2),
    "no spines": dict(spines=1.0), "20 Hz": dict(freq=20.0), "80 Hz": dict(freq=80.0),
}
API = "https://api.brain-map.org/api/v2"


def laminae_from_cells(meta):
    """Laminar boundaries (fractions of thickness) from the recorded soma depths: between consecutive laminae, the
    midpoint of the deeper 90th percentile of the upper lamina's cells and the 10th percentile of the lower one's
    (layer 1 from all its cells, layers 2-6 from spiny cells; layers 2 and 3 together)."""
    depths = {}
    for m in meta:
        lam = LAYER_TO_LAMINA.get(m["structure__layer"])
        nd = m["csl__normalized_depth"]
        if lam is None or nd is None or (lam != "I" and m["tag__dendrite_type"] != "spiny"):
            continue
        depths.setdefault(lam, []).append(nd)
    names = list(LAYER_TO_LAMINA[k] for k in ("1", "2", "4", "5", "6"))
    if any(len(depths.get(n, [])) < 3 for n in names):          # too few cells: keep the default boundaries
        return dict(LAMINAE)
    cuts = [0.0]
    for up, lo in zip(names[:-1], names[1:]):
        cuts.append(float(0.5 * (np.percentile(depths[up], 90) + np.percentile(depths[lo], 10))))
    cuts.append(1.0)
    cuts = list(np.maximum.accumulate(cuts))
    return {n: (cuts[i], cuts[i + 1]) for i, n in enumerate(names)}


def lamina(frac):
    for k, (lo, hi) in LAMINAE.items():
        if lo <= frac < hi:
            return k
    return "VI" if frac >= 1 else "I"


def fetch_cells(dest: Path):
    """Download the human neurons with full reconstructions (metadata and SWC) from the Allen Cell Types Database."""
    import requests
    dest.mkdir(parents=True, exist_ok=True)
    q = "model::ApiCellTypesSpecimenDetail,rma::criteria,[donor__species$eq'Homo Sapiens'],rma::options[num_rows$eqall]"
    rows = requests.get(f"{API}/data/query.json", params={"criteria": q}, timeout=120).json()["msg"]
    keep = [r for r in rows if r["nr__reconstruction_type"] == "full" and r["nrwkf__id"]]
    (dest / "swc").mkdir(exist_ok=True)
    for r in keep:
        f = dest / "swc" / f"{r['specimen__id']}.swc"
        if not f.exists():
            f.write_bytes(requests.get(f"{API}/well_known_file_download/{r['nrwkf__id']}", timeout=120).content)
    meta = [{k: r[k] for k in ("specimen__id", "structure__layer", "tag__dendrite_type", "csl__normalized_depth",
                               "structure__acronym", "donor__id")} for r in keep]
    (dest / "cells.json").write_text(json.dumps(meta))
    return meta


def load_cell(path, meta, layer_ranges):
    """Dendrites and soma of one neuron in column coordinates (m; z along the column axis towards the pia), with
    each node's depth below the pia (fraction of thickness) and its class."""
    s = read_swc(path)
    keep = s.compartment != 2                                    # drop the axon
    new = np.cumsum(keep) - 1
    par = np.where(keep[s.parent] & (s.parent >= 0), new[s.parent], -1)[keep]
    xyz, rad, comp = s.xyz[keep].astype(float), s.radius[keep].astype(float), s.compartment[keep]
    roots = np.flatnonzero(par < 0)
    soma = int(roots[0]) if comp[roots[0]] == 1 else int(np.flatnonzero(comp == 1)[0])
    par[roots[roots != soma]] = soma                             # attach stray pieces to the soma
    rel = xyz - xyz[soma]
    spiny = meta["tag__dendrite_type"] == "spiny"
    ap = np.flatnonzero(comp == 4)
    if spiny and len(ap):
        far = ap[np.argmax(np.linalg.norm(rel[ap], axis=1))]
        axis = rel[far] / np.linalg.norm(rel[far])
    else:
        axis = np.array([0.0, -1.0, 0.0])                        # slice convention: pia towards -y
    helper = np.array([1.0, 0, 0]) if abs(axis[0]) < 0.9 else np.array([0, 0, 1.0])
    ex_ = np.cross(helper, axis)
    ex_ /= np.linalg.norm(ex_)
    rot = np.stack([ex_, np.cross(axis, ex_), axis])             # rows: new x, y, z (z = axis)
    rel = rel @ rot.T
    layer = meta["structure__layer"]
    lam = LAYER_TO_LAMINA.get(layer, "II/III")
    nd = meta["csl__normalized_depth"]
    soma_frac = float(nd) if nd is not None else float(np.mean(layer_ranges.get(layer, (0.3, 0.3))))
    scale = 1.0                                                  # each cell at its own recorded depth, unscaled
    pos = rel * 1e-6
    depth = soma_frac - pos[:, 2] / (THICKNESS_MM * 1e-3)
    dist = np.linalg.norm(rel, axis=1)
    cls = lam if spiny else "interneuron"
    return dict(id=meta["specimen__id"], cls=cls, layer=layer, spiny=spiny, xyz=pos, radius=rad * 1e-6, parent=par,
                depth=depth, soma_frac=soma_frac, scale=scale, region=meta["structure__acronym"],
                spine=np.where(spiny & (dist > 60), 1.0, 0.0))


def cell_responses(cell, rm, ri, cm, freq=0.0, spines=SPINE_FACTOR):
    """For input spread evenly over the membrane in each lamina (1 A in total): the dipole along the column axis (A·m;
    + towards the pia), its tangential size, the centre of the primary current (depth fraction) and the membrane area
    in the lamina."""
    sf = 1.0 + (spines - 1.0) * cell["spine"]
    area = ex.tree_membrane_area(cell["xyz"], cell["radius"], cell["parent"], sf)
    names = list(LAMINAE)
    inp = np.zeros((len(area), len(names)))
    lam_of = np.array([lamina(min(max(d, 0.0), 0.999)) for d in cell["depth"]])
    for k, nm in enumerate(names):
        m = lam_of == nm
        if area[m].sum() > 0:
            inp[m, k] = area[m] / area[m].sum()
    r = ex.tree_currents(cell["xyz"], cell["radius"], cell["parent"], inp, rm=rm, ri=ri, cm=cm, freq_hz=freq,
                         spine_factor=sf)
    sm = r["seg_moment"]
    if np.iscomplexobj(sm):                                     # amplitude and phase of the dominant component
        ph = np.exp(-1j * np.angle(sm[..., 2].sum(1)))
        sm = (sm * ph[:, None, None]).real
    pz = sm[..., 2].sum(1)
    m1 = (sm[..., 2] * r["seg_mid"][None, :, 2]).sum(1)
    perp = np.linalg.norm(sm[..., :2].sum(1), axis=1)
    out = {}
    for k, nm in enumerate(names):
        has = inp[:, k].sum() > 0
        c = cell["soma_frac"] - (m1[k] / pz[k]) / (THICKNESS_MM * 1e-3) if has and pz[k] != 0 else float("nan")
        d_in = float((inp[:, k] * cell["depth"]).sum()) if has else float("nan")
        out[nm] = dict(area_um2=float(area[lam_of == nm].sum() * 1e12), input_depth_frac=d_in,
                       p_axis=float(pz[k]) if has else 0.0,
                       p_tangential=float(perp[k]) if has else 0.0, m1=float(m1[k]) if has else 0.0,
                       centre_frac=float(c))
    return out


def class_table(cells, resp):
    """Per class and input lamina, over the cells with dendrites there: number of cells, fraction whose dipole points
    to the pia, median dipole per unit input, median current centre (and quartiles), and the fraction of cells whose
    current centre lies outside the input lamina."""
    out = {}
    for cls in CLASSES:
        idx = [i for i, c in enumerate(cells) if c["cls"] == cls]
        for lam in LAMINAE:
            sel = [i for i in idx if resp[i][lam]["area_um2"] > 0 and np.isfinite(resp[i][lam]["centre_frac"])]
            if len(sel) < 3:
                continue
            pz = np.array([resp[i][lam]["p_axis"] for i in sel])
            cen = np.array([resp[i][lam]["centre_frac"] for i in sel])
            din = np.array([resp[i][lam]["input_depth_frac"] for i in sel])
            soma = np.array([cells[i]["soma_frac"] for i in sel])
            tol = 0.01
            between = (cen >= np.minimum(din, soma) - tol) & (cen <= np.maximum(din, soma) + tol)
            out.setdefault(cls, {})[lam] = dict(
                input_depth_median=float(np.median(din)), soma_median=float(np.median(soma)),
                shift_towards_soma_um=float(np.median((cen - din) * np.sign(soma - din)) * THICKNESS_MM * 1e3),
                between_input_and_soma=float(np.mean(between)),
                n=len(sel), towards_pia=float(np.mean(pz > 0)), p_median_nAm_per_mA=float(np.median(pz) * 1e6),
                centre_median=float(np.median(cen)), centre_q=[float(np.percentile(cen, 25)), float(np.percentile(cen, 75))],
                centre_lamina=lamina(float(np.median(cen))), outside=float(np.mean([lamina(c) != lam for c in cen])))
    return out


# ------------------------------------------------------------------------------------------------ MEG in a head
def fsaverage_geometry(subjects_dir, n_seeds=3, patch_mm=4.0, fwhm_mm=5.0, region=REGION,
                       thick_range=(2.5e-3, 3.1e-3)):
    """Patches of fsaverage cortex in `region` (aparc) around the vertices with the best anatomical score of Szul et
    al. (thickness, deep-superficial lead-field difference, alignment with the scalp normal, inverse distance to the
    scalp), among vertices whose thickness is in `thick_range` (m; that of the cortex the neurons come from), with
    275 radial magnetometers 20 mm above the scalp and the 3-layer BEM; returns (patches, lead-field function, info)."""
    import mne
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    fs = Path(subjects_dir) / "fsaverage"
    white, faces = mne.read_surface(fs / "surf" / "lh.white")
    pial, _ = mne.read_surface(fs / "surf" / "lh.pial")
    lab = [x for x in mne.read_labels_from_annot("fsaverage", "aparc", hemi="lh", subjects_dir=str(subjects_dir),
                                                 verbose=False) if x.name == f"{region}-lh"][0]
    v1 = lab.vertices                                            # the region's vertices
    bem = mne.read_bem_solution(fs / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif", verbose=False)
    skin, _ = mne.read_surface(fs / "bem" / "outer_skin.surf")
    white, pial, skin = white * 1e-3, pial * 1e-3, skin * 1e-3
    thick = np.linalg.norm(pial - white, axis=1)
    centre = skin.mean(0)
    # sensors: 275 radial magnetometers 20 mm above the scalp, on a cap around the direction of the region
    axis = pial[v1].mean(0) - centre
    dirs, _ = ex.cap_sensors(275, 1.0, max_polar_deg=75, axis=axis)
    sk = skin - centre
    skn = sk / np.linalg.norm(sk, axis=1)[:, None]
    r_scalp = np.linalg.norm(sk[np.argmax(dirs @ skn.T, axis=1)], axis=1)
    sensors = centre + dirs * (r_scalp + 0.02)[:, None]

    def lead(pos, ori):
        return ex.mne_lead_field(pos, ori, sensors, dirs, bem)

    # anatomical suitability (Szul et al.): thickness, deep-superficial lead-field difference, column alignment with
    # the scalp normal, inverse distance to the scalp; among the region's vertices with thickness >= 1.5 mm
    cand = v1[(thick[v1] >= thick_range[0]) & (thick[v1] <= thick_range[1])][::4]
    u = (pial[cand] - white[cand]) / thick[cand, None]
    lf_p, lf_w = lead(pial[cand], u), lead(white[cand], u)
    lfd = np.sqrt(((lf_p - lf_w) ** 2).mean(0)) / np.sqrt((lf_p ** 2).mean(0))
    nrm = pial[cand] - centre
    nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    align = np.abs((u * nrm).sum(1))
    dist = np.min(np.linalg.norm(pial[cand][:, None] - skin[None, ::20], axis=2), axis=1)
    z = lambda a: (a - a.mean()) / (a.std() + 1e-30)
    score = z(thick[cand]) + z(lfd) + z(align) + z(1 / dist)
    seeds = cand[np.argsort(-score)[:n_seeds]]
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    w = np.linalg.norm(pial[e[:, 0]] - pial[e[:, 1]], axis=1)
    graph = coo_matrix((w, (e[:, 0], e[:, 1])), shape=(len(pial),) * 2).tocsr()
    area = np.zeros(len(pial))
    tri = np.cross(pial[faces[:, 1]] - pial[faces[:, 0]], pial[faces[:, 2]] - pial[faces[:, 0]])
    np.add.at(area, faces.ravel(), np.repeat(np.linalg.norm(tri, axis=1) / 6, 3))
    patches = []
    for s in seeds:
        d = dijkstra(graph, indices=int(s), limit=patch_mm * 1e-3)
        verts = np.flatnonzero(np.isfinite(d))
        sig = fwhm_mm * 1e-3 / 2.355
        patches.append(dict(seed=int(s), verts=verts, weight=np.exp(-d[verts] ** 2 / (2 * sig ** 2)),
                            area=area[verts], white=white[verts], pial=pial[verts],
                            score=float(score[cand == s][0]), lead_field_difference=float(lfd[cand == s][0])))
    return patches, lead, dict(model="fsaverage 3-layer BEM", sensors=len(sensors))


def head(subjects_dir):
    """fsaverage patch (`REGION`) around the best vertex by the anatomical score of Szul et al., lead fields on a fine
    depth grid along each column, and the 11 depth-surface patch fields."""
    patches, lead, info = fsaverage_geometry(subjects_dir, n_seeds=1)
    p = patches[0]
    white, pial = p["white"], p["pial"]
    thick = np.linalg.norm(pial - white, axis=1)
    u = (pial - white) / thick[:, None]
    grid = np.linspace(-0.05, 1.05, 45)                          # depth fractions (slightly beyond the cortex)
    pts = np.concatenate([pial - f * thick[:, None] * u for f in grid])
    lf = lead(pts, np.tile(u, (len(grid), 1))).reshape(-1, len(grid), len(thick))      # (S, depth, vertex)
    w = p["weight"] * p["area"]
    surf = np.linspace(0, 1, 11)
    h = dict(grid=grid, lf=lf, w=w, surf=surf, lead=lead, patch=p, u=u, thick=thick, info=info)
    h["g"] = np.stack([field_at(h, f, 1.0) for f in surf])
    return h


def field_at(h, centre_frac, moment):
    """Sensor field of a dipole `moment` (A·m) along the axis at depth `centre_frac` in every column of the patch."""
    g = h["grid"]
    k = int(np.clip(np.searchsorted(g, centre_frac) - 1, 0, len(g) - 2))
    f = float(np.clip((centre_frac - g[k]) / (g[k + 1] - g[k]), 0, 1))
    vals = (1 - f) * h["lf"][:, k, :] + f * h["lf"][:, k + 1, :]
    return moment * (vals @ h["w"])


def infer(h, field, snr_db=None, rng=None, n_t=20):
    """Depth surface chosen for a static field (repeated over n_t samples with a Hann envelope), with white noise at
    the given SNR (signal power / noise power over sensors)."""
    env = np.hanning(n_t + 2)[1:-1]
    y = np.outer(field, env)
    power = float((y ** 2).mean())
    nv = power * (1e-6 if snr_db is None else 10 ** (-snr_db / 10))
    if snr_db is not None:
        y = y + rng.normal(size=y.shape) * np.sqrt(nv)
    ev = ex.depth_log_evidence(y, h["g"], nv)
    return float(h["surf"][int(np.argmax(ev))]), ev


def control_positive(h, rng, snrs=(None, 20.0, 10.0, 0.0), reps=10):
    """Control A: data from a patch on surface k (the method's own model): fraction assigned to surface k, and the
    mean error in surfaces."""
    out = {}
    for snr in snrs:
        hits, err = [], []
        for k, f in enumerate(h["surf"]):
            for _ in range(1 if snr is None else reps):
                best, _ = infer(h, h["g"][k], snr, rng)
                hits.append(best == f)
                err.append(abs(best - f) * 10)
        out[str(snr)] = dict(correct=float(np.mean(hits)), mean_error_surfaces=float(np.mean(err)))
    return out


def control_segments(h, cells, resp, n_cells=6, n_rot=8, pieces=500):
    """Control B: neurons of a class at the patch's seed column, input to each lamina. Field of every dendritic
    segment (grouped into about `pieces` consecutive pieces), averaged over `n_rot` rotations about the column axis as
    in a population of cells at all angles, versus one dipole along the axis at the current centre (relative error
    over sensors)."""
    p = h["patch"]
    seed = int(np.flatnonzero(p["verts"] == p["seed"])[0])
    pial, u, t = p["pial"][seed], h["u"][seed], h["thick"][seed]
    helper = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(helper, u)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    names = list(LAMINAE)
    picks = []
    for cls in ("II/III", "IV", "V", "VI"):
        picks += [i for i, c in enumerate(cells) if c["cls"] == cls][:max(1, n_cells // 4)]
    out = []
    for i in picks:
        c = cells[i]
        inp = np.zeros((len(c["xyz"]), len(names)))
        lam_of = np.array([lamina(min(max(d, 0.0), 0.999)) for d in c["depth"]])
        sf = 1.0 + (SPINE_FACTOR - 1.0) * c["spine"]
        area = ex.tree_membrane_area(c["xyz"], c["radius"], c["parent"], sf)
        for k, nm in enumerate(names):
            m = lam_of == nm
            if area[m].sum():
                inp[m, k] = area[m] / area[m].sum()
        r = ex.tree_currents(c["xyz"], c["radius"], c["parent"], inp, spine_factor=sf, **MEMBRANE)
        n_seg = len(r["seg_mid"])
        group = np.minimum(np.arange(n_seg) * pieces // n_seg, pieces - 1)
        cnt = np.bincount(group, minlength=pieces).astype(float)
        mid = np.stack([np.bincount(group, r["seg_mid"][:, j], pieces) for j in range(3)], 1) / np.maximum(cnt, 1)[:, None]
        soma_pos = pial - c["soma_frac"] * t * u
        pos_all, ori_all = [], []
        for a in np.arange(n_rot) * 2 * np.pi / n_rot:
            ca, sa = np.cos(a), np.sin(a)
            f1, f2 = ca * e1 + sa * e2, -sa * e1 + ca * e2
            frame = np.stack([f1, f2, u])
            pos_all.append(np.repeat(soma_pos + mid @ frame, 3, 0))
            ori_all.append(np.tile(frame, (pieces, 1)))
        lf = h["lead"](np.concatenate(pos_all), np.concatenate(ori_all)).reshape(-1, n_rot, pieces, 3)
        for k, nm in enumerate(names):
            if not inp[:, k].any() or not np.isfinite(resp[i][nm]["centre_frac"]):
                continue
            agg = np.stack([np.bincount(group, r["seg_moment"][k][:, j], pieces) for j in range(3)], 1)
            full = np.einsum("srpk,pk->s", lf, agg) / n_rot
            cf = resp[i][nm]["centre_frac"]
            dip = field_at(dict(h, w=np.eye(len(h["w"]))[seed]), cf, resp[i][nm]["p_axis"])
            out.append(dict(cell=c["id"], cls=c["cls"], lamina=nm,
                            rel_error=float(np.linalg.norm(full - dip) / np.linalg.norm(full))))
    return out


def run(cells_dir, subjects_dir=None, seed=0, max_cells=None, variants=True):
    global LAMINAE, THICKNESS_MM
    rng = np.random.default_rng(seed)
    meta = json.loads((Path(cells_dir) / "cells.json").read_text())
    LAMINAE = laminae_from_cells(meta)
    h = None
    if subjects_dir:
        h = head(subjects_dir)
        seed_i = int(np.flatnonzero(h["patch"]["verts"] == h["patch"]["seed"])[0])
        THICKNESS_MM = float(h["thick"][seed_i] * 1e3)
    ranges = {}
    for m in meta:
        if m["tag__dendrite_type"] == "spiny" and m["csl__normalized_depth"] is not None:
            ranges.setdefault(m["structure__layer"], []).append(m["csl__normalized_depth"])
    ranges = {k: (min(v), max(v)) for k, v in ranges.items()}
    cells = [load_cell(Path(cells_dir) / "swc" / f"{m['specimen__id']}.swc", m, ranges) for m in meta]
    if max_cells:
        cells = cells[:max_cells]
    out = dict(n_cells=len(cells), classes={k: sum(c["cls"] == k for c in cells) for k in CLASSES},
               regions=sorted({c["region"] for c in cells}), laminae=LAMINAE, thickness_mm=THICKNESS_MM,
               membrane=MEMBRANE, spine_factor=SPINE_FACTOR, variants={})
    reference_resp = None
    for name, var in (VARIANTS.items() if variants else [("reference", {})]):
        mem = dict(MEMBRANE, **{k: v for k, v in var.items() if k in MEMBRANE})
        resp = [cell_responses(c, freq=var.get("freq", 0.0), spines=var.get("spines", SPINE_FACTOR), **mem)
                for c in cells]
        per_cell = [dict(id=c["id"], cls=c["cls"], layer=c["layer"], region=c["region"], soma_frac=c["soma_frac"],
                         inputs=r) for c, r in zip(cells, resp)]
        out["variants"][name] = dict(classes=class_table(cells, resp), cells=per_cell if name == "reference" else None)
        if name == "reference":
            reference_resp = resp
    if h is not None:
        out["head"] = dict(h["info"], region=REGION, seed_vertex=h["patch"]["seed"],
                           vertices=int(len(h["patch"]["verts"])))
        out["control_positive"] = control_positive(h, rng)
        out["control_segments"] = control_segments(h, cells, reference_resp)
        rows = []
        for i, c in enumerate(cells):                        # each neuron filling the patch, input per lamina
            for lam, r in reference_resp[i].items():
                if not np.isfinite(r["centre_frac"]) or r["p_axis"] == 0:
                    continue
                f = field_at(h, r["centre_frac"], r["p_axis"])
                row = dict(cell=c["id"], cls=c["cls"], input_lamina=lam, centre_frac=r["centre_frac"],
                           input_depth_frac=r["input_depth_frac"], soma_frac=c["soma_frac"])
                for snr in (None, 20.0, 10.0):
                    row[f"meg_frac_{snr}"] = infer(h, f, snr, rng)[0]
                rows.append(row)
        out["physics_control"] = rows
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cells-dir", required=True)
    ap.add_argument("--fetch", action="store_true", help="download the Allen human neurons into --cells-dir")
    ap.add_argument("--subjects-dir", default=None, help="parent of fsaverage (MEG part); omit to skip it")
    ap.add_argument("--max-cells", type=int, default=None)
    ap.add_argument("--no-variants", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--figures", default=None, help="directory for the report figures")
    ap.add_argument("--from-results", default=None, help="reuse a results JSON (only draw figures)")
    args = ap.parse_args(argv)
    if args.from_results:
        res = json.loads(Path(args.from_results).read_text())
        figures(res, args.cells_dir, args.figures)
        return res
    if args.fetch:
        fetch_cells(Path(args.cells_dir))
    res = run(args.cells_dir, args.subjects_dir, max_cells=args.max_cells, variants=not args.no_variants)
    print("cells:", res["n_cells"], res["classes"])
    print("per class (reference membrane):")
    for cls, tab in res["variants"]["reference"]["classes"].items():
        for lam, r in tab.items():
            print(f"  {cls:11s} input to {lam:7s} n={r['n']:3d}  input {r['input_depth_median']:.2f}, soma {r['soma_median']:.2f}, "
                  f"between {r['between_input_and_soma']:.0%}, shift to soma {r['shift_towards_soma_um']:+.0f} µm; "
                  f"centre {r['centre_median']:.2f} ({r['centre_lamina']}), "
                  f"outside the input lamina in {r['outside']:.0%}; {r['p_median_nAm_per_mA']:+7.1f} nA·m/mA, "
                  f"towards pia {r['towards_pia']:.0%}")
    print("laminae:", {k: tuple(round(x, 2) for x in v) for k, v in res["laminae"].items()},
          "thickness", round(res["thickness_mm"], 2), "mm")
    if args.out:
        Path(args.out).write_text(json.dumps(res))
    if args.figures:
        figures(res, args.cells_dir, args.figures)
    return res



def figures(res, cells_dir, outdir):
    """Figures for the report: (1) one neuron, input band and current centre; (2) the positive control; (3) MEG depth
    versus current centre and versus input lamina; (4) the per-class table; (5) robustness across membrane variants."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    global LAMINAE, THICKNESS_MM
    LAMINAE = {k: tuple(v) for k, v in res["laminae"].items()}
    THICKNESS_MM = res.get("thickness_mm", THICKNESS_MM)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    lam_names = list(LAMINAE)
    colors = {"I": "#d9d9d9", "II/III": "#c6dbef", "IV": "#fdd0a2", "V": "#c7e9c0", "VI": "#dadaeb"}

    def shade(ax, vertical=True):
        for k, (lo, hi) in LAMINAE.items():
            (ax.axhspan if vertical else ax.axvspan)(lo, hi, color=colors[k], alpha=0.6, lw=0)
            if vertical:
                ax.text(1.0, (lo + hi) / 2, k, transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=8)

    # 1: a layer 5 neuron, input to II/III, current centre
    meta = json.loads((Path(cells_dir) / "cells.json").read_text())
    ranges = {}
    for m in meta:
        if m["tag__dendrite_type"] == "spiny" and m["csl__normalized_depth"] is not None:
            ranges.setdefault(m["structure__layer"], []).append(m["csl__normalized_depth"])
    ranges = {k: (min(v), max(v)) for k, v in ranges.items()}
    l5 = [m for m in meta if m["structure__layer"] == "5" and m["tag__dendrite_type"] == "spiny"]
    best = None
    for m in l5:
        c = load_cell(Path(cells_dir) / "swc" / f"{m['specimen__id']}.swc", m, ranges)
        if lamina(c["soma_frac"]) != "V":
            continue
        if best is None or c["depth"].min() < best["depth"].min():
            best = c
    c = best
    r = cell_responses(c, **MEMBRANE)
    fig, ax = plt.subplots(1, 2, figsize=(8, 5.5), constrained_layout=True)
    for a_, lam in zip(ax, ("II/III", lamina(c["soma_frac"]))):
        shade(a_)
        ch = np.flatnonzero(c["parent"] >= 0)
        for i in ch:
            p = c["parent"][i]
            inb = lamina(min(max(c["depth"][i], 0), 0.999)) == lam
            a_.plot([c["xyz"][p, 0] * 1e3, c["xyz"][i, 0] * 1e3], [c["depth"][p], c["depth"][i]],
                    color="#d62728" if inb else "k", lw=0.6 if inb else 0.4)
        a_.plot([0], [c["soma_frac"]], "ko", ms=6)
        cen = r[lam]["centre_frac"]
        a_.annotate("", xy=(0.45, c["soma_frac"]), xytext=(0.45, np.mean(LAMINAE[lam])),
                    arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.5))
        a_.plot([0.38, 0.52], [cen, cen], color="#1f77b4", lw=3)
        a_.set(ylim=(1.0, 0.0), xlim=(-0.6, 0.6), xlabel="mm", title=f"input to lamina {lam}")
        a_.text(0.53, cen, " current\n centre", color="#1f77b4", va="center", fontsize=8)
    ax[0].set_ylabel("depth (fraction of cortical thickness)")
    fig.suptitle(f"Human layer 5 pyramidal cell (Allen {c['id']}), at its recorded depth", fontsize=10)
    fig.savefig(out / "fig1_neuron.png", dpi=130)
    plt.close(fig)

    # 2: positive control
    if "control_positive" in res:
        cp = res["control_positive"]
        keys = list(cp)
        fig, ax = plt.subplots(figsize=(4.5, 3), constrained_layout=True)
        ax.bar(range(len(keys)), [cp[k]["correct"] * 100 for k in keys], color="#4c72b0")
        ax.set_xticks(range(len(keys)), ["no noise" if k == "None" else f"{float(k):.0f} dB" for k in keys])
        ax.set(ylabel="% assigned to the right surface", ylim=(0, 100),
               title="Control A: sources on one depth surface")
        ax.axhline(100 / 11, color="gray", ls="--", lw=0.8)
        fig.savefig(out / "fig2_positive_control.png", dpi=130)
        plt.close(fig)

    # 3: MEG depth versus current centre and versus input lamina
    if "physics_control" in res:
        rows = res["physics_control"]
        fig, ax = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
        cen = np.array([r_["centre_frac"] for r_ in rows])
        meg = np.array([r_["meg_frac_20.0"] for r_ in rows])
        jit = np.random.default_rng(0).normal(0, 0.008, len(meg))
        ax[0].scatter(cen, meg + jit, s=6, alpha=0.5)
        ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
        ax[0].set(xlabel="centre of the neuron's current (depth)", ylabel="depth chosen by MEG (20 dB)",
                  title="MEG reports the current centre", xlim=(0, 1), ylim=(0, 1))
        inp = np.array([r_["input_depth_frac"] for r_ in rows])
        ax[1].scatter(inp, meg + jit, s=6, alpha=0.5, color="#c44e52")
        ax[1].plot([0, 1], [0, 1], "k--", lw=0.8)
        ax[1].set(xlabel="depth of the input (mean over its synapses)", ylabel="depth chosen by MEG (20 dB)",
                  title="...not the depth of the input", xlim=(1, 0), ylim=(1, 0))
        ax[0].set(xlim=(1, 0), ylim=(1, 0))
        fig.savefig(out / "fig3_physics_control.png", dpi=130)
        plt.close(fig)

    # 4: per class table as a chart: current centre by class and input lamina
    tab = res["variants"]["reference"]["classes"]
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    shade(ax)
    classes = [k for k in ("II/III", "IV", "V", "VI", "interneuron") if k in tab]
    for j, cls in enumerate(classes):
        for i, lam in enumerate(lam_names):
            if lam not in tab[cls]:
                continue
            t_ = tab[cls][lam]
            x = j + (i - 2) * 0.14
            lo, hi = LAMINAE[lam]
            ax.plot([x, x], [lo, hi], color="#d62728", lw=3, alpha=0.5)
            ax.errorbar([x], [t_["centre_median"]], yerr=[[t_["centre_median"] - t_["centre_q"][0]],
                                                          [t_["centre_q"][1] - t_["centre_median"]]],
                        fmt="o", color="#1f77b4", ms=4, lw=1)
    ax.set_xticks(range(len(classes)), [f"{c}\n(n={max(v['n'] for v in tab[c].values())})" for c in classes])
    ax.set(ylim=(1, 0), ylabel="depth (fraction of thickness)", xlabel="cell class (by soma lamina)",
           title="Red: lamina receiving the input; blue: centre of the current (median, quartiles)")
    fig.savefig(out / "fig4_classes.png", dpi=130)
    plt.close(fig)

    # 5: robustness across membrane variants, for the main class/lamina pairs
    pairs = [("V", "II/III"), ("V", "IV"), ("VI", "IV"), ("IV", "II/III"), ("II/III", "I"), ("V", "V")]
    fig, ax = plt.subplots(figsize=(8, 3.8), constrained_layout=True)
    shade(ax)
    names = list(res["variants"])
    for i, (cls, lam) in enumerate(pairs):
        for k, nm in enumerate(names):
            t_ = res["variants"][nm]["classes"].get(cls, {}).get(lam)
            if t_:
                ax.plot(i + (k - len(names) / 2) * 0.06, t_["centre_median"], "o", ms=3,
                        color=plt.cm.tab10(k % 10), label=nm if i == 0 else None)
    ax.set_xticks(range(len(pairs)), [f"L{c} cells,\ninput to {l}" for c, l in pairs], fontsize=8)
    ax.set(ylim=(1, 0), ylabel="median current centre", title="Control C: membrane properties varied")
    ax.legend(fontsize=7, ncol=4, loc="lower left")
    fig.savefig(out / "fig5_robustness.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
