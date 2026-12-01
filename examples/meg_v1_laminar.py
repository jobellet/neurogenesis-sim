"""Laminar MEG of a V1 evoked response with a known laminar ground truth.

Szul et al. (2026, Nat Commun 17:10128) infer, from high-precision MEG, which cortical depth dominates the visually
evoked field in human V1 (granular around 60 ms, supragranular at the peak) and read it as the feedforward laminar
sequence. Their simulations place dipole patches on depth surfaces; real data have no laminar ground truth. Here the
ground truth is set: a canonical V1 laminar sequence (thalamic input to layer 4, layer 4 to layer 2/3, layer 2/3 to
layer 5, cortico-thalamic layer 6, feedback to layer 1, perisomatic inhibition) drives passive neurons placed in V1
columns of the fsaverage brain, along the white-to-pial link vectors. From the same synaptic currents the example
computes:
  - what a laminar probe through the column records (LFP and standard CSD, `point_source_potential`,
    `standard_csd`);
  - the MEG field of 275 point magnetometers 20 mm above the scalp, through the fsaverage 3-layer BEM (MNE-Python,
    `mne_lead_field`), from the primary current of every dendritic segment (`cable_currents`);
  - the depth comparison of the paper: 11 equidistant surfaces between white and pial, one patch per surface with the
    true extent and orientation (link vectors, the same head model: conditions favourable to the method), compared by
    log evidence in sliding windows (`depth_log_evidence`), at several SNRs of the averaged response.
It then compares, over time, the lamina where the synaptic currents enter, the centre of the primary current, and
the lamina the MEG comparison picks.

Everything in CELLS, PATHWAYS and POPULATIONS is a stated assumption: cell classes (ball-and-stick pyramidal cells
with basal dendrites, layer 4 stellate cells with symmetric dendrites, i.e. a closed field), synapse sites, synapse
counts, densities and the timing of each population (onsets in the order of macaque V1 latencies, Schroeder et al.
1998 Cereb Cortex 8:575; Self et al. 2013 Curr Biol 23:2121; shifted so the response peaks near 90 ms as the human
VEF). The responses are trial averages computed from population rates (mean field), not single trials.

Run (fsaverage, needs MNE-Python and the fsaverage data, ~200 MB; `mne.datasets.fetch_fsaverage`):
    python examples/meg_v1_laminar.py --subjects-dir <dir containing fsaverage> --out results.json --figure fig.png
Quick run without data (a flat patch in a sulcal wall of a spherical head):  python examples/meg_v1_laminar.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from neurogenesis.analysis import extracellular as ex

# laminar boundaries, fraction of cortical thickness from the pial surface (approximate human V1)
LAMINAE = {"I": (0.0, 0.08), "II/III": (0.08, 0.38), "IV": (0.38, 0.65), "V": (0.65, 0.80), "VI": (0.80, 1.0)}
FAMILY = {"I": "supragranular", "II/III": "supragranular", "IV": "granular", "V": "infragranular",
          "VI": "infragranular"}
# cell classes: range of soma depths and apical tip (fractions of thickness from pia); basal / downward dendrite length and
# projection on the axis; space constant; neurons per mm² of cortex. The stellate's two short dendrites up and down
# carry the same inputs, so it has no net dipole (closed field) but local current sinks and sources.
CELLS = {
    "L2/3 pyramidal": dict(soma=(0.12, 0.36), tip=0.03, basal_mm=0.15, basal_axial=0.5, lam_mm=0.6, density=25000),
    "L4 stellate": dict(soma=(0.40, 0.63), up_mm=0.12, basal_mm=0.12, basal_axial=1.0, lam_mm=0.3, density=25000),
    "L5 pyramidal": dict(soma=(0.67, 0.78), tip=0.03, basal_mm=0.20, basal_axial=0.5, lam_mm=0.9, density=8000),
    "L6 pyramidal": dict(soma=(0.82, 0.95), tip=0.40, basal_mm=0.15, basal_axial=0.5, lam_mm=0.6, density=12000),
}
N_DEPTHS = 5                  # soma depths per class, evenly spread over its range


def sub_cells():
    """Each class at N_DEPTHS soma depths (density split evenly): name -> parameters with a scalar soma depth."""
    out = {}
    for name, c in CELLS.items():
        for d in np.linspace(*c["soma"], N_DEPTHS):
            out[f"{name}@{d:.3f}"] = dict(c, soma=float(d), parent=name, density=c["density"] / N_DEPTHS)
    return out
SOMA_RATIO = 2.0
# presynaptic populations: onset (ms after the stimulus), rise time (ms) of an alpha-function rate envelope, peak
# rate (Hz), synaptic time constant (ms), sign (+1 excitatory, -1 inhibitory, inhibitory charge x 1.5)
POPULATIONS = {
    "LGN": dict(onset=40, rise=6, peak=150, tau=4, sign=1),
    "L4": dict(onset=46, rise=8, peak=60, tau=5, sign=1),
    "L2/3": dict(onset=54, rise=12, peak=40, tau=5, sign=1),
    "L5": dict(onset=58, rise=12, peak=40, tau=5, sign=1),
    "L6": dict(onset=56, rise=12, peak=30, tau=5, sign=1),
    "feedback": dict(onset=70, rise=20, peak=40, tau=5, sign=1),
    "PV": dict(onset=50, rise=10, peak=80, tau=8, sign=-1),
}
# pathways: (presynaptic population, postsynaptic class, site, synapses per cell). Sites: ("apical", top, bottom) in
# fractions of thickness from pia, on the apical dendrite; ("basal", from_mm, to_mm) along the basal dendrite;
# ("both", from_mm, to_mm) on both stellate dendrites; ("soma",) within 20 µm of the soma (perisomatic).
PATHWAYS = [
    ("LGN", "L4 stellate", ("both", 0.0, 0.12), 100),
    ("LGN", "L6 pyramidal", ("apical", 0.38, 0.65), 20),
    ("L6", "L4 stellate", ("both", 0.0, 0.12), 30),
    ("L4", "L2/3 pyramidal", ("basal", 0.0, 0.15), 60),
    ("L4", "L2/3 pyramidal", ("apical", 0.25, 0.38), 20),
    ("L2/3", "L2/3 pyramidal", ("basal", 0.0, 0.15), 40),
    ("L2/3", "L5 pyramidal", ("apical", 0.08, 0.38), 40),
    ("L2/3", "L5 pyramidal", ("basal", 0.0, 0.2), 20),
    ("L5", "L5 pyramidal", ("basal", 0.0, 0.2), 20),
    ("L5", "L6 pyramidal", ("basal", 0.0, 0.15), 10),
    ("feedback", "L2/3 pyramidal", ("apical", 0.0, 0.08), 40),
    ("feedback", "L5 pyramidal", ("apical", 0.0, 0.08), 40),
    ("PV", "L2/3 pyramidal", ("soma",), 50),
    ("PV", "L5 pyramidal", ("soma",), 50),
    ("PV", "L6 pyramidal", ("soma",), 30),
]
VARIANTS = {
    "base": [],
    # thalamic input also on the basal dendrites of the deepest layer 2/3 pyramidal cells (layer 3B / 4A, whose basal
    # dendrites reach layer IV), making layer IV input visible to MEG and giving a layer IV sink in the CSD
    "lgn-on-pyramids": [("LGN", "L2/3 pyramidal", ("basal", 0.0, 0.15), 80)],
}
EPSC_PEAK_A = 20e-12          # peak current of one excitatory synaptic event (A), before calibration
TARGET_DENSITY = 0.5          # peak dipole moment per active area (nA·m/mm²); human neocortex 0.16-0.77 (Murakami &
                              # Okada 2015, NeuroImage 111:49); all currents are scaled to reach it
TICKS = 250                   # ms
SNR_DB = [None, 20.0, 10.0, 0.0]  # SNR of the averaged response (signal / noise power over sensors, 0-250 ms); None = none
WINDOW_MS, STEP_MS = 20, 5
N_SURF = 11
SURF_FRAC = np.linspace(0, 1, N_SURF)          # depth surfaces, 0 = pial ... 1 = white
N_SEG = 16


def lamina(frac: float) -> str:
    for k, (lo, hi) in LAMINAE.items():
        if lo <= frac < hi:
            return k
    return "VI" if frac >= 1 else "I"


def rates():
    """(P, T) presynaptic rates (spikes per ms) of each population."""
    t = np.arange(TICKS, dtype=float)
    out = {}
    for name, p in POPULATIONS.items():
        s = np.clip((t - p["onset"]) / p["rise"], 0, None)
        out[name] = p["peak"] / 1000.0 * s * np.exp(1 - s)
    return out


def synaptic_current(name):
    """Mean current (A) per synapse over time: rate * event charge, exponential decay."""
    p = POPULATIONS[name]
    r = rates()[name]
    k = np.exp(-np.arange(TICKS) / p["tau"])
    amp = EPSC_PEAK_A * (1.5 if p["sign"] < 0 else 1.0) * p["sign"]
    return amp * np.convolve(r, k)[:TICKS]


def site_samples(c, site, thick_mm, n=12):
    """Injection points (m, signed: + apical, - basal) of a site on one cell (parameters `c`, scalar soma), and their
    depths (fraction from pia)."""
    soma = c["soma"] * thick_mm
    if site[0] == "apical":
        top, bottom = max(site[1], c["tip"]), min(site[2], c["soma"])
        if top >= bottom:
            return np.zeros(0), np.zeros(0)
        depth = np.linspace(top, bottom, n) * thick_mm
        x = soma - depth
    elif site[0] == "basal":
        x = -np.linspace(site[1], site[2], n)
        depth = soma - x * c["basal_axial"]
    elif site[0] == "both":
        d = np.linspace(site[1], site[2], n // 2)
        x = np.concatenate([d, -d])
        depth = np.concatenate([soma - d, soma + d])
    else:                                                       # perisomatic
        x = np.linspace(-0.02, 0.02, n)
        depth = soma - np.where(x > 0, x, x * c["basal_axial"])
    return x * 1e-3, depth / thick_mm


def cell_cable(c, thick_mm):
    length = (c["up_mm"] if "up_mm" in c else (c["soma"] - c["tip"]) * thick_mm) * 1e-3
    return dict(length_m=length, lam_m=c["lam_mm"] * 1e-3, soma_ratio=SOMA_RATIO, n_seg=N_SEG,
                basal_length_m=c["basal_mm"] * 1e-3, basal_axial=c["basal_axial"])


def column_sources(thick_mm, variant="base"):
    """Per cell class: segment and node positions (m along the axis, from the soma) and, over time, the segment
    moments (T, n_seg) and node currents (T, n_node) of one average cell; plus the per-lamina synaptic current."""
    out = {}
    lam_current = {k: np.zeros(TICKS) for k in LAMINAE}
    for cell, c in sub_cells().items():
        kw = cell_cable(c, thick_mm)
        seg, node, zs, zn = None, None, None, None
        for pre, post, site, nsyn in PATHWAYS + VARIANTS[variant]:
            if post != c["parent"]:
                continue
            if pre == "LGN" and post == "L2/3 pyramidal" and c["soma"] < 0.30:
                continue                                            # only the deepest layer 2/3 cells reach layer IV
            x, depth = site_samples(c, site, thick_mm)
            if len(x) == 0:
                continue
            cur = ex.cable_currents(x, **kw)
            i_t = synaptic_current(pre) * nsyn                   # A per cell, spread evenly over the site
            s = np.outer(i_t, cur["seg_moment"].mean(0))
            nd = np.outer(i_t, cur["node_currents"].mean(0))
            seg = s if seg is None else seg + s
            node = nd if node is None else node + nd
            zs, zn = cur["seg_z"], cur["node_z"]
            for dd in depth:
                lam_current[lamina(dd)] += np.abs(i_t) / len(depth) * c["density"]
        out[cell] = dict(seg_z=zs, node_z=zn, seg=seg, node=node)
    return out, lam_current


# ---------------------------------------------------------------- geometry: fsaverage V1 or a sphere-model patch
def fsaverage_geometry(subjects_dir, n_seeds=3, patch_mm=4.0, fwhm_mm=5.0):
    import mne
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    fs = Path(subjects_dir) / "fsaverage"
    white, faces = mne.read_surface(fs / "surf" / "lh.white")
    pial, _ = mne.read_surface(fs / "surf" / "lh.pial")
    v1 = mne.read_label(fs / "label" / "lh.V1.label").vertices
    bem = mne.read_bem_solution(fs / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif", verbose=False)
    skin, _ = mne.read_surface(fs / "bem" / "outer_skin.surf")
    white, pial, skin = white * 1e-3, pial * 1e-3, skin * 1e-3
    thick = np.linalg.norm(pial - white, axis=1)
    centre = skin.mean(0)
    # sensors: 275 radial magnetometers 20 mm above the scalp, on a cap around the direction of V1
    axis = pial[v1].mean(0) - centre
    dirs, _ = ex.cap_sensors(275, 1.0, max_polar_deg=75, axis=axis)
    sk = skin - centre
    skn = sk / np.linalg.norm(sk, axis=1)[:, None]
    r_scalp = np.linalg.norm(sk[np.argmax(dirs @ skn.T, axis=1)], axis=1)
    sensors = centre + dirs * (r_scalp + 0.02)[:, None]

    def lead(pos, ori):
        return ex.mne_lead_field(pos, ori, sensors, dirs, bem)

    # anatomical suitability (Szul et al.): thickness, deep-superficial lead-field difference, column alignment with
    # the scalp normal, inverse distance to the scalp; among V1 vertices with thickness >= 1.5 mm
    cand = v1[thick[v1] >= 1.5e-3][::8]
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


def sphere_geometry(patch_mm=4.0, fwhm_mm=5.0, thick_mm=2.3):
    """A flat patch in a sulcal wall (column axis tangential), 70 mm from the centre of a spherical head; radial
    magnetometers on a cap at 115 mm."""
    g = np.arange(-patch_mm, patch_mm + 1e-9, 0.5) * 1e-3
    yy, zz = np.meshgrid(g, g)
    keep = yy ** 2 + zz ** 2 <= (patch_mm * 1e-3) ** 2
    lat = np.stack([yy[keep], zz[keep]], 1)
    pial = np.stack([np.zeros(len(lat)), lat[:, 0], 0.07 + lat[:, 1]], 1)
    white = pial - np.array([thick_mm * 1e-3, 0, 0])
    sensors, dirs = ex.cap_sensors(275, 0.115, max_polar_deg=75)
    sig = fwhm_mm * 1e-3 / 2.355
    d2 = (lat ** 2).sum(1)
    patch = dict(seed=int(np.argmin(d2)), verts=np.arange(len(lat)), weight=np.exp(-d2 / (2 * sig ** 2)),
                 area=np.full(len(lat), 0.25e-6), white=white, pial=pial, score=0.0, lead_field_difference=0.0)

    def lead(pos, ori):
        return ex.sphere_lead_field(pos, ori, sensors, dirs)

    return [patch], lead, dict(model="sphere", sensors=len(sensors))


# ---------------------------------------------------------------- one patch
def simulate_patch(patch, lead, seed=0, variant="base"):
    rng = np.random.default_rng(seed)
    white, pial = patch["white"], patch["pial"]
    thick = np.linalg.norm(pial - white, axis=1)
    u = (pial - white) / thick[:, None]
    nv = len(thick)
    # MEG: sum over vertices and cell classes of segment moments x lead fields at the segment positions
    meg = 0.0
    sub = sub_cells()
    cells_per_vertex = {c: sub[c]["density"] * 1e6 * patch["area"] * patch["weight"] for c in sub}
    moment = np.zeros(TICKS)
    centre_num, centre_den = np.zeros(TICKS), np.zeros(TICKS)
    lam_cur = None
    seed_i = int(np.flatnonzero(patch["verts"] == patch["seed"])[0])
    probe_sources, probe_currents = [], []
    jobs, pos_all, ori_all = [], [], []
    for v in range(nv):
        srcs, lam_v = column_sources(thick[v] * 1e3, variant)
        if v == seed_i:
            lam_cur = lam_v
        for cell, s in srcs.items():
            if s["seg"] is None:
                continue
            soma = pial[v] - sub[cell]["soma"] * thick[v] * u[v]
            pos = soma + s["seg_z"][:, None] * u[v]
            jobs.append((v, cell, s, soma, len(pos)))
            pos_all.append(pos)
            ori_all.append(np.tile(u[v], (len(pos), 1)))
    lf_all = lead(np.concatenate(pos_all), np.concatenate(ori_all))          # one forward computation per patch
    col = 0
    for v, cell, s, soma, n in jobs:
        lf = lf_all[:, col:col + n]
        col += n
        meg = meg + cells_per_vertex[cell][v] * (s["seg"] @ lf.T)
        moment += cells_per_vertex[cell][v] * s["seg"].sum(1)
        depth = sub[cell]["soma"] - s["seg_z"] / thick[v]               # centre of the primary current (frac.)
        centre_num += cells_per_vertex[cell][v] * s["seg"] @ depth
        centre_den += cells_per_vertex[cell][v] * s["seg"].sum(1)
        if np.linalg.norm(pial[v] - pial[seed_i]) <= 1.5e-3:                # cells near the probe: LFP sources
            lateral = rng.normal(size=(2, 3)) * 0.25e-3
            lateral -= np.outer(lateral @ u[v], u[v])
            for lat in lateral:
                probe_sources.append(soma + lat + s["node_z"][:, None] * u[v])
                probe_currents.append(s["node"] * cells_per_vertex[cell][v] / 2)
    # laminar probe along the seed column, 100 µm spacing from 0.2 mm above pia to 0.2 mm below white
    t0 = thick[seed_i]
    zc = np.arange(-0.2e-3, t0 + 0.2e-3 + 1e-9, 1e-4)
    contacts = pial[seed_i] - zc[:, None] * u[seed_i]
    srcp = np.concatenate(probe_sources)
    curp = np.concatenate(probe_currents, axis=1)
    lfp = ex.point_source_potential(srcp, curp, contacts, r_min_m=20e-6)
    csd = ex.standard_csd(lfp, 1e-4)
    # depth comparison: patches on 11 surfaces, link-vector orientation, true extent
    fr = SURF_FRAC
    surf = np.concatenate([pial - f * thick[:, None] * u for f in fr])
    g = (lead(surf, np.tile(u, (len(fr), 1))) .reshape(-1, len(fr), nv) @ (patch["weight"] * patch["area"])).T
    with np.errstate(invalid="ignore", divide="ignore"):
        centre = np.where(np.abs(centre_den) > 0, centre_num / centre_den, np.nan)
    active_mm2 = float((patch["area"] * patch["weight"]).sum() * 1e6)
    scale = TARGET_DENSITY / (np.abs(moment).max() * 1e9 / active_mm2)
    meg, moment, lfp, csd = meg * scale, moment * scale, lfp * scale, csd * scale
    return dict(meg=meg, moment=moment, lfp=lfp, csd=csd, active_mm2=active_mm2, epsc_peak_A=EPSC_PEAK_A * scale, csd_depth=(zc[1:-1] / t0), g=g, surf_frac=fr, centre=centre,
                lam_current=lam_cur, thickness_mm=float(t0 * 1e3))


def infer(meg, g, snr_db, seed=0):
    """Sliding-window depth evidence; returns per window the best surface, its margin and the per-surface evidence."""
    rng = np.random.default_rng(seed)
    power = float((meg ** 2).mean())
    noise_var = power * (1e-6 if snr_db is None else 10 ** (-snr_db / 10))
    y = meg.T + (0 if snr_db is None else rng.normal(size=meg.T.shape) * np.sqrt(noise_var))
    out = []
    for t0 in range(0, TICKS - WINDOW_MS + 1, STEP_MS):
        ev = ex.depth_log_evidence(y[:, t0:t0 + WINDOW_MS] * np.hanning(WINDOW_MS), g, noise_var)
        rel = ev - ev.min()
        lam = {k: float(np.mean([rel[i] for i, f in enumerate(SURF_FRAC) if lamina(min(f, 0.999)) == k]))
               for k in LAMINAE}
        fam = {}
        for k, val in lam.items():
            fam[FAMILY[k]] = max(fam.get(FAMILY[k], -np.inf), val)
        order = sorted(fam, key=fam.get, reverse=True)
        best_lam = max(lam, key=lam.get)
        out.append(dict(t_ms=t0 + WINDOW_MS / 2, best_surface=int(np.argmax(ev)), best_lamina=best_lam,
                        family=FAMILY[best_lam], margin=float(fam[order[0]] - fam[order[1]]), delta_f=rel.tolist(),
                        lamina_delta_f=lam))
    return out


def run(geometry="sphere", subjects_dir=None, n_seeds=3, seed=0, variant="base"):
    patches, lead, info = (fsaverage_geometry(subjects_dir, n_seeds) if geometry == "fsaverage"
                           else sphere_geometry())
    result = dict(geometry=info, variant=variant, laminae=LAMINAE, cells=CELLS, populations=POPULATIONS,
                  pathways=[list(p[:2]) + [list(p[2]), p[3]] for p in PATHWAYS], snr_db=SNR_DB, patches=[])
    for k, patch in enumerate(patches):
        sim = simulate_patch(patch, lead, seed + k, variant)
        lam = sim["lam_current"]
        lam_order = list(LAMINAE)
        lam_mat = np.stack([lam[x] for x in lam_order])
        truth = []
        for t in range(0, TICKS - WINDOW_MS + 1, STEP_MS):
            sl = slice(t, t + WINDOW_MS)
            dom = lam_order[int(np.argmax(lam_mat[:, sl].sum(1)))] if lam_mat[:, sl].sum() > 0 else None
            c = sim["centre"][sl]
            w = np.abs(sim["meg"][sl]).sum(1)
            cen = float(np.nansum(c * w) / w.sum()) if w.sum() > 0 and np.isfinite(c).any() else float("nan")
            truth.append(dict(t_ms=t + WINDOW_MS / 2, synapse_lamina=dom, current_centre_frac=cen,
                              current_centre_lamina=lamina(cen) if np.isfinite(cen) else None))
        inf = {str(s): infer(sim["meg"], sim["g"], s, seed + 10 * k) for s in SNR_DB}
        rms = np.sqrt((sim["meg"] ** 2).mean(1))
        result["patches"].append(dict(
            seed_vertex=patch["seed"], vertices=int(len(patch["verts"])), score=patch["score"],
            lead_field_difference=patch["lead_field_difference"], thickness_mm=sim["thickness_mm"],
            meg_rms_fT=(rms * 1e15).tolist(), peak_ms=int(np.argmax(rms)),
            moment_nAm=(sim["moment"] * 1e9).tolist(), peak_moment_nAm=float(np.abs(sim["moment"]).max() * 1e9),
            active_area_mm2=sim["active_mm2"], epsc_peak_pA=sim["epsc_peak_A"] * 1e12,
            lfp_peak_uV=float(np.abs(sim["lfp"]).max() * 1e6), truth=truth, inference=inf,
            csd=sim["csd"].tolist(), csd_depth_frac=sim["csd_depth"].tolist()))
    return result


def summary(result):
    """Per patch and SNR, over the windows with signal: the fraction where the laminar family (supragranular,
    granular, infragranular) chosen by MEG equals that of the lamina receiving most synaptic current, and that of the
    centre of the primary current; and the sequences of families over time (MEG: "undecided" when the winning family
    beats the next by 3 or less in mean evidence per lamina, as the family comparison of Szul et al.)."""
    rows = []
    for p in result["patches"]:
        rms = np.array(p["meg_rms_fT"])
        for snr, inf in p["inference"].items():
            sig = [i for i, tr in enumerate(p["truth"])
                   if rms[int(tr["t_ms"] - WINDOW_MS / 2):int(tr["t_ms"] + WINDOW_MS / 2)].max() > 0.1 * rms.max()]
            same_syn = np.mean([inf[i]["family"] == FAMILY[p["truth"][i]["synapse_lamina"]] for i in sig])
            same_cen = np.mean([inf[i]["family"] == FAMILY[p["truth"][i]["current_centre_lamina"]] for i in sig])
            seq = []
            for i in sig:
                lab = inf[i]["family"] if inf[i]["margin"] > 3 else "undecided"
                if not seq or seq[-1][1] != lab:
                    seq.append((inf[i]["t_ms"], lab))
            truth_seq = []
            for i in sig:
                lab = FAMILY[p["truth"][i]["synapse_lamina"]]
                if not truth_seq or truth_seq[-1][1] != lab:
                    truth_seq.append((p["truth"][i]["t_ms"], lab))
            rows.append(dict(seed_vertex=p["seed_vertex"], snr_db=snr, windows=len(sig),
                             meg_equals_synapse_lamina=float(same_syn), meg_equals_current_centre=float(same_cen),
                             meg_sequence=seq, synapse_sequence=truth_seq, peak_ms=p["peak_ms"],
                             peak_fT=float(rms.max()), peak_moment_nAm=p["peak_moment_nAm"],
                             epsc_peak_pA=p["epsc_peak_pA"], lfp_peak_uV=p["lfp_peak_uV"]))
    return rows


def figure(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p = result["patches"][0]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
    csd = np.array(p["csd"]).T
    dep = np.array(p["csd_depth_frac"])
    lim = np.abs(csd).max()
    ax[0].imshow(csd, aspect="auto", cmap="RdBu", vmin=-lim, vmax=lim,
                 extent=[0, TICKS, dep[-1], dep[0]])
    ax[0].set(title="laminar probe: CSD (red = sink)", xlabel="ms", ylabel="depth (fraction of thickness)")
    inf = p["inference"][str(SNR_DB[0])]
    ev = np.array([r["delta_f"] for r in inf]).T
    t = [r["t_ms"] for r in inf]
    ax[1].imshow(ev, aspect="auto", cmap="viridis", extent=[t[0], t[-1], 1, 0])
    ax[1].set(title="MEG depth evidence (no noise)", xlabel="ms", ylabel="surface (0 = pial, 1 = white)")
    for k, (lo, hi) in LAMINAE.items():
        for a in ax[:2]:
            a.axhline(hi, color="w", lw=0.5)
    ax[2].plot(np.arange(TICKS), p["meg_rms_fT"], color="k")
    ax[2].set(title="MEG RMS over sensors", xlabel="ms", ylabel="fT")
    for a in ax[:2]:
        a.set_xlim(0, TICKS)
    fig.savefig(path, dpi=120)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--subjects-dir", default=None, help="directory containing fsaverage (else: sphere model)")
    ap.add_argument("--seeds", type=int, default=3, help="number of V1 seed vertices (fsaverage)")
    ap.add_argument("--variant", default="base", choices=list(VARIANTS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--figure", default=None)
    args = ap.parse_args(argv)
    geometry = "fsaverage" if args.subjects_dir else "sphere"
    res = run(geometry, args.subjects_dir, args.seeds, variant=args.variant)
    res["summary"] = summary(res)
    for r in res["summary"]:
        print(f"vertex {r['seed_vertex']}, SNR {r['snr_db']} dB, peak {r['peak_ms']} ms ({r['peak_fT']:.0f} fT): MEG family = family of the "
              f"synaptic input in {r['meg_equals_synapse_lamina']:.0%}, = family of the current centre in "
              f"{r['meg_equals_current_centre']:.0%} of {r['windows']} windows")
        print("   synaptic input:", " -> ".join(f"{lam}@{t:.0f}" for t, lam in r["synapse_sequence"]))
        print("   MEG           :", " -> ".join(f"{lam}@{t:.0f}" for t, lam in r["meg_sequence"]))
    if args.out:
        Path(args.out).write_text(json.dumps(res))
    if args.figure:
        figure(res, args.figure)
    return res


if __name__ == "__main__":
    main()
