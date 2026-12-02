"""Ground-truth benchmark of laminar MEG driven by measured cortical currents.

Laminar MEG (Bonaiuto et al. 2018, NeuroImage 167:372; Szul et al. 2026, Nat Commun 17:10128) compares source patches
on 11 depth surfaces of the cortex and reports the depth that fits best. Here the sources are not a model: they are
the currents measured across the depth of primary visual cortex (flash-evoked laminar CSD of mouse V1, Allen Visual
Coding Neuropixels, DANDI 000021; layers from the CCFv3 atlas; see `laminar_csd_mouse_v1.py`). Each measured cascade is
placed, on normalised depth, in columns of a human head (fsaverage, 3-layer BEM, 275 magnetometers) and the published
depth comparison is run on the simulated MEG, window by window. Since the currents that made the data are known at
every depth and millisecond, the output answers: which surface wins, when, and is it the layer that received input?

Physics, without a single-dipole reduction: the CSD gives the intracellular axial current density J(z) of the column
(`axial_current`, dJ/dz = -CSD), which is projected at every depth through that depth's lead field; J is scaled so the
measured dipole moment per unit area is kept (it is similar across species: Murakami & Okada 2015, NeuroImage 111:49).

Conditions (each a robustness check of the conclusions):
- column orientation: crown (0-20 deg from radial), bank (40-65 deg), wall (75-90 deg), `N_PER_BIN` columns each;
- CSD estimate: standard (3-point smoothing) and delta-source inverse CSD (`delta_icsd`, Pettersen et al. 2006) with
  disc radii 0.5 and 1 mm (finite column width; no lost edge channels), each smoothed over 3 contacts;
- noise: white sensor noise, or brain noise (1000 random cortical dipoles in both hemispheres), at one SNR per
  recording (signal power over the 20-200 ms response / noise power), so early, weak windows keep their physical SNR;
  the inversion estimates the noise variance from the 100 ms before the flash, as on real data;
- co-registration: candidate patches at the true place, or displaced by `JITTER_MM`.

Per window (`WIN` samples, every `STEP`): detected if the best patch beats noise alone (`null_log_evidence`) by 3 nats;
the chosen surface; truth = the layer of the strongest sink and the current centre (`csd_current_centre`).
Times are mouse times (one flash response of mouse V1); only the laminar pattern is carried to the human head.

Run:  python examples/laminar_meg_benchmark.py --cache <mouse cache> --subjects-dir <dir with fsaverage>
                                               --out results.json [--figure fig.png]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import laminar_csd_mouse_v1 as mouse                        # noqa: E402  (reader and CSD of the mouse data)
from neurogenesis.analysis import extracellular as ex      # noqa: E402

ORIENT_BINS = {"crown": (0.0, 20.0), "bank": (40.0, 65.0), "wall": (75.0, 90.0)}   # deg between column and radial
N_PER_BIN = 2
THICK_MM = (2.5, 3.1)
PATCH_MM, FWHM_MM = 4.0, 5.0
SNRS = (None, 20.0, 10.0, 0.0)
NOISES = ("sensor", "brain")
CSDS = ("standard", "icsd 0.5 mm", "icsd 1 mm")
JITTER_MM = (0.0, 2.0)
WIN, STEP = 10, 5                       # samples at 1250 Hz: 8 ms windows every 4 ms
DETECT = 3.0                            # nats
N_CAL = 3000                            # samples of noise-only recording for the noise covariance
N_NULL_WIN = 100                        # pure-noise windows to measure the false-positive rate
GRID = np.linspace(0.0, 1.0, 41)        # depth fractions (0 pia, 1 white matter) of the lead-field grid
SURF = np.linspace(0.0, 1.0, 11)
SEED = 20261202
EXAMPLE_SESSION = "751348571"           # the session shown in the figure


# ----------------------------------------------------------------------------------------------------------- currents
def column_currents(d, method):
    """Cortical part of one session: CSD (T, C) on the cortical contacts (superficial first), their depth fractions,
    layer names, the axial current J (T, C) (A/m², towards the pia), the cortical thickness (m) and layer bounds."""
    erp, vpos, layers = d["erp"], d["vpos"], d["layers"]
    order = np.argsort(-vpos)
    v, e, lay = vpos[order] * 1e-6, erp[:, order], layers[order]
    if method == "standard":
        c, _, idx = mouse.csd(erp, vpos, "hamming3")
        v, lay = v[1:-1], lay[1:-1]
    else:
        r = float(method.split()[1]) * 1e-3
        c = ex.delta_icsd(e, v, r)
        cp = np.pad(c, ((0, 0), (1, 1)), mode="edge")
        c = 0.23 * cp[:, :-2] + 0.54 * cp[:, 1:-1] + 0.23 * cp[:, 2:]
    cort = np.flatnonzero(np.isin(lay, mouse.CORTEX))
    if len(cort) < 10:
        return None
    k = np.arange(cort.min(), cort.max() + 1)
    h = float(np.abs(np.diff(v)).mean())
    height = v[k] - v[k].min()                             # height above the deepest cortical contact (m)
    thick = height.max() + h
    frac = (v[k].max() + h / 2 - v[k]) / thick
    j = ex.axial_current(c[:, k], height)                  # contacts top first: height decreasing
    names = lay[k]
    bounds = {n: (float(frac[names == n].min() - 0.5 * h / thick), float(frac[names == n].max() + 0.5 * h / thick))
              for n in mouse.CORTEX if (names == n).any()}
    return dict(csd=c[:, k], frac=frac, layers=names, j=j, height=height, thick=thick, h=h, bounds=bounds)


def layer_at(bounds, f):
    for n, (lo, hi) in bounds.items():
        if lo <= f < hi:
            return n
    return "1" if f < 0.5 else "6b"


# --------------------------------------------------------------------------------------------------------------- head
def head(subjects_dir, cache=None):
    """Columns of the fsaverage left hemisphere stratified by orientation, lead fields of each column on `GRID`
    (S, G) per unit dipole moment density (A·m per m² of cortex), candidate surface fields (exact and displaced by
    `JITTER_MM`), and brain-noise lead fields (S, 1000)."""
    if cache is not None and Path(cache).exists():
        z = np.load(cache, allow_pickle=True)
        return z["h"].item()
    import mne
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    fs = Path(subjects_dir) / "fsaverage"
    rng = np.random.default_rng(SEED)
    bem = mne.read_bem_solution(fs / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif", verbose=False)
    skin, _ = mne.read_surface(fs / "bem" / "outer_skin.surf")
    skin = skin * 1e-3
    centre = skin.mean(0)
    dirs, _ = ex.cap_sensors(275, 1.0, max_polar_deg=110, axis=(0.0, 0.0, 1.0))   # a whole-head helmet
    sk = skin - centre
    skn = sk / np.linalg.norm(sk, axis=1)[:, None]
    r_scalp = np.linalg.norm(sk[np.argmax(dirs @ skn.T, axis=1)], axis=1)
    sensors = centre + dirs * (r_scalp + 0.02)[:, None]

    def lead(pos, ori):
        return ex.mne_lead_field(pos, ori, sensors, dirs, bem)

    surf = {}
    for hemi in ("lh", "rh"):
        white, faces = mne.read_surface(fs / "surf" / f"{hemi}.white")
        pial, _ = mne.read_surface(fs / "surf" / f"{hemi}.pial")
        labs = mne.read_labels_from_annot("fsaverage", "aparc", hemi=hemi, subjects_dir=str(subjects_dir), verbose=False)
        ok = np.zeros(len(pial), bool)
        for lab in labs:
            if not lab.name.startswith(("unknown", "corpuscallosum")):
                ok[lab.vertices] = True
        surf[hemi] = (white * 1e-3, pial * 1e-3, faces, ok)
    # brain noise: 500 random cortical dipoles per hemisphere, along the column
    noise_pos, noise_ori = [], []
    for hemi in ("lh", "rh"):
        white, pial, _, ok = surf[hemi]
        v = rng.choice(np.flatnonzero(ok), 500, replace=False)
        u = pial[v] - white[v]
        noise_pos.append((pial[v] + white[v]) / 2)
        noise_ori.append(u / np.linalg.norm(u, axis=1)[:, None])
    noise_lf = lead(np.concatenate(noise_pos), np.concatenate(noise_ori))
    # columns of the left hemisphere
    white, pial, faces, ok = surf["lh"]
    thick = np.linalg.norm(pial - white, axis=1)
    u_all = (pial - white) / np.maximum(thick, 1e-9)[:, None]
    rad = pial - centre
    rad /= np.linalg.norm(rad, axis=1)[:, None]
    angle = np.degrees(np.arccos(np.clip(np.abs((u_all * rad).sum(1)), 0, 1)))
    dist = np.linalg.norm(pial - centre, axis=1)              # distance from the head centre: superficial = large
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    w_e = np.linalg.norm(pial[e[:, 0]] - pial[e[:, 1]], axis=1)
    graph = coo_matrix((w_e, (e[:, 0], e[:, 1])), shape=(len(pial),) * 2).tocsr()
    tri = np.cross(pial[faces[:, 1]] - pial[faces[:, 0]], pial[faces[:, 2]] - pial[faces[:, 0]])
    area = np.zeros(len(pial))
    np.add.at(area, faces.ravel(), np.repeat(np.linalg.norm(tri, axis=1) / 6, 3))
    cols = []
    for name, (lo, hi) in ORIENT_BINS.items():
        cand = np.flatnonzero(ok & (thick >= THICK_MM[0] * 1e-3) & (thick <= THICK_MM[1] * 1e-3)
                              & (angle >= lo) & (angle < hi))
        cand = cand[dist[cand] >= np.percentile(dist[ok], 50)]   # the outer half of the cortex (not deep sulci)
        for s in rng.choice(cand, N_PER_BIN, replace=False):
            dd = dijkstra(graph, indices=int(s), limit=PATCH_MM * 1e-3)
            verts = np.flatnonzero(np.isfinite(dd))
            wgt = np.exp(-dd[verts] ** 2 / (2 * (FWHM_MM * 1e-3 / 2.355) ** 2)) * area[verts]
            u = u_all[verts]
            th = thick[verts]
            pts = np.concatenate([pial[verts] - f * th[:, None] * u for f in GRID])
            lf = lead(pts, np.tile(u, (len(GRID), 1))).reshape(len(sensors), len(GRID), len(verts)) @ wgt
            fields = {}
            for jit in JITTER_MM:
                shift = 0.0
                if jit > 0:
                    dvec = rng.normal(size=3)
                    shift = dvec / np.linalg.norm(dvec) * jit * 1e-3
                sp = np.concatenate([pial[verts] + shift - f * th[:, None] * u for f in SURF])
                fields[str(jit)] = (lead(sp, np.tile(u, (len(SURF), 1)))
                                    .reshape(len(sensors), len(SURF), len(verts)) @ wgt).T
            cols.append(dict(bin=name, vertex=int(s), angle=float(angle[s]), thickness_mm=float(thick[s] * 1e3),
                             area_mm2=float(wgt.sum() * 1e6), lf=lf, fields=fields))
    h = dict(columns=cols, noise_lf=noise_lf, n_sensors=len(sensors))
    if cache is not None:
        np.savez(cache, h=np.array(h, dtype=object))
    return h


def meg(col, cur):
    """Sensor field (S, T) (T) of a column carrying the axial current of `cur` (depth fractions, A/m²), with the
    measured dipole moment per unit area kept: integral of J over the human depth equals that over the mouse depth."""
    jg = np.stack([np.interp(GRID, cur["frac"], row, left=0.0, right=0.0) for row in cur["j"]])   # (T, G)
    return col["lf"] @ (jg * cur["thick"] * (GRID[1] - GRID[0])).T


# ---------------------------------------------------------------------------------------------------------- benchmark
def windows(t):
    starts = np.arange(0, len(t) - WIN + 1, STEP)
    return starts, t[starts + WIN // 2]


def truth(cur, t):
    """Per window: depth fraction and layer of the strongest sink, the current centre (fraction; nan outside the
    cortex) and the dipole moment per unit area (A/m)."""
    starts, tc = windows(t)
    out = []
    for s in starts:
        c = cur["csd"][s:s + WIN].mean(0)
        k = int(np.argmin(c))
        r = ex.csd_current_centre(c, cur["height"])
        cen = (cur["height"].max() + cur["h"] / 2 - r["centre"][0]) / cur["thick"]
        cen = float(cen) if 0 <= cen <= 1 else float("nan")
        out.append(dict(sink=float(cur["frac"][k]), sink_layer=str(cur["layers"][k]), centre=cen, p=float(r["p"][0]),
                        csd_abs=float(np.abs(c).sum())))
    return tc, out


def whitener(noise):
    """Pre-whitening matrix from a noise-only recording (S, N), as from empty-room or single-trial baselines, with a
    1 % ridge; returns W with W C Wᵀ = I."""
    c = noise @ noise.T / noise.shape[1]
    c += 0.01 * np.trace(c) / len(c) * np.eye(len(c))
    val, vec = np.linalg.eigh(c)
    return (vec / np.sqrt(val)) @ vec.T


def invert(y, fields, nv):
    """Per window: (detected, chosen surface fraction, margin of the best surface over the next best (nats)) for
    (whitened) data y (S, T) with noise variance nv."""
    starts = np.arange(0, y.shape[1] - WIN + 1, STEP)
    res = []
    for s in starts:
        seg = y[:, s:s + WIN]
        ev = ex.depth_log_evidence(seg, fields, nv)
        best = int(np.argmax(ev))
        res.append((bool(ev[best] - ex.null_log_evidence(seg, nv) > DETECT), float(SURF[best]),
                    float(ev[best] - np.max(np.delete(ev, best)))))
    return res


def run_session(d, h, i_ses):
    t = d["t"]
    base = t < 0
    resp = (t >= 0.02) & (t <= 0.2)
    rows = []
    for method in CSDS:
        cur = column_currents(d, method)
        if cur is None:
            return None
        tc, tr = truth(cur, t)
        first = mouse.measure(d["erp"], t, d["vpos"], d["layers"])
        first_ms = first["first_sink_ms"] if first else float("nan")
        for i_col, col in enumerate(h["columns"]):
            b = meg(col, cur)
            b = b - b[:, base].mean(1, keepdims=True)
            power = float((b[:, resp] ** 2).mean())
            for i_snr, snr in enumerate(SNRS):
                for i_noise, noise in enumerate(NOISES):
                    if snr is None and i_noise > 0:
                        continue
                    rng = np.random.default_rng([SEED, i_ses, i_col, i_snr, i_noise, CSDS.index(method)])
                    if snr is None:
                        y, w, nv = b, np.eye(len(b)), power * 1e-8
                        null = None
                    else:
                        def draw(n_t):
                            if noise == "sensor":
                                return rng.normal(size=(len(b), n_t))
                            return h["noise_lf"] @ rng.normal(size=(h["noise_lf"].shape[1], n_t))
                        n, cal, pure = draw(b.shape[1]), draw(N_CAL), draw(WIN * N_NULL_WIN)
                        scale = np.sqrt(power * 10 ** (-snr / 10) / (n ** 2).mean())
                        y = b + n * scale
                        w, nv = whitener(cal * scale), 1.0
                        null = pure * scale
                    for jit in JITTER_MM:
                        if snr is None and jit > 0:
                            continue
                        fw = col["fields"][str(jit)] @ w.T
                        inv = invert(w @ y, fw, nv)
                        fp = float(np.mean([r[0] for r in invert(w @ null, fw, nv)])) if null is not None else None
                        rows.append(dict(csd=method, column=i_col, bin=col["bin"], snr=snr, noise=noise if snr is not None else "none",
                                         jitter_mm=jit, first_sink_ms=first_ms,
                                         chosen=[r[1] for r in inv], detected=[r[0] for r in inv],
                                         margin=[r[2] for r in inv], false_positive=fp))
        rows.append(dict(csd=method, truth=tr, t_ms=(tc * 1e3).tolist(), bounds=cur["bounds"],
                         field_peak_ft=[float(np.abs(meg(col, cur)).max() * 1e15) for col in h["columns"]],
                         field_rms=[[float(np.sqrt((meg(col, cur)[:, s:s + WIN] ** 2).mean())) for s in windows(t)[0]]
                                    for col in h["columns"]],
                         p_peak_nam_per_mm2=float(np.nanmax(np.abs([x["p"] for x in tr])) * 1e3)))
    return rows


def summarise(sessions, columns):
    """Robustness table: for every condition, over sessions and columns,
    - onset_field_fraction / onset_csd_fraction: noiseless MEG field (rms) / summed abs(CSD) in the window that starts
      at the first sink, as fractions of their maxima over 20-200 ms (physical, independent of noise and origin);
    - deepest / pial_when_cancelling / coherent: fraction of detected windows whose chosen surface is the deepest or
      the pial one, when the column's currents cancel (current centre outside the cortex) or form one dipole;
    - false_positive: fraction of pure-noise windows detected;
    - same_layer_as_sink / centre: over detected windows of 20-200 ms, fraction whose chosen surface lies in the
      layer of the strongest sink / of the current centre, with the agreement expected by chance; distance_to_centre:
      median abs difference (depth fraction)."""
    keys = {}
    for ses in sessions:
        truths = {r["csd"]: r for r in ses["rows"] if "truth" in r}
        for r in ses["rows"]:
            if "truth" in r:
                continue
            tr = truths[r["csd"]]
            t = np.array(tr["t_ms"])
            k = (r["csd"], r["bin"], "none" if r["snr"] is None else f"{r['snr']:g} dB", r["noise"], r["jitter_mm"])
            a = keys.setdefault(k, dict(sink=[], centre=[], dist=[], fp=[], cancel=[], coherent=[], field_frac=[],
                                        csd_frac=[], chosen_layer=[], sink_layer=[], centre_layer=[]))
            det = np.array(r["detected"])
            ch = np.array(r["chosen"])
            # the window that starts at the first sink (window centres are WIN / 2 samples after their start)
            on = (int(np.argmin(np.abs(t - r["first_sink_ms"] - WIN / 2 / 1.25))) if np.isfinite(r["first_sink_ms"])
                  else None)
            if r["false_positive"] is not None:
                a["fp"].append(r["false_positive"])
            resp = (t >= 20) & (t <= 200)
            if on is not None:
                fr = np.array(tr["field_rms"][r["column"]])
                cs = np.array([g["csd_abs"] for g in tr["truth"]])
                a["field_frac"].append(fr[on] / fr[resp].max())
                a["csd_frac"].append(cs[on] / cs[resp].max())
            for i in np.flatnonzero(det & resp):
                g = tr["truth"][i]
                lay = layer_at(tr["bounds"], ch[i])
                a["sink"].append(lay == g["sink_layer"])
                a["chosen_layer"].append(lay)
                a["sink_layer"].append(g["sink_layer"])
                if np.isfinite(g["centre"]):
                    a["coherent"].append(ch[i])
                    a["centre"].append(lay == layer_at(tr["bounds"], g["centre"]))
                    a["centre_layer"].append((lay, layer_at(tr["bounds"], g["centre"])))
                    a["dist"].append(abs(ch[i] - g["centre"]))
                else:
                    a["cancel"].append(ch[i])
    def chance(pairs):
        """Agreement expected if the chosen layer were independent of the true one (product of the marginals)."""
        if not pairs:
            return None
        x, y = zip(*pairs)
        return float(sum(np.mean(np.array(x) == n) * np.mean(np.array(y) == n) for n in set(x) | set(y)))

    def frac(v, cond):
        return float(np.mean([cond(x) for x in v])) if v else None

    out = []
    for (csd, b, snr, noise, jit), a in sorted(keys.items(), key=lambda kv: str(kv[0])):
        out.append(dict(csd=csd, bin=b, snr=snr, noise=noise, jitter_mm=jit,
                        n_detected=len(a["sink"]),
                        cancelling_windows=len(a["cancel"]) / max(len(a["sink"]), 1),
                        sink_chance=chance(list(zip(a["chosen_layer"], a["sink_layer"]))),
                        centre_chance=chance(a["centre_layer"]),
                        deepest_when_cancelling=frac(a["cancel"], lambda x: x == 1.0),
                        pial_when_cancelling=frac(a["cancel"], lambda x: x == 0.0),
                        deepest_when_coherent=frac(a["coherent"], lambda x: x == 1.0),
                        pial_when_coherent=frac(a["coherent"], lambda x: x == 0.0),
                        same_layer_as_sink=float(np.mean(a["sink"])) if a["sink"] else None,
                        same_layer_as_centre=float(np.mean(a["centre"])) if a["centre"] else None,
                        distance_to_centre=float(np.median(a["dist"])) if a["dist"] else None,
                        false_positive=float(np.mean(a["fp"])) if a["fp"] else None,
                        onset_field_fraction=float(np.median(a["field_frac"])) if a["field_frac"] else None,
                        onset_csd_fraction=float(np.median(a["csd_frac"])) if a["csd_frac"] else None))
    return out


def onset_cancellation(sessions):
    """Per CSD estimate: fraction of sessions whose column currents cancel (current centre outside the cortex) in the
    window that starts at the first sink, over 20-200 ms and before the flash, and the fraction of noiseless
    inversions (all columns) that choose the pial or deepest surface in that window."""
    out = {}
    for m in CSDS:
        on, resp, pre, ext = [], [], [], []
        for s in sessions:
            tr = [x for x in s["rows"] if "truth" in x and x["csd"] == m][0]
            rows = [x for x in s["rows"] if "truth" not in x and x["csd"] == m]
            if not rows or not np.isfinite(rows[0]["first_sink_ms"]):
                continue
            t = np.array(tr["t_ms"])
            can = np.array([not np.isfinite(g["centre"]) for g in tr["truth"]])
            i = int(np.argmin(np.abs(t - rows[0]["first_sink_ms"] - WIN / 2 / 1.25)))
            on.append(can[i])
            resp.append(can[(t >= 20) & (t <= 200)].mean())
            pre.append(can[t < 0].mean())
            ext.extend(x["chosen"][i] in (0.0, 1.0) for x in rows if x["snr"] is None)
        out[m] = dict(at_first_sink=float(np.mean(on)), response=float(np.mean(resp)), before_flash=float(np.mean(pre)),
                      extreme_surface_at_first_sink=float(np.mean(ext)))
    return out


def run(cache, subjects_dir, head_cache=None):
    h = head(subjects_dir, head_cache)
    sessions = []
    files = sorted(Path(cache).glob("session-*.npz"))
    for i, f in enumerate(files):
        d = np.load(f)
        if "empty" in d:
            continue
        rows = run_session(d, h, i)
        if rows:
            sessions.append(dict(session=f.stem.split("-")[1], rows=rows))
    cols = [{k: v for k, v in c.items() if k not in ("lf", "fields")} for c in h["columns"]]
    phys = [r for s in sessions for r in s["rows"] if "truth" in r and r["csd"] == "standard"]
    ids = [s["session"] for s in sessions]
    return dict(columns=cols, sessions=len(sessions), summary=summarise(sessions, cols),
                onset_cancellation=onset_cancellation(sessions),
                example_index=ids.index(EXAMPLE_SESSION) if EXAMPLE_SESSION in ids else 0, example_column=3,
                dipole_density_nam_per_mm2=float(np.median([r["p_peak_nam_per_mm2"] for r in phys])),
                field_peak_ft=dict(zip([c["bin"] + f" {i}" for i, c in enumerate(cols)],
                                       np.median([r["field_peak_ft"] for r in phys], 0).round(1).tolist())),
                per_session=sessions)


def figure(res, path, cache):
    """(a) one session: CSD over time and depth, the current centre, the strongest sink and the surface chosen by MEG
    (noiseless, and 20 dB brain noise); (b) agreement of the chosen layer with the current centre's and the strongest
    sink's layer against SNR, by orientation, with 0 and 2 mm co-registration error; (c) surfaces chosen when the
    currents form one dipole and when they cancel; (d) fraction of sessions whose currents cancel, over time."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    summ = [r for r in res["summary"] if r["csd"] == "standard"]
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.2), gridspec_kw=dict(width_ratios=[1.4, 1, 1, 1]))
    # (a)
    ses = res["per_session"][res.get("example_index", 0)]
    tr = [r for r in ses["rows"] if "truth" in r and r["csd"] == "standard"][0]
    d = np.load(Path(cache) / f"session-{ses['session']}.npz")
    cur = column_currents(d, "standard")
    tt = d["t"] * 1e3
    lim = np.abs(cur["csd"][(tt > 0) & (tt < 200)]).max()
    ax[0].pcolormesh(tt, cur["frac"], cur["csd"].T, cmap="RdBu", vmin=-lim, vmax=lim, shading="nearest")
    t = np.array(tr["t_ms"])
    cen = np.array([g["centre"] if g["centre"] is not None else np.nan for g in tr["truth"]])
    ax[0].plot(t, cen, color="k", lw=1.5, label="current centre")
    ax[0].plot(t, [g["sink"] for g in tr["truth"]], "x", color="#7a0177", ms=4, label="strongest sink")
    col = res.get("example_column", 3)
    for cond, mk, colr, lab in (((None, "none"), "o", "#e6ab02", "MEG, no noise"),
                                ((20.0, "brain"), "s", "#1b9e77", "MEG, 20 dB brain noise")):
        r = [x for x in ses["rows"] if "truth" not in x and x["csd"] == "standard" and x["column"] == col
             and x["snr"] == cond[0] and x["noise"] == cond[1] and x["jitter_mm"] == 0.0][0]
        det = np.array(r["detected"])
        ax[0].plot(t[det], np.array(r["chosen"])[det] + (0.012 if cond[0] else -0.012), mk, ms=3, color=colr,
                   label=lab, mfc="none")
    for n, (lo, hi) in tr["bounds"].items():
        ax[0].axhline(lo, color="0.5", lw=0.4)
        ax[0].text(201, (lo + hi) / 2, n, va="center", fontsize=7)
    ax[0].set(xlim=(-20, 200), ylim=(1.03, -0.03), xlabel="ms after flash (mouse)", ylabel="depth (0 pia, 1 white matter)",
              title=f"session {ses['session']} (red: sinks)")
    ax[0].legend(fontsize=6.5, loc="lower left", framealpha=0.85)
    # (b)
    snrs = ["0 dB", "10 dB", "20 dB", "none"]
    xs = np.arange(4)
    for b, colr in zip(ORIENT_BINS, ("#1b9e77", "#d95f02", "#7570b3")):
        for jit, ls in ((0.0, "-"), (2.0, "--")):
            ys = []
            for s in snrs:
                rr = [r for r in summ if r["bin"] == b and r["snr"] == s and r["jitter_mm"] == jit
                      and r["noise"] in ("brain", "none")]
                ys.append(rr[0]["same_layer_as_centre"] if rr else np.nan)
            ax[1].plot(xs, ys, ls, color=colr, marker="o", ms=3, label=f"{b}, {jit:g} mm")
        ys = [[r for r in summ if r["bin"] == b and r["snr"] == s and r["jitter_mm"] == 0.0
               and r["noise"] in ("brain", "none")][0]["same_layer_as_sink"] for s in snrs]
        ax[1].plot(xs, ys, ":", color=colr, marker="x", ms=4)
    ch_c = np.mean([r["centre_chance"] for r in summ])
    ch_s = np.mean([r["sink_chance"] for r in summ])
    ax[1].axhspan(ch_s - 0.01, ch_c, color="0.9", zorder=0)
    ax[1].text(0.05, ch_c - 0.03, "chance", fontsize=7, color="0.4")
    ax[1].set(xticks=xs, xticklabels=["0 dB", "10 dB", "20 dB", "no noise"], ylim=(0, 1),
              ylabel="chosen layer = true layer", title="solid/dashed: centre (0/2 mm error)\ndotted: strongest sink")
    ax[1].legend(fontsize=6, ncol=2, loc="upper left")
    # (c)
    chosen_coh, chosen_can = [], []
    for s in res["per_session"]:
        tr = [r for r in s["rows"] if "truth" in r and r["csd"] == "standard"][0]
        t = np.array(tr["t_ms"])
        for r in s["rows"]:
            if "truth" in r or r["csd"] != "standard" or r["snr"] is not None:
                continue
            for i in np.flatnonzero(np.array(r["detected"]) & (t >= 20) & (t <= 200)):
                (chosen_coh if tr["truth"][i]["centre"] is not None else chosen_can).append(r["chosen"][i])
    bins = np.linspace(-0.05, 1.05, 12)
    ax[2].hist(chosen_coh, bins, color="#1b9e77", alpha=0.7, density=True, label="currents form one dipole")
    ax[2].hist(chosen_can, bins, color="#d95f02", alpha=0.7, density=True, label="currents cancel")
    ax[2].set(xlabel="surface chosen by MEG (0 pial, 1 deepest)", ylabel="density", title="no noise, all columns")
    ax[2].legend(fontsize=7)
    # (d)
    frac = []
    for s in res["per_session"]:
        tr = [r for r in s["rows"] if "truth" in r and r["csd"] == "standard"][0]
        frac.append([g["centre"] is None for g in tr["truth"]])
    t = np.array(tr["t_ms"])
    ax[3].plot(t, np.mean(frac, 0), color="#d95f02")
    ax[3].set(xlim=(-20, 200), ylim=(0, 1), xlabel="ms after flash (mouse)", ylabel="fraction of sessions",
              title="column currents cancel")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def clean(x):
    """JSON-ready copy: nan and inf become null, NumPy scalars become Python numbers."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", required=True, help="mouse cache of laminar_csd_mouse_v1.py (fetched if empty)")
    ap.add_argument("--subjects-dir", required=True, help="directory holding fsaverage (mne.datasets.fetch_fsaverage)")
    ap.add_argument("--head-cache", default=None, help="file to cache the head lead fields (.npz)")
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--out", default="laminar_meg_benchmark.json")
    ap.add_argument("--figure", default=None)
    a = ap.parse_args(argv)
    if not a.no_fetch:
        mouse.fetch(a.cache)
    res = run(a.cache, a.subjects_dir, a.head_cache)
    Path(a.out).write_text(json.dumps(clean(res), allow_nan=False))
    for r in res["summary"]:
        if r["csd"] == "standard" and r["jitter_mm"] == 0.0:
            print(r)
    if a.figure:
        figure(res, a.figure, a.cache)


if __name__ == "__main__":
    main()
