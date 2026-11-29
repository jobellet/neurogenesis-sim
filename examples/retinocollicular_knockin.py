"""Retina -> superior colliculus map with measured Eph / ephrin gradients, wild type and Isl2-EphA3 knock-ins.

Compares the `ligand_matching` target rule with the mouse data curated by Hjorth et al. (2015, Dev Neurobiol 75:641-66;
code and data: RetinalMap, ModelDB 183251, GPL-2.0, not copied into this repository):
  - gradients: retinal EphA (EphA4 + EphA5 + EphA6, Reber et al. 2004, Nature) along the nasal-temporal axis and
    collicular ephrin-A (A2 + A3 + A5; Frisen et al. 1998, Neuron; Rashid et al. 2005, Neuron) along the
    anterior-posterior axis, each C0 + C1 exp(-C2 |x - C3|), clipped at 0; the Isl2-EphA3 knock-in adds EphA3 (1.86
    homozygous, 0.93 heterozygous) to a random 40% of the RGCs (Brown et al. 2000, Cell). The dorsal-ventral /
    medial-lateral EphB / ephrin-B profiles are the framework's placeholders.
  - termination zones (TZ) after focal retinal injections in WT, Isl2-EphA3 ki/ki and ki/+ (Brown et al. 2000;
    Reber et al. 2004): injection position (% nasal -> temporal) against TZ position (% anterior -> posterior), one TZ
    per Isl2+ / Isl2- population, or one merged TZ in temporal ki/+ retina (the collapse point).

Model: a 2D retinal sheet and a 2D collicular sheet; each RGC's receptor level is the sum of its EphA genes; the
colliculus expresses ephrin-A as a gene, read by the rule (binned, made monotone); `grow_axons` forms synapses around
each axon's target (sparse cell-list path). A model TZ is the mean collicular position of the synapses of the RGCs in a
strip around the injection position (|x - x_inj| < 0.02, |y - 1/2| < 1/4), per population. Two TZs closer than
`MERGE` (0.10 of the colliculus) count as one. Results describe this simulation.

    python -m neurogenesis data fetch examples/datasets/hjorth2015-retinalmap.json --yes
    python examples/retinocollicular_knockin.py --data ~/.cache/neurogenesis/data/hjorth2015-retinalmap \\
        [--seeds 10] [--competition 1.0] [--reverse-weight w] [--out example_out] [--small]
"""
import argparse
import hashlib
import io
import json
import sys
import warnings
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

PHENOTYPES = ("WT", "Isl2homozygous", "Isl2heterozygous")
TZ_FILES = {"WT": "wt.csv", "Isl2homozygous": "ki.ki.csv", "Isl2heterozygous": "ki.+.csv"}
MERGE = 0.10                     # TZs closer than this (fraction of the colliculus) count as one
STRIP = (0.02, 0.25)             # injection strip half-widths along x (nasal-temporal) and y
NAMES = ["EphA", "EphA3", "EphB", "ephrinA", "ephrinB"]


# --- data --------------------------------------------------------------------------------------------------------------

def _read_text(path, member):
    """Text of `member` (a path suffix inside RetinalMap-master/) from the dataset directory: the ModelDB archive (which
    holds RetinalMap-master.zip), or an unpacked RetinalMap directory. Old Mac line endings become newlines."""
    path = Path(path).expanduser()
    if path.is_dir():
        hits = sorted(path.rglob(member.split("/")[-1]))
        hits = [h for h in hits if str(h).replace("\\", "/").endswith(member)]
        if hits:
            return hits[0].read_text(errors="replace").replace("\r\n", "\n").replace("\r", "\n")
        zips = sorted(path.glob("*.zip"))
        if not zips:
            raise FileNotFoundError(f"{member} not found under {path}")
        path = zips[0]
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        inner = [n for n in names if n.endswith("RetinalMap-master.zip")]
        if inner:
            return _read_text_zip(zipfile.ZipFile(io.BytesIO(z.read(inner[0]))), member)
        return _read_text_zip(z, member)


def _read_bytes(path, member):
    """Bytes of `member` (a path suffix inside RetinalMap-master/), from the dataset directory or archive."""
    path = Path(path).expanduser()
    if path.is_dir():
        hits = [h for h in sorted(path.rglob(member.split("/")[-1])) if str(h).replace("\\", "/").endswith(member)]
        if hits:
            return hits[0].read_bytes()
        path = sorted(path.glob("*.zip"))[0]
    with zipfile.ZipFile(path) as z:
        inner = [n for n in z.namelist() if n.endswith("RetinalMap-master.zip")]
        zz = zipfile.ZipFile(io.BytesIO(z.read(inner[0]))) if inner else z
        hit = [n for n in zz.namelist() if n.endswith(member)]
        if not hit:
            raise FileNotFoundError(member)
        return zz.read(hit[0])


def load_sc_outline(path):
    """Mask of the adult colliculus used by Hjorth et al. (2015) (images/SCadultmouse.png: green channel < 50), as a
    function inside(ap, ml) on their frame (row = ML, column = 1 - AP), and the normalisation they apply: positions
    shifted to start at 0 and divided by the larger extent."""
    import matplotlib.image as mi
    im = mi.imread(io.BytesIO(_read_bytes(path, "images/SCadultmouse.png")), format="png")
    g = im[:, :, 1] * (255.0 if im.max() <= 1.0 else 1.0)
    mask = g < 50
    h, w = mask.shape
    def inside(ap, ml):
        r = np.clip(np.ceil(ml * h).astype(int) - 1, 0, h - 1)
        c = np.clip(np.ceil((1.0 - ap) * w).astype(int) - 1, 0, w - 1)
        ok = (ap > 0) & (ap < 1) & (ml > 0) & (ml < 1)
        return ok & mask[r, c]
    return inside


def _read_text_zip(z, member):
    hit = [n for n in z.namelist() if n.endswith(member)]
    if not hit:
        raise FileNotFoundError(member)
    return z.read(hit[0]).decode("utf-8", "replace").replace("\r\n", "\n").replace("\r", "\n")


def load_gradients(path):
    """Rows of gradients/Eph-ephrins-both-axis-JH.csv as dicts (C0-C3 and phenotype weights as floats)."""
    lines = [ln for ln in _read_text(path, "gradients/Eph-ephrins-both-axis-JH.csv").split("\n") if ln.strip()]
    head = [h.strip().strip('"') for h in lines[0].split(",")]
    rows = []
    for ln in lines[1:]:
        cells = ln.split(",")
        r = dict(zip(head, (c.strip().strip('"') for c in cells)))
        for k in ("Present", "C0", "C1", "C2", "C3") + PHENOTYPES:
            r[k] = float(r[k]) if r.get(k, "") not in ("", None) else 0.0
        rows.append(r)
    return rows


def _xlsx_rows(path, sheet=1):
    """Cell values (str or float) of one worksheet of an .xlsx file, as a list of rows; read with zipfile and the XML
    of the format (shared strings, cell references), so no spreadsheet library is needed."""
    import re
    import xml.etree.ElementTree as ET
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns):
                shared.append("".join(t.text or "" for t in si.iter("{%s}t" % ns["m"])))
        root = ET.fromstring(z.read(f"xl/worksheets/sheet{sheet}.xml"))
    rows = []
    for r in root.iter("{%s}row" % ns["m"]):
        cells = {}
        for c in r.findall("m:c", ns):
            col = re.match(r"[A-Z]+", c.get("r")).group(0)
            idx = 0
            for ch in col:
                idx = idx * 26 + ord(ch) - 64
            v = c.find("m:v", ns)
            if v is None:
                continue
            cells[idx - 1] = shared[int(v.text)] if c.get("t") == "s" else float(v.text)
        rows.append([cells.get(i) for i in range(max(cells) + 1)] if cells else [])
    return rows


def load_elife_retina_ephrin(path):
    """Retinal ephrin-A (Efna2, Efna3, Efna5) in WT RGCs by qPCR, nasal / central / temporal, as fold change from nasal,
    mean over animals (eLife 2020;9:e59754, Figure 1 source data, sheet "Source data fig 1A"). Returns
    {gene: (N, C, T)}. `path`: the .xlsx file or a directory holding it."""
    path = Path(path).expanduser()
    if path.is_dir():
        path = sorted(path.glob("*59754-fig1-data1*.xlsx"))[0]
    rows = _xlsx_rows(path, 1)
    genes, groups, pos = rows[0], rows[1], rows[2]
    data = [r for r in rows[3:] if r]
    out = {}
    gene = group = None
    for i in range(1, len(pos)):
        gene = genes[i] if i < len(genes) and genes[i] else gene
        group = groups[i] if i < len(groups) and groups[i] else group
        if group != "WT" or gene not in ("Efna2", "Efna3", "Efna5"):
            continue
        vals = [r[i] for r in data if i < len(r) and isinstance(r[i], float)]
        if pos[i] == "N":                                          # nasal is the reference: fold 1 in every animal
            vals = vals or [1.0]
        out.setdefault(gene, {})[pos[i]] = float(np.mean(vals))
    return {g: (v["N"], v["C"], v["T"]) for g, v in out.items()}


# Positions of the nasal, central and temporal samples on the nasal-temporal axis: equal thirds of the retina is an
# assumption (the source data give no positions).
ELIFE_NCT_X = (1.0 / 6.0, 0.5, 5.0 / 6.0)


def retina_ephrin_elife(rows, nct, x):
    """Retinal ephrin-A (A2 + A3 + A5) with the measured qPCR shape of each gene (log-linear through the N, C and T
    means, extended at the ends with the nearest slope) and the amplitude of the Hjorth et al. file at the nasal sample
    (qPCR fold changes give no levels between genes). x: nasal (0) -> temporal (1)."""
    total = np.zeros_like(x, dtype=float)
    xs = np.asarray(ELIFE_NCT_X)
    for gene, mol in (("Efna2", "ephrinA2"), ("Efna3", "ephrinA3"), ("Efna5", "ephrinA5")):
        amp = profile([r for r in rows if r["Molecule"] == mol], "Retina", "NT", "ephrin", "WT", xs[:1])[0][0]
        ly = np.log(np.maximum(np.asarray(nct[gene], float), 1e-6))
        sl = np.diff(ly) / np.diff(xs)
        lv = np.interp(x, xs, ly)
        lv = np.where(x < xs[0], ly[0] + sl[0] * (x - xs[0]), lv)
        lv = np.where(x > xs[-1], ly[-1] + sl[-1] * (x - xs[-1]), lv)
        total += amp * np.exp(lv)
    return total


def load_tz(path, phenotype):
    """Measured TZs: array (n, 4) of injection x and TZ positions (Isl2+, Isl2-, merged; NaN where absent), in [0, 1].
    WT has one TZ per injection (stored as the Isl2- column)."""
    txt = _read_text(path, "LemkeIsl2Injections/" + TZ_FILES[phenotype])
    rows = [[float(v) if v.strip().lower() != "nan" else np.nan for v in ln.split(",")]
            for ln in txt.split("\n") if ln.strip()]
    out = np.full((len(rows), 4), np.nan)
    for i, r in enumerate(rows):
        if phenotype == "WT":
            out[i, [0, 2]] = r[:2]
        else:
            out[i, :len(r)] = r[:4]
    return out / 100.0


def profile(rows, structure, axis, prefix, phenotype, x, rng=None):
    """Summed level of the molecules starting with `prefix` (e.g. "EphA") in `structure` along `axis` at positions x,
    for `phenotype`. A weight below 1 (the knock-in's 40%) keeps the molecule in that random fraction of the cells,
    drawn from `rng`, as in the framework; returns (level, mask of the partial molecules)."""
    level, partial = np.zeros_like(x), np.zeros(len(x), bool)
    for r in rows:
        if r["Structure"] != structure or r["Axis"] != axis or not r["Molecule"].startswith(prefix):
            continue
        w = r[phenotype] * r["Present"]
        if w <= 0:
            continue
        v = np.maximum(0.0, r["C0"] + r["C1"] * np.exp(-r["C2"] * np.abs(x - r["C3"])))
        if w < 1:
            m = rng.random(len(x)) < w
            v, partial = v * m, partial | m
        level = level + v
    return level, partial


# --- model -------------------------------------------------------------------------------------------------------------

def build_tissue(rows, phenotype, seed, n_ret=40, n_sc=60, retina_disk=False, sc_outline=None, retina_ephrin=None):
    """Retina (region 0, n_ret^2 cells, z = 0) and colliculus (region 1, n_sc^2 cells, z = 10), jittered grids in
    [0, 1]^2; expression columns NAMES. Retina x = nasal (0) -> temporal (1), colliculus x = anterior -> posterior.
    `retina_disk`: keep only retinal cells within 0.5 of the centre (the flattened retina of Hjorth et al. 2015).
    `retina_ephrin`: a function of retinal x giving the axon ephrin-A level (default: the file's profiles).
    `sc_outline`: a function inside(ap, ml) (load_sc_outline); about n_sc^2 collicular cells are then placed inside it
    and normalised as in the reference (shifted to 0, divided by the larger extent). Collicular cells also express the
    measured collicular EphA (column EphA, for reverse signalling)."""
    from neurogenesis.tissue import Tissue
    rng = np.random.default_rng([seed, 2015])
    def sheet(n):
        g = (np.arange(n) + 0.5) / n
        xy = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
        return np.clip(xy + (rng.random(xy.shape) - 0.5) / n, 0.0, 1.0)
    ret, sc = sheet(n_ret), sheet(n_sc)
    if sc_outline is not None:                                     # grid dense enough to keep about n_sc^2 inside
        frac = max(sc_outline(*sheet(64).T).mean(), 1e-3)
        sc = sheet(int(np.ceil(n_sc / np.sqrt(frac))))
        sc = sc[sc_outline(sc[:, 0], sc[:, 1])]
        sc = (sc - sc.min(0)) / (sc.max(0) - sc.min(0)).max()
    if retina_disk:
        ret = ret[((ret - 0.5) ** 2).sum(1) < 0.25]
    nr, ns = len(ret), len(sc)
    t = Tissue.empty()
    t.add_cells(nr + ns, positions=np.concatenate([np.c_[ret, np.zeros(nr)], np.c_[sc, np.full(ns, 10.0)]]),
                K=len(NAMES), region=np.repeat([0, 1], [nr, ns]))
    endo, _ = profile([r for r in rows if r["Molecule"] != "EphA3-Isl2"], "Retina", "NT", "EphA", phenotype, ret[:, 0])
    ki, isl2 = profile([r for r in rows if r["Molecule"] == "EphA3-Isl2"], "Retina", "NT", "EphA", phenotype,
                       ret[:, 0], rng)
    t.expression[:nr, 0] = endo
    t.expression[:nr, 1] = ki
    t.expression[:nr, 2] = profile(rows, "Retina", "DV", "EphB", phenotype, ret[:, 1])[0]
    t.expression[:nr, 3] = (profile(rows, "Retina", "NT", "ephrin", "WT", ret[:, 0])[0] if retina_ephrin is None
                            else retina_ephrin(ret[:, 0]))                   # axon ephrin-A (reverse signalling)
    t.expression[nr:, 3] = profile(rows, "SC", "AP", "ephrin", phenotype, sc[:, 0])[0]
    t.expression[nr:, 0] = profile(rows, "SC", "AP", "EphA", phenotype, sc[:, 0])[0]    # collicular EphA (reverse)
    t.expression[nr:, 4] = profile(rows, "SC", "ML", "ephrin", phenotype, sc[:, 1])[0]
    t.expression_names = list(NAMES)
    return t, isl2


def guidance(competition=1.0, set_point=None, reverse_weight=None):
    """`ligand_matching` entries: EphA (+ EphA3) repelled by collicular ephrin-A on x, EphB attracted to ephrin-B on y.
    `set_point` (x, y) is needed when competition < 1. `reverse_weight` w adds reverse signalling on x: axons ranked by
    EphA + EphA3 - w * retinal ephrin-A (docs/hypotheses/2026-11-29-retinocollicular-reverse.md)."""
    sp = set_point or (None, None)
    def e(**kw):
        if competition < 1:
            kw["set_point"] = float(sp[kw["axis"]])
        return kw
    x = e(receptor=["EphA", "EphA3"], ligand="ephrinA", axis=0, sign="repel", competition=competition)
    if reverse_weight is not None:
        x["reverse"] = {"ligand": "ephrinA", "weight": float(reverse_weight)}
    return [x, e(receptor="EphB", ligand="ephrinB", axis=1, sign="attract", competition=competition)]


def default_set_point(rows):
    """Absolute rule's set points: the WT mid-retina receptor level balanced against the mid-colliculus ligand level
    (x: R L = s0, y: L = s0 R)."""
    mid = np.array([0.5])
    r_x = profile([r for r in rows if r["Molecule"] != "EphA3-Isl2"], "Retina", "NT", "EphA", "WT", mid)[0][0]
    l_x = profile(rows, "SC", "AP", "ephrin", "WT", mid)[0][0]
    r_y = profile(rows, "Retina", "DV", "EphB", "WT", mid)[0][0]
    l_y = profile(rows, "SC", "ML", "ephrin", "WT", mid)[0][0]
    return float(r_x * l_x), float(l_y / max(r_y, 1e-12))


def grow(tissue, gd_entries, seed, sigma=0.03, p0=0.5):
    """Retina -> colliculus synapses by the grow_axons stage with the ligand_matching target rule."""
    from neurogenesis.params import Const
    from neurogenesis.stages.base import Stage
    params = dict(projections=["0->1"], rules_target=["ligand_matching"], w_clip=2047,
                  bounds_min={"0": [0, 0, -0.5], "1": [0, 0, 9.5]}, bounds_size={"0": [1, 1, 1], "1": [1, 1, 1]},
                  guidance={"0->1": dict(B=np.zeros((3, 3)).tolist(), sigma=sigma, p0=p0, w=300.0,
                                         ligand_matching=gd_entries)})
    return Stage(name="grow_axons", operator="grow_axons", params={k: Const(v) for k, v in params.items()}).run(
        tissue, {}, {}, np.random.default_rng([seed, 1]))


def model_tz(tissue, isl2, injections, weighted=False):
    """Model TZs (Isl2+, Isl2-) at each injection x: mean collicular x of the synapses of the RGCs in the strip
    (weighted by |weight| when `weighted`, as after activity refinement; synapse counts otherwise)."""
    nr = int((tissue.region == 0).sum())
    c = tissue.connectivity
    pos = tissue.positions
    w = np.abs(c.weight).astype(float) if weighted else np.ones(len(c.pre))
    cnt = np.bincount(c.pre, w, nr)[:nr]
    cx = np.bincount(c.pre, w * pos[c.post, 0], nr)[:nr] / np.maximum(cnt, 1e-12)
    rx, ry = pos[:nr, 0], pos[:nr, 1]
    out = np.full((len(injections), 2), np.nan)
    for i, xi in enumerate(injections):
        strip = (np.abs(rx - xi) < STRIP[0]) & (np.abs(ry - 0.5) < STRIP[1]) & (cnt > 0)
        for j, m in enumerate((isl2, ~isl2)):
            sel = strip & m
            if sel.any():
                out[i, j] = float(np.average(cx[sel], weights=cnt[sel]))
    return out


def compare(model, data, phenotype):
    """Error of the model TZs against the measured ones, and the collapse point.

    rmse: over every measured TZ (WT: the one TZ against the Isl2- model TZ; knock-ins: Isl2+ and Isl2- where the data
    has two TZs, the mean of the model pair where it has one merged TZ). merged: per injection, whether the model's two
    TZs are closer than MERGE. collapse: the first injection x from which every model (data) pair is merged; NaN if
    never."""
    err, merged = [], np.zeros(len(data), bool)
    for i, (d, m) in enumerate(zip(data, model)):
        if phenotype == "WT":
            if np.isfinite(d[2]) and np.isfinite(m[1]):
                err.append(m[1] - d[2])
            continue
        merged[i] = np.isfinite(m).all() and abs(m[0] - m[1]) < MERGE
        if np.isfinite(d[3]):                                  # one merged TZ measured
            if np.isfinite(m).all():
                err.append(m.mean() - d[3])
        else:
            for j in (0, 1):
                if np.isfinite(d[j + 1]) and np.isfinite(m[j]):
                    err.append(m[j] - d[j + 1])
    def first_all(flags, xs):
        for k in range(len(flags)):
            if flags[k:].all():
                return float(xs[k])
        return float("nan")
    out = dict(rmse=float(np.sqrt(np.mean(np.square(err)))) if err else float("nan"), n_tz=len(err))
    if phenotype != "WT":
        out.update(collapse_model=first_all(merged, data[:, 0]),
                   collapse_data=first_all(np.isfinite(data[:, 3]), data[:, 0]),
                   merged=merged.tolist())
    return out


# Activity refinement, set on WT pilot seeds 100-102 only (docs/hypotheses/2026-11-29-retinocollicular-activity.md):
# local wave domains (radius 0.15 of the retina, 0.003 per tick), STDP, and competitive elimination after each wave.
REFINE = dict(sigma=0.08, p0=0.12, n_waves=40, wave_ticks=80, speed=0.003, radius=0.15, amplitude=1500, A_plus=20.0,
              A_minus=21.0, w_max=1000.0, prune=150, scale=1500.0, refractory=5, compete_fraction=0.5,
              compete_delta=100, baseline=False)


def refine(tissue, seed, cfg=None, waves_only_region=0):
    """Activity-dependent refinement after the broad initial projection: `n_waves` retinal waves (a front starting at a
    random retinal point, `speed` sheet widths per tick, current `amplitude` for one tick, retina only), each followed
    by STDP on the retina -> colliculus weights (refine_by_activity); then scaling of each collicular cell's input and
    pruning of weak synapses. Neighbouring RGCs, Isl2+ and Isl2- alike, fire together, so the rule can pull their
    terminals together (Koulakov & Tsigankov 2004, BMC Neurosci). Wave origins come from `seed` (example level)."""
    from neurogenesis.params import Const
    from neurogenesis.stages.base import Stage
    cfg = dict(REFINE, **(cfg or {}))
    tissue.refractory[:] = int(cfg["refractory"])                # one spike per cell per passing wave front
    rng = np.random.default_rng([seed, 2004])
    def run_stage(name, op, params, k=0):
        st = Stage(name=name, operator=op, params={a: Const(b) for a, b in params.items()})
        return st.run(tissue, {}, {}, np.random.default_rng([seed, 7, k]))
    for k in range(int(cfg["n_waves"])):
        origin = [float(rng.random()), float(rng.random()), 0.0]
        waves = dict(sources=[origin], speed=cfg["speed"], interval=int(cfg["wave_ticks"]), duration=1,
                     amplitude=int(cfg["amplitude"]), cells={"region": [waves_only_region]})
        if cfg["radius"] is not None:
            waves["radius"] = float(cfg["radius"])                   # a wave domain (Feller et al. 1997, Neuron)
        compete = cfg["compete_fraction"] > 0 and cfg["compete_delta"] > 0
        tissue = run_stage(f"refine_{k}", "refine_by_activity", dict(
            rule="stdp", ticks=int(cfg["wave_ticks"]), A_plus=cfg["A_plus"], A_minus=cfg["A_minus"], w_min=0.0,
            w_max=cfg["w_max"], waves=waves, record=compete), k)
        if compete:   # inputs much less coactive than a target's best input lose weight (Willshaw 1981)
            tissue = run_stage(f"compete_{k}", "competitive_elimination", dict(
                fraction=float(cfg["compete_fraction"]), delta=int(cfg["compete_delta"])), k)
    tissue = run_stage("scale", "scale", dict(target=float(cfg["scale"])))
    tissue = run_stage("prune", "prune", dict(threshold=int(cfg["prune"])))
    return tissue


# Stochastic wiring (`stochastic_wiring` stage): the published model and parameters used by Hjorth et al. (2015) for
# Tsigankov & Koulakov (2006): forward chemistry alpha 90 (EphA / 3.54 x ephrin-A, repulsion) and 1.5 x 90 (EphB x
# ephrin-B, attraction), competition A -500, B 1, D 1, E 0 with exponents 0.5, 2, 2, 0.5, activity gamma 0.05 / 8 with
# the retinal correlation length b 0.11 fitted to measured waves (Stafford et al. 2009, Neuron) and collicular kernel
# a 0.03, 10000 proposal steps per collicular cell, about 2000 RGCs (disc) and 2025 collicular cells.
ENERGY = dict(alpha=90.0, beta=135.0, epha_norm=3.54, gamma=0.05 / 8, b=0.11, a=0.03, steps_per_target=10000,
              max_connections=100, n_ret=50, n_sc=45, reverse=0.0, sc_outline=False, ki_scale=1.0, epha_steep=1.0,
              ephrin_steep=1.0, ki_dose_span=None, isl2_fraction=None, elife=None)


def wire(tissue, seed, cfg=None):
    """Retina -> colliculus by the stochastic_wiring stage (ENERGY settings, updated by `cfg`); synapse weights are
    unit counts (weight_unit 1)."""
    from neurogenesis.params import Const
    from neurogenesis.stages.base import Stage
    cfg = dict(ENERGY, **(cfg or {}))
    nr = int((tissue.region == 0).sum())
    tissue.expression[:nr, :2] /= cfg["epha_norm"]                     # EphA and EphA3, as in the reference
    chem = [dict(src=["EphA", "EphA3"], dst="ephrinA", alpha=cfg["alpha"]),
            dict(src="EphB", dst="ephrinB", alpha=-cfg["beta"])]
    if cfg["reverse"] > 0:     # reverse signalling: retinal ephrin-A repelled by collicular EphA (Rashid et al. 2005)
        chem.append(dict(src="ephrinA", dst="EphA", alpha=cfg["reverse"]))
    params = dict(projection="0->1", steps_per_target=cfg["steps_per_target"], chemistry=chem,
                  activity=dict(gamma=cfg["gamma"], b=cfg["b"], a=cfg["a"]), max_connections=cfg["max_connections"],
                  weight_unit=1, bounds_min={"0": [0, 0, -0.5], "1": [0, 0, 9.5]},
                  bounds_size={"0": [1, 1, 1], "1": [1, 1, 1]})
    st = Stage(name="stochastic_wiring", operator="stochastic_wiring",
               params={k: Const(v) for k, v in params.items()})
    return st.run(tissue, {}, {}, np.random.default_rng([seed, 2006]))


def two_maps_collapse(tissue, n_bins=50, sep=1.5, min_ratio=0.05):
    """Collapse point by the method of Hjorth et al. (2015, locateCollapsePoint), which does not use the knock-in
    labels: the retina is cut into `n_bins` strips along x; in each strip, the collicular positions (x) of the strip's
    synapses (one entry per synapse, units ignored, as there) are split into two clusters; the strip has two maps if
    the cluster means differ by more than sep * (SD1 + SD2) and the smaller cluster holds more than `min_ratio` of
    the larger. The split is the exact 1D two-means optimum (sort, best of all cut points), deterministic where the
    reference used random k-means. The criterion assumes bell-shaped termination zones: a flat (uniform) target
    distribution always splits into "two maps" (half-width apart against 1.5 x the summed SDs, 0.43 of the width).
    Returns (collapse x: centre of the first strip from nasal with one map, inf if all strips have two maps, 0 if none
    has; per-strip flags)."""
    c = tissue.connectivity
    nr = int((tissue.region == 0).sum())
    m = (tissue.region[c.pre] == 0) & (tissue.region[c.post] == 1)
    rx, sx = tissue.positions[c.pre[m], 0], tissue.positions[c.post[m], 0]
    edges = np.linspace(tissue.positions[:nr, 0].min(), tissue.positions[:nr, 0].max(), n_bins + 1)
    b = np.clip(np.searchsorted(edges, rx, "right") - 1, 0, n_bins - 1)
    flags = np.full(n_bins, np.nan)
    for k in range(n_bins):
        v = np.sort(sx[b == k])
        n = len(v)
        if n < 2:
            continue
        cs, cs2 = np.cumsum(v), np.cumsum(v * v)
        i = np.arange(1, n)                                         # cut after i values
        m1, m2 = cs[i - 1] / i, (cs[-1] - cs[i - 1]) / (n - i)
        ss = (cs2[i - 1] - i * m1 ** 2) + ((cs2[-1] - cs2[i - 1]) - (n - i) * m2 ** 2)
        j = int(np.argmin(ss))
        a, bb = v[:j + 1], v[j + 1:]
        ratio = min(len(a), len(bb)) / max(len(a), len(bb))
        s1 = a.std(ddof=1) if len(a) > 1 else 0.0
        s2 = bb.std(ddof=1) if len(bb) > 1 else 0.0
        flags[k] = float(abs(a.mean() - bb.mean()) > sep * (s1 + s2) and ratio > min_ratio)
    valid = ~np.isnan(flags)
    if not valid.any():
        return float("nan"), flags.tolist()
    if np.nansum(flags) == valid.sum():
        return float("inf"), flags.tolist()
    if np.nansum(flags) == 0:
        return 0.0, flags.tolist()
    k = int(np.flatnonzero(flags == 0)[0])
    return float((edges[k] + edges[k + 1]) / 2), flags.tolist()


def scaled_rows(rows, cfg):
    """Gradient rows with uncertain measured values scaled, for sensitivity checks: `ki_scale` multiplies the EphA3
    knock-in level (C0), `epha_steep` the decay rate C2 of the retinal EphA rows, `ephrin_steep` the C2 of the
    collicular ephrin-A rows. All 1 = the measured values. `ki_dose_span` (Willshaw 2023, eNeuro: the extra EphA3 as a
    fraction of the WT EphA span, nasal to temporal; 0.37 for ki/+, twice that for ki/ki) replaces the knock-in
    levels, and `isl2_fraction` the fraction of knock-in RGCs (0.4 in the file, 0.5 in Willshaw 2023)."""
    span = None
    if cfg.get("ki_dose_span") is not None:
        base = [r for r in rows if r["Molecule"] != "EphA3-Isl2"]
        e = profile(base, "Retina", "NT", "EphA", "WT", np.array([0.0, 1.0]))[0]
        span = float(e[1] - e[0])
    out = []
    for r in rows:
        r = dict(r)
        if r["Molecule"] == "EphA3-Isl2":
            r["C0"] *= cfg.get("ki_scale", 1.0)
            if span is not None:
                hom = r["Isl2homozygous"] > 0
                r["C0"] = cfg["ki_dose_span"] * span * (2.0 if hom else 1.0)
            if cfg.get("isl2_fraction") is not None:
                for ph in ("Isl2homozygous", "Isl2heterozygous"):
                    if r[ph] > 0:
                        r[ph] = float(cfg["isl2_fraction"])
        elif r["Structure"] == "Retina" and r["Axis"] == "NT" and r["Molecule"].startswith("EphA"):
            r["C2"] *= cfg.get("epha_steep", 1.0)
        elif r["Structure"] == "SC" and r["Axis"] == "AP" and r["Molecule"].startswith("ephrin"):
            r["C2"] *= cfg.get("ephrin_steep", 1.0)
        out.append(r)
    return out


def _energy_one(args):
    """One (phenotype, seed) energy-model run; module level so that a process pool can call it."""
    data_path, ph, s, cfg = args
    c = dict(ENERGY, **(cfg or {}))
    rows = scaled_rows(load_gradients(data_path), c)
    data = load_tz(data_path, ph)
    outline = load_sc_outline(data_path) if c["sc_outline"] else None
    reph = None
    if c["elife"]:                     # measured retinal ephrin-A shapes (eLife 2020;9:e59754), path to the data
        nct = load_elife_retina_ephrin(c["elife"])
        reph = lambda x: retina_ephrin_elife(rows, nct, x)            # noqa: E731
    t, isl2 = build_tissue(rows, ph, s, n_ret=c["n_ret"], n_sc=c["n_sc"], retina_disk=True, sc_outline=outline,
                           retina_ephrin=reph)
    t = wire(t, s, cfg)
    m = model_tz(t, isl2, data[:, 0], weighted=True)
    cn = t.connectivity
    fp = hashlib.sha256(np.concatenate([cn.pre, cn.post, cn.weight]).astype(np.int64).tobytes()).hexdigest()[:16]
    cp, flags = two_maps_collapse(t)
    return ph, s, dict(compare(m, data, ph), tz=m.tolist(), n_synapses=int(len(cn.pre)),
                       n_units=int(np.abs(cn.weight).sum()), synapse_hash=fp, collapse_two_maps=cp,
                       two_maps_flags=flags)


def run_energy(data_path, seeds, cfg=None, phenotypes=PHENOTYPES, jobs=1):
    """Per phenotype and seed: stochastic wiring (ENERGY), then the TZ comparison (weighted by synapse units).
    `jobs` > 1 runs the (phenotype, seed) pairs in a process pool; the result does not depend on it."""
    tasks = [(str(data_path), ph, s, cfg) for ph in phenotypes for s in seeds]
    if jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(jobs) as ex:
            out = list(ex.map(_energy_one, tasks))
    else:
        out = [_energy_one(t) for t in tasks]
    res = {}
    for ph in phenotypes:
        res[ph] = dict(data=load_tz(data_path, ph).tolist(),
                       per_seed=[r for p2, s, r in sorted(out, key=lambda o: o[1]) if p2 == ph])
    return res


def run(data_path, seeds, competition=1.0, small=False, reverse_weight=None, refine_cfg=None, phenotypes=PHENOTYPES):
    """Per phenotype and seed: grow (and, with `refine_cfg` (a dict, {} for the defaults), refine by activity from a
    broad projection of sigma REFINE["sigma"]; with {"baseline": True} the broad projection without refinement), then
    compare model TZs with the data (weighted by |weight| whenever refine_cfg is given)."""
    rows = load_gradients(data_path)
    sp = default_set_point(rows) if competition < 1 else None
    gd = guidance(competition, sp, reverse_weight)
    kw = dict(n_ret=24, n_sc=36) if small else {}
    res = {}
    refining = refine_cfg is not None
    rcfg = dict(REFINE, **(refine_cfg or {}))
    for ph in phenotypes:
        data = load_tz(data_path, ph)
        per = []
        for s in seeds:
            t, isl2 = build_tissue(rows, ph, s, **kw)
            if refining:
                t = grow(t, gd, s, sigma=rcfg["sigma"], p0=rcfg["p0"])
                if not rcfg["baseline"]:
                    t = refine(t, s, rcfg)
            else:
                t = grow(t, gd, s, sigma=0.05 if small else 0.03)
            m = model_tz(t, isl2, data[:, 0], weighted=refining)
            c = t.connectivity
            fp = hashlib.sha256(np.concatenate([c.pre, c.post]).astype(np.int64).tobytes()).hexdigest()[:16]
            per.append(dict(compare(m, data, ph), tz=m.tolist(), n_synapses=int(len(c.pre)), synapse_hash=fp))
        res[ph] = dict(data=data.tolist(), per_seed=per)
    return res


def summary(res):
    out = {}
    for ph, r in res.items():
        per = r["per_seed"]
        s = {"rmse": [float(np.mean([p["rmse"] for p in per])), float(np.std([p["rmse"] for p in per], ddof=1))
                      if len(per) > 1 else 0.0]}
        if ph != "WT":
            cm = np.array([p["collapse_model"] for p in per])
            s["collapse_model"] = [float(np.nanmean(cm)) if np.isfinite(cm).any() else float("nan"),
                                   int(np.isfinite(cm).sum())]
            s["collapse_data"] = per[0]["collapse_data"]
        out[ph] = s
    return out


def plot(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    phs = [ph for ph in PHENOTYPES if ph in res]
    fig, axes = plt.subplots(1, len(phs), figsize=(3.5 * len(phs), 3.6), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, ph in zip(axes, phs):
        d = np.asarray(res[ph]["data"])
        tz = np.asarray([p["tz"] for p in res[ph]["per_seed"]])            # seeds x injections x 2
        with warnings.catch_warnings():                                       # WT has no Isl2+ cells: NaN column
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nanmean(tz, 0)
        x = d[:, 0]
        if ph == "WT":
            ax.plot(x, mean[:, 1], "-", color="#1f6fb4", label="model")
            ax.plot(x, d[:, 2], "o", color="#222222", label="data")
        else:
            ax.plot(x, mean[:, 0], "-", color="#d1495b", label="model Isl2+")
            ax.plot(x, mean[:, 1], "-", color="#1f6fb4", label="model Isl2-")
            ax.plot(x, d[:, 1], "o", mfc="none", color="#d1495b", label="data Isl2+")
            ax.plot(x, d[:, 2], "o", mfc="none", color="#1f6fb4", label="data Isl2-")
            ax.plot(x, d[:, 3], "s", color="#222222", label="data merged")
        ax.set_title({"WT": "wild type", "Isl2homozygous": "Isl2-EphA3 ki/ki",
                      "Isl2heterozygous": "Isl2-EphA3 ki/+"}[ph], fontsize=10)
        ax.set_xlabel("injection, nasal → temporal")
        ax.set_xlim(0, 1), ax.set_ylim(0, 1)
        ax.legend(fontsize=7, frameon=False)
    axes[0].set_ylabel("TZ, anterior → posterior")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="dataset directory (python -m neurogenesis data fetch ...) or zip")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--competition", type=float, default=1.0)
    ap.add_argument("--model", choices=("matching", "energy"), default="matching",
                    help="matching: ligand_matching + grow_axons (default); energy: stochastic_wiring (ENERGY)")
    ap.add_argument("--steps-per-target", type=int, default=None, help="energy model: override the step count")
    ap.add_argument("--jobs", type=int, default=1, help="energy model: parallel processes")
    ap.add_argument("--sc-outline", action="store_true", help="energy model: the adult collicular outline")
    ap.add_argument("--elife", default=None,
                    help="energy model: measured retinal ephrin-A shapes from this eLife 59754 source-data file or dir")
    ap.add_argument("--reverse-strength", type=float, default=None, help="energy model: reverse signalling alpha")
    ap.add_argument("--phenotypes", default=",".join(PHENOTYPES), help="comma-separated phenotypes to run")
    ap.add_argument("--seed-start", type=int, default=0, help="first seed")
    ap.add_argument("--scale", action="append", default=[], metavar="KEY=VALUE",
                    help="energy model: ki_scale, epha_steep, ephrin_steep, ki_dose_span or isl2_fraction (repeatable)")
    ap.add_argument("--refine", choices=("none", "baseline", "activity"), default="none",
                    help="activity: broad projection + wave refinement (REFINE); baseline: the broad projection only")
    ap.add_argument("--reverse-weight", type=float, default=None,
                    help="reverse signalling weight w (relative matching only): rank axons by EphA - w ephrin-A")
    ap.add_argument("--out", default="example_out")
    ap.add_argument("--small", action="store_true", help="small sheets for tests")
    ap.add_argument("--cpu", action="store_true", help="accepted for symmetry with the other examples")
    args = ap.parse_args()
    rcfg = {"none": None, "baseline": {"baseline": True}, "activity": {}}[args.refine]
    ecfg = None
    if args.model == "energy":
        ecfg = {} if args.steps_per_target is None else {"steps_per_target": args.steps_per_target}
        if args.sc_outline:
            ecfg["sc_outline"] = True
        if args.elife:
            ecfg["elife"] = str(Path(args.elife).expanduser().resolve())
        if args.reverse_strength is not None:
            ecfg["reverse"] = args.reverse_strength
        for kv in args.scale:
            k, v = kv.split("=")
            if k not in ("ki_scale", "epha_steep", "ephrin_steep", "ki_dose_span", "isl2_fraction"):
                ap.error(f"--scale: unknown key {k!r}")
            ecfg[k] = float(v)
        if args.small:
            ecfg.update(n_ret=20, n_sc=20, steps_per_target=min(ecfg.get("steps_per_target", 300), 300))
        res = run_energy(args.data, range(args.seed_start, args.seed_start + args.seeds), ecfg,
                         phenotypes=tuple(args.phenotypes.split(",")), jobs=args.jobs)
    else:
        res = run(args.data, range(args.seeds), args.competition, args.small, args.reverse_weight, rcfg)
    summ = summary(res)
    for ph, s in summ.items():
        print(ph, json.dumps(s))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "stats.json").write_text(json.dumps(dict(seeds=args.seeds, competition=args.competition, small=args.small,
                                                    reverse_weight=args.reverse_weight, refine=args.refine,
                                                    model=args.model,
                                                    energy_settings=dict(ENERGY, **ecfg) if ecfg is not None else None,
                                                    refine_settings=dict(REFINE) if rcfg is not None else None,
                                                    merge=MERGE, strip=STRIP, summary=summ, results=res), indent=1))
    plot(res, out / "tz.png")
    print("wrote", out / "stats.json", out / "tz.png")


if __name__ == "__main__":
    main()
