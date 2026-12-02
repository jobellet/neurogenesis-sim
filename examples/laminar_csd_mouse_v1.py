"""What would laminar MEG see of the first cortical input? Laminar recordings of mouse V1, no model.

For any neuron, the dipole along the cortical column and the centre of its intracellular current follow exactly from
the transmembrane currents (`neurogenesis.analysis.extracellular.csd_current_centre`; tested on random trees). MEG sees
only the dipole. A laminar current source density (CSD) that spans the whole cortical depth therefore says, sample by
sample, what part of a cortical response MEG can see and which depth laminar MEG would report.

Data: Allen Brain Observatory Visual Coding Neuropixels (Siegle et al. 2021, Nature 592:86; DANDI 000021, CC BY 4.0),
full-field flashes (150 per session, black and white pooled). For each session, the probe with the most channels in
primary visual cortex (VISp); its local field potential (LFP, 1250 Hz, one channel every 40 µm) is read over HTTP range
requests around the flashes only. Cortical layers of each channel from its atlas position (Allen Common Coordinate
Framework v3, 25 µm annotation; channel coordinates from the Allen ecephys cache, whose `channels.csv` has all three
axes). Data are fetched, never stored in the repository (manifest `examples/datasets/allen-visual-coding-neuropixels.json`).

Analysis, fixed before running all sessions:
- flash-locked average LFP (-100 to 250 ms), baseline (-100-0 ms) removed; standard CSD (second spatial difference,
  sigma 0.3 S/m) after 3-point Hamming smoothing (`SMOOTHING`; robustness: none and 5 points);
- first input: the first time after 20 ms at which the most negative cortical CSD exceeds `ONSET_SD` baseline standard
  deviations (robustness: 8), with its layer; measured 5 ms later;
- dipole p = sum s z and quadrupole q = sum s z² about the middle of the cortex, each as a z-score against its baseline;
  first visible dipole: |p| above 5 baseline SD for 3 ms;
- at the dipole's peak (0-200 ms): the layer of the current centre (the depth laminar MEG reports) and of the
  strongest sink.

Run:  python examples/laminar_csd_mouse_v1.py --cache <dir> --out results.json [--figure fig.png]
"""
from __future__ import annotations

import argparse
import csv
import json
import urllib.request
from pathlib import Path

import numpy as np

from neurogenesis.analysis import extracellular as ex

DANDISET = "000021"
API = "https://api.dandiarchive.org/api"
ALLEN_CACHE = "https://allen-brain-observatory.s3.us-west-2.amazonaws.com/visual-coding-neuropixels/ecephys-cache"
CCF_ANNOTATION = ("https://download.alleninstitute.org/informatics-archive/current-release/mouse_ccf/annotation/"
                  "ccf_2017/annotation_25.nrrd")
LAYER_IDS = {593: "1", 821: "2/3", 721: "4", 778: "5", 33: "6a", 305: "6b"}   # VISp layers in the CCF ontology
CORTEX = list(LAYER_IDS.values())
PRE, POST = 0.1, 0.25
MARGIN_CH = 4
MIN_VISP_CHANNELS = 15
SMOOTHING = "hamming3"
ONSET_SD = 5.0
DIPOLE_SD, DIPOLE_MS = 5.0, 3.0
GRID = [("hamming3", 5.0), ("none", 5.0), ("hamming5", 5.0), ("hamming3", 8.0)]


class HttpRangeFile:
    """Read-only file object over HTTP range requests (for h5py), with a block cache. Signed links allow GET only, so
    the size comes from a one-byte ranged GET."""

    def __init__(self, url, block=1 << 20):
        self.block, self.pos, self.cache = block, 0, {}
        with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"}), timeout=60) as r:
            self.url = r.url
            self.size = int(r.headers["Content-Range"].split("/")[-1])

    def _get(self, b):
        if b not in self.cache:
            lo, hi = b * self.block, min(self.size, (b + 1) * self.block) - 1
            req = urllib.request.Request(self.url, headers={"Range": f"bytes={lo}-{hi}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                self.cache[b] = r.read()
        return self.cache[b]

    def read(self, n=-1):
        n = self.size - self.pos if n < 0 else max(0, min(n, self.size - self.pos))
        out = bytearray()
        while len(out) < n:
            b, off = divmod(self.pos + len(out), self.block)
            out += self._get(b)[off: off + n - len(out)]
        self.pos += n
        return bytes(out)

    def readinto(self, buf):
        data = self.read(len(buf))
        buf[: len(data)] = data
        return len(data)

    def seek(self, pos, whence=0):
        self.pos = pos if whence == 0 else (self.pos + pos if whence == 1 else self.size + pos)
        return self.pos

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def readable(self):
        return True


def _download(url, path):
    if not path.exists():
        with urllib.request.urlopen(url, timeout=600) as r:
            path.write_bytes(r.read())
    return path


def _assets():
    out, url = [], f"{API}/dandisets/{DANDISET}/versions/draft/assets/?page_size=200"
    while url:
        with urllib.request.urlopen(url, timeout=120) as r:
            page = json.loads(r.read())
        out += page["results"]
        url = page.get("next")
    return out


def _open(asset):
    import h5py
    return h5py.File(HttpRangeFile(f"{API}/assets/{asset['asset_id']}/download/"), "r")


def session_erp(main, probe, channels, annotation):
    """Flash-locked average LFP of the VISp channels (± `MARGIN_CH`), their vertical positions (µm) and layers."""
    fl = _open(main)["intervals/flashes_presentations/start_time"][:]
    f = _open(probe)
    ids = f["general/extracellular_ephys/electrodes/id"][:]
    acq = f["acquisition"]
    grp = acq[list(acq.keys())[0]]
    d = grp[list(grp.keys())[0]]
    rows = d["electrodes"][:]
    lfp_ids = ids[rows]
    loc = np.array([channels.get(int(i), {}).get("ecephys_structure_acronym", "") for i in lfp_ids])
    visp = np.flatnonzero(loc == "VISp")
    if len(visp) < MIN_VISP_CHANNELS or any(int(i) not in channels for i in lfp_ids[visp]):
        return None
    cols = np.arange(max(visp.min() - MARGIN_CH, 0), min(visp.max() + MARGIN_CH, len(lfp_ids) - 1) + 1)
    t_all = d["timestamps"][:]
    i0 = max(np.searchsorted(t_all, fl.min() - PRE) - 5, 0)
    i1 = np.searchsorted(t_all, fl.max() + POST) + 5
    fs = 1.0 / np.median(np.diff(t_all[i0:i0 + 1000]))
    block = np.stack([d["data"][i0:i1, c] for c in cols], 1).astype(np.float64)
    tt = t_all[i0:i1]
    n_pre, n_post = int(round(PRE * fs)), int(round(POST * fs))
    ep = [block[k - n_pre:k + n_post] for k in np.searchsorted(tt, fl) if k - n_pre >= 0 and k + n_post <= len(tt)]
    erp = np.mean(ep, 0)
    erp -= erp[:n_pre].mean(0)
    vpos, layers = [], []
    for c in cols:
        r = channels.get(int(lfp_ids[c]))
        vpos.append(float(r["probe_vertical_position"]) if r else np.nan)
        lay = None
        if r and r["ecephys_structure_acronym"] == "VISp":
            ijk = np.array([float(r["anterior_posterior_ccf_coordinate"]), float(r["dorsal_ventral_ccf_coordinate"]),
                            float(r["left_right_ccf_coordinate"])]) / 25.0
            ijk = np.clip(ijk.astype(int), 0, np.array(annotation.shape) - 1)
            lay = LAYER_IDS.get(int(annotation[tuple(ijk)]))
        layers.append(str(lay))
    return dict(erp=erp, t=np.arange(-n_pre, n_post) / fs, vpos=np.array(vpos), layers=np.array(layers), n=len(ep))


def fetch(cache):
    """Average flash responses of every session into `cache` (one .npz per session)."""
    from neurogenesis.data.atlas import read_volume
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    channels = {}
    with open(_download(f"{ALLEN_CACHE}/channels.csv", cache / "channels.csv")) as fh:
        for r in csv.DictReader(fh):
            channels[int(r["id"])] = r
    annotation = read_volume(str(_download(CCF_ANNOTATION, cache / "annotation_25.nrrd")))[0]
    count = {}
    for r in channels.values():
        if r["ecephys_structure_acronym"] == "VISp":
            count[int(r["ecephys_probe_id"])] = count.get(int(r["ecephys_probe_id"]), 0) + 1
    sessions = {}
    for a in _assets():
        p = a["path"]
        if "_probe-" in p:
            sessions.setdefault(p.split("_ses-")[1].split("_")[0], {}).setdefault("probes", []).append(a)
        elif p.endswith(".nwb"):
            sessions.setdefault(p.split("_ses-")[1].split(".")[0], {})["main"] = a
    for ses, v in sorted(sessions.items()):
        out = cache / f"session-{ses}.npz"
        if out.exists() or "main" not in v or "probes" not in v:
            continue
        probe = max(v["probes"], key=lambda a: count.get(int(a["path"].split("_probe-")[1].split("_")[0]), 0))
        try:
            r = session_erp(v["main"], probe, channels, annotation)
        except (OSError, ValueError, KeyError) as e:          # unreadable or incomplete session: skipped, reported
            print(f"session {ses}: skipped ({type(e).__name__})")
            continue
        if r is None:
            np.savez(out, empty=True)
        else:
            np.savez(out, **r)


def csd(erp, vpos, smoothing=SMOOTHING):
    """Standard CSD (A/m³, sinks negative) of an LFP (T, C) at vertical positions vpos (µm), superficial first; returns
    (csd (T, C - 2), positions of the inner channels, their indices into the input)."""
    order = np.argsort(-vpos)
    v, e = vpos[order], erp[:, order]
    k = {"none": np.array([1.0]), "hamming3": np.array([0.23, 0.54, 0.23]),
         "hamming5": np.hamming(7)[1:-1] / np.hamming(7)[1:-1].sum()}[smoothing]
    if len(k) > 1:
        pad = len(k) // 2
        e = np.stack([np.convolve(r, k, "valid") for r in np.pad(e, ((0, 0), (pad, pad)), mode="edge")])
    h = np.median(np.abs(np.diff(v))) * 1e-6
    return -0.3 * (e[:, 2:] - 2 * e[:, 1:-1] + e[:, :-2]) / h ** 2, v[1:-1], order[1:-1]


def measure(erp, t, vpos, layers, smoothing=SMOOTHING, onset_sd=ONSET_SD):
    """The pre-specified measures of one session (None when no onset or too few cortical channels)."""
    c, v, idx = csd(erp, vpos, smoothing)
    lay = layers[idx]
    z = (v.max() - v) * 1e-6
    cort = np.isin(lay, CORTEX)
    if cort.sum() < 10:
        return None
    dt = float(np.median(np.diff(t)))
    base = t < 0
    sd = c[base][:, cort].std()
    k = np.flatnonzero((t > 0.02) & (t < 0.15) & (c[:, cort].min(1) < -onset_sd * sd))
    if not len(k):
        return None
    first = int(k[0])
    on = min(first + int(round(0.005 / dt)), len(t) - 1)
    zc = z - z[cort].mean()
    p, q = (c * zc).sum(1), (c * zc ** 2).sum(1)
    zp, zq = np.abs(p) / p[base].std(), np.abs(q) / q[base].std()
    run = max(1, int(round(DIPOLE_MS * 1e-3 / dt)))
    visible = [i for i in range(len(t) - run) if t[i] > 0.02 and (zp[i:i + run] > DIPOLE_SD).all()]
    w = (t > 0) & (t < 0.2)
    ip = int(np.flatnonzero(w)[np.argmax(np.abs(p[w]))])
    r = ex.csd_current_centre(c[ip], z)
    cen = float(r["centre"][0])
    inside = np.isfinite(cen) and z[cort].min() - 20e-6 <= cen <= z[cort].max() + 20e-6
    sink_on = int(np.flatnonzero(cort)[np.argmin(c[on][cort])])
    sink_pk = int(np.flatnonzero(cort)[np.argmin(c[ip][cort])])
    return dict(first_sink_ms=float(t[first] * 1e3), first_sink_layer=str(lay[sink_on]),
                onset_dipole_z=float(zp[on]), onset_quadrupole_z=float(zq[on]),
                visible_dipole_ms=float(t[visible[0]] * 1e3) if visible else float("nan"),
                peak_ms=float(t[ip] * 1e3), peak_dipole_z=float(zp[ip]),
                peak_centre_layer=str(lay[np.argmin(np.abs(z - cen))]) if inside else "outside",
                peak_sink_layer=str(lay[sink_pk]), peak_coherence=float(r["coherence"][0]),
                balance=float(np.nanmedian(ex.csd_current_centre(c[w], z)["balance"])))


def summarise(rows):
    if not rows:
        return {}
    a = lambda k: np.array([r[k] for r in rows], float)
    delay = a("visible_dipole_ms") - a("first_sink_ms")
    lay = lambda k: {x: sum(r[k] == x for r in rows) for x in sorted({r[k] for r in rows})}
    return dict(sessions=len(rows), first_sink_ms=float(np.median(a("first_sink_ms"))), first_sink_layer=lay("first_sink_layer"),
                onset_dipole_z=float(np.median(a("onset_dipole_z"))), onset_dipole_significant=float(np.mean(a("onset_dipole_z") > 3)),
                onset_quadrupole_z=float(np.median(a("onset_quadrupole_z"))),
                onset_quadrupole_significant=float(np.mean(a("onset_quadrupole_z") > 3)),
                delay_ms=[float(np.nanpercentile(delay, q)) for q in (25, 50, 75)], dipole_first=float(np.mean(delay <= 0)),
                peak_ms=float(np.median(a("peak_ms"))), peak_centre_layer=lay("peak_centre_layer"),
                peak_sink_layer=lay("peak_sink_layer"),
                peak_same_layer=float(np.mean([r["peak_centre_layer"] == r["peak_sink_layer"] for r in rows])),
                balance=float(np.median(a("balance"))))


def run(cache):
    out = {"grid": {}}
    files = sorted(Path(cache).glob("session-*.npz"))
    for smoothing, onset_sd in GRID:
        rows = []
        for f in files:
            d = np.load(f)
            if "empty" in d:
                continue
            m = measure(d["erp"], d["t"], d["vpos"], d["layers"], smoothing, onset_sd)
            if m:
                rows.append(dict(m, session=f.stem.split("-")[1]))
        out["grid"][f"{smoothing}, {onset_sd:g} SD"] = dict(summary=summarise(rows), sessions=rows)
    return out


def figure(cache, res, path):
    """(a) the CSD averaged over sessions on a normalised cortical depth, (b) dipole and quadrupole z-scores over time,
    (c) delay from the first sink to a visible dipole."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    grid = np.linspace(0, 1, 60)
    maps, zps, zqs, t = [], [], [], None
    for f in sorted(Path(cache).glob("session-*.npz")):
        d = np.load(f)
        if "empty" in d:
            continue
        c, v, idx = csd(d["erp"], d["vpos"])
        lay = d["layers"][idx]
        cort = np.isin(lay, CORTEX)
        if cort.sum() < 10:
            continue
        z = (v.max() - v)
        zz = (z[cort] - z[cort].min()) / (z[cort].max() - z[cort].min())
        m = np.stack([np.interp(grid, zz, row[cort]) for row in c])
        maps.append(m / np.abs(m).max())
        zc = (z - z[cort].mean()) * 1e-6
        p, q = (c * zc).sum(1), (c * zc ** 2).sum(1)
        b = d["t"] < 0
        zps.append(np.abs(p) / p[b].std())
        zqs.append(np.abs(q) / q[b].std())
        t = d["t"]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    mm = np.mean(maps, 0)
    lim = np.abs(mm).max()
    ax[0].imshow(mm.T, aspect="auto", cmap="RdBu", vmin=-lim, vmax=lim, extent=[t[0] * 1e3, t[-1] * 1e3, 1, 0])
    ax[0].set(xlim=(-20, 200), xlabel="ms after flash", ylabel="cortical depth (pia 0, white matter 1)",
              title="CSD, mean over sessions (red: sinks)")
    ax[1].plot(t * 1e3, np.median(zqs, 0), color="#dd8452", label="quadrupole (MEG-blind)")
    ax[1].plot(t * 1e3, np.median(zps, 0), color="#4c72b0", label="dipole (what MEG sees)")
    ax[1].axhline(DIPOLE_SD, color="0.6", ls="--", lw=0.8)
    ax[1].set(xlim=(-20, 200), xlabel="ms after flash", ylabel="z-score vs baseline (median over sessions)",
              title="The first input has no dipole")
    ax[1].legend(fontsize=8)
    s = res["grid"][f"{SMOOTHING}, {ONSET_SD:g} SD"]["sessions"]
    dly = [r["visible_dipole_ms"] - r["first_sink_ms"] for r in s if np.isfinite(r["visible_dipole_ms"])]
    ax[2].hist(dly, bins=np.arange(-10, 80, 5), color="#4c72b0")
    ax[2].set(xlabel="ms from the first sink to a visible dipole", ylabel="sessions", title="MEG sees the response later")
    fig.savefig(path, dpi=130)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", required=True, help="directory for the averaged responses and atlas files")
    ap.add_argument("--no-fetch", action="store_true", help="use the cache only")
    ap.add_argument("--out", default=None)
    ap.add_argument("--figure", default=None)
    args = ap.parse_args(argv)
    if not args.no_fetch:
        fetch(args.cache)
    res = run(args.cache)
    for name, g in res["grid"].items():
        print(name, json.dumps(g["summary"]))
    if args.out:
        Path(args.out).write_text(json.dumps(res))
    if args.figure:
        figure(args.cache, res, args.figure)
    return res


if __name__ == "__main__":
    main()
