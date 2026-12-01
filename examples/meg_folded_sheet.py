"""How much of a folded sheet's MEG signal cancels, and does it depend on the shape of the active region? A sheet of
aligned cells (each a dipole along the local surface normal, as Purkinje cells in the cerebellar cortex) folded into
parallel folds (folia), seen by radial point magnetometers.

Forward-model studies of cerebellar MEG (Samuelsson et al. 2020, Hum Brain Mapp 41:2357; Roos, Hamalainen & Iivanainen 2026, Hum Brain
Mapp 47:e70514) activate uniform patches of the folded surface (10 mm radius, 1 nA·m/mm²). In the cerebellar cortex,
synchronous activity has shapes set by the circuit: a beam of parallel fibres runs along a folium, while a climbing-fibre
microzone is a narrow strip across the folia (Oscarsson 1979; Apps & Hawkes 2009, Nat Rev Neurosci). This example
computes, for each shape, the cancellation index (Ahlfors et al. 2010) and the field per active cell, relative to the
same shape on a flat sheet:
  - "disc": uniform activity in a disc of 10 mm radius;
  - "beam": a band 1 mm wide and 5 mm long along the folds, at 8 positions across one fold (crest, walls, trough):
    which wall a beam lies on decides whether its cells face the sensors, so the range over positions is reported;
  - "strip": a band 1 mm wide and 10 mm long across the folds (a microzone).

Geometry (`GEOMETRY`, illustrative): a sheet z = A sin(2 pi x / wavelength) with folds along y, cells every 0.05 mm
of x and y, unit dipoles along the outward normal; its mean normal is tilted by `tilt_deg` from the radial direction,
since a radial dipole is invisible to MEG in a spherical head; the sheet centre is 60 mm from the head centre and 102
radial sensors are at 115 mm (SQUID-like) or 72 mm (on-scalp). Folding amplitudes from 0 (flat) up; the wavelength and
amplitude of human folia are not single numbers, so they are swept.

Run: python examples/meg_folded_sheet.py [--out results.json]
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from neurogenesis.analysis import extracellular as ex

GEOMETRY = {
    "wavelength_mm": [2.0, 4.0],
    "amplitude_mm": [0.0, 0.5, 1.0, 2.0],
    "spacing_mm": 0.05,
    "extent_mm": 24.0,
    "centre_radius_mm": 60.0,
    "tilt_deg": 45.0,
    "sensor_radius_mm": {"SQUID-like": 115.0, "on-scalp": 72.0},
    "n_sensors": 102,
}
SHAPES = {
    "disc": {"radius_mm": 10.0},
    "beam": {"along": "y", "width_mm": 1.0, "length_mm": 5.0, "positions_per_fold": 8},
    "strip": {"along": "x", "width_mm": 1.0, "length_mm": 10.0},
}


def sheet(wavelength_mm: float, amplitude_mm: float, spacing_mm: float, extent_mm: float):
    """Cell positions (mm, sheet frame) and unit outward normals of z = A sin(2 pi x / wavelength)."""
    g = np.arange(-extent_mm / 2, extent_mm / 2 + 1e-9, spacing_mm)
    x, y = np.meshgrid(g, g, indexing="ij")
    x, y = x.ravel(), y.ravel()
    k = 2 * np.pi / wavelength_mm
    z = amplitude_mm * np.sin(k * x)
    dzdx = amplitude_mm * k * np.cos(k * x)
    n = np.stack([-dzdx, np.zeros_like(x), np.ones_like(x)], 1)
    return np.stack([x, y, z], 1), n / np.linalg.norm(n, axis=1)[:, None]


def shape_mask(name: str, pos_mm, wavelength_mm: float, offset_frac: float = 0.0):
    """Active cells of a shape; `offset_frac` moves it across the folds by that fraction of a wavelength (0: the
    middle of a fold wall, where sin(kx) = 0)."""
    s = SHAPES[name]
    x, y = pos_mm[:, 0], pos_mm[:, 1]
    x0 = offset_frac * wavelength_mm
    if name == "disc":
        return (x - x0) ** 2 + y ** 2 <= s["radius_mm"] ** 2
    if s["along"] == "y":
        return (np.abs(x - x0) <= s["width_mm"] / 2) & (np.abs(y) <= s["length_mm"] / 2)
    return (np.abs(y) <= s["width_mm"] / 2) & (np.abs(x - x0) <= s["length_mm"] / 2)


def to_head(pos_mm, normals):
    """Sheet frame -> head frame (m): the sheet's mean normal (+z) tilted by `tilt_deg` about y, centre on the z axis
    at `centre_radius_mm`."""
    t = np.radians(GEOMETRY["tilt_deg"])
    rot = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
    p = pos_mm @ rot.T * 1e-3
    p[:, 2] += GEOMETRY["centre_radius_mm"] * 1e-3
    return p, normals @ rot.T


def run(spacing_mm: float = None, extent_mm: float = None) -> dict:
    spacing = spacing_mm or GEOMETRY["spacing_mm"]
    extent = extent_mm or GEOMETRY["extent_mm"]
    arrays = {name: ex.cap_sensors(GEOMETRY["n_sensors"], r * 1e-3, max_polar_deg=80)
              for name, r in GEOMETRY["sensor_radius_mm"].items()}
    flat = {}
    out = {"geometry": GEOMETRY, "shapes": SHAPES, "spacing_mm": spacing, "extent_mm": extent, "results": []}
    for wl in GEOMETRY["wavelength_mm"]:
        for amp in GEOMETRY["amplitude_mm"]:
            pos_mm, nrm = sheet(wl, amp, spacing, extent)
            pos, ori = to_head(pos_mm, nrm)
            for shape in SHAPES:
                offsets = (np.arange(SHAPES[shape]["positions_per_fold"]) / SHAPES[shape]["positions_per_fold"]
                           if "positions_per_fold" in SHAPES[shape] else [0.0])
                for off in offsets:
                    m = shape_mask(shape, pos_mm, wl, float(off))
                    for arr_name, (sp, so) in arrays.items():
                        lf = ex.sphere_lead_field(pos[m], ori[m], sp, so)      # unit dipole per active cell
                        a = np.ones(int(m.sum()))
                        per_cell = float(np.linalg.norm(lf @ a)) / len(a)
                        key = (shape, arr_name, wl, float(off))
                        if amp == 0.0:
                            flat[key] = per_cell
                        out["results"].append({
                            "wavelength_mm": wl, "amplitude_mm": amp, "shape": shape, "offset_frac": float(off),
                            "sensors": arr_name, "active_cells": int(len(a)),
                            "cancellation_index": ex.cancellation_index(lf, a),
                            "net_field_per_cell_fT": per_cell * 1e15 * 1e-12,  # for 1 pA·m per cell
                            "relative_to_flat": per_cell / flat[key],
                        })
    out["summary"] = summarise(out["results"])
    return out


def summarise(results):
    """Per wavelength, amplitude, shape and sensor array: mean, min and max over positions of the cancellation index
    and of the field per cell relative to the flat sheet."""
    groups = {}
    for r in results:
        groups.setdefault((r["wavelength_mm"], r["amplitude_mm"], r["shape"], r["sensors"]), []).append(r)
    out = []
    for (wl, amp, shape, arr), rs in groups.items():
        c = np.array([r["cancellation_index"] for r in rs])
        f = np.array([r["relative_to_flat"] for r in rs])
        out.append({"wavelength_mm": wl, "amplitude_mm": amp, "shape": shape, "sensors": arr, "positions": len(rs),
                    "cancellation_index": [float(c.mean()), float(c.min()), float(c.max())],
                    "relative_to_flat": [float(f.mean()), float(f.min()), float(f.max())]})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--spacing-mm", type=float, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    res = run(args.spacing_mm)
    print("wavelength amplitude shape  sensors     cancellation mean [min, max]   field per cell vs flat sheet")
    for r in res["summary"]:
        c, f = r["cancellation_index"], r["relative_to_flat"]
        print(f"{r['wavelength_mm']:6.1f} mm {r['amplitude_mm']:5.1f} mm  {r['shape']:6s} {r['sensors']:10s} "
              f"{c[0]:.2f} [{c[1]:.2f}, {c[2]:.2f}]          {f[0]:.2f} [{f[1]:.2f}, {f[2]:.2f}]")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
    return res


if __name__ == "__main__":
    main()
