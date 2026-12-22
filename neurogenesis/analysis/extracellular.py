"""Extracellular signals of synaptic currents: current dipoles and the MEG field (NumPy).

MEG measures the magnetic field of the primary (intracellular) currents of many aligned neurons. Here a synaptic
current enters a cell at a known distance along its dendrite and flows back out through the membrane, mostly near the
soma; the intracellular current in between is a current dipole along the cell axis. Cells whose dendrites are
symmetric around the soma (closed fields, Lorente de Nó 1947) have no net dipole: give their synapses zero moments.

- `cable_dipole`: current-dipole moment (m0) and its first moment along the axis (m1) for a unit current injected at a
  distance x along a passive dendrite attached to a soma (ball-and-stick, Rall 1959, Exp Neurol), steady state or at
  one frequency (complex). m0 = -(x - centre of the return current); m1 / m0 is the centre of the primary current.
- `synaptic_dipoles`: per-cell dipole moment and first moment over time from presynaptic spikes, synapse weights,
  delays and the per-synapse (m0, m1) above, with exponential synaptic currents (current-based: reversal potentials and
  active dendritic currents are ignored).
- `sphere_lead_field`, `sphere_meg`: magnetic field of current dipoles in a spherically symmetric conductor (Sarvas 1987,
  Phys Med Biol 32:11): sensors outside the sphere, any position and orientation. A radial dipole gives no field; the
  volume currents do not change the radial field component. `sphere_meg` uses the first moment to place each cell's
  dipole at the centre of its primary current (first-order Taylor expansion of the lead field along the cell axis).
- `sphere_eeg_lead_field`: potential of current dipoles on the scalp of a head of concentric shells (EEG; Legendre
  series, four-sphere model by default). Radial dipoles, silent in MEG, give the largest potentials.
- `cancellation_index`: the norm of the summed field over the sum of the norms of each source's field, for
  simultaneous sources (Ahlfors et al. 2010, Hum Brain Mapp 31:140): 1 when all sources add, 0 when they cancel.
- `cap_sensors`: point magnetometers spread evenly on a spherical cap, radial or triaxial.
- `cable_currents`: per segment primary dipoles (MEG sources) and per node transmembrane currents (LFP sources) of a
  ball-and-stick neuron with optional basal dendrite; `point_source_potential` and `standard_csd`: laminar LFP and
  CSD from the same currents.
- `tree_currents`: the same from a reconstructed or grown tree; `arbor_dipoles`, `arbor_synaptic_dipoles`: dipole vector of
  each cell of an `ArborStore` per synapse site, and over time from spikes and the grown synapses.
- `mne_lead_field`: the MEG field in a realistic head (BEM) through MNE-Python (optional extra `meg`).
- `depth_log_evidence`: compare candidate depth surfaces by the log evidence of a single-patch Gaussian model.

Units: SI. Lengths in metres, currents in amperes (or weight units times `current_per_weight`), dipole moments in
A·m, first moments in A·m², fields in tesla, one tick = 1 ms. Cost: `synaptic_dipoles` O(spikes x out-degree + N T)
time and N T memory; `sphere_lead_field` O(S N) for S sensors and N dipoles; nothing dense in N x N.
"""
from __future__ import annotations

import numpy as np

MU0_4PI = 1e-7          # mu_0 / (4 pi), T·m/A
_BLOCK = 1 << 20        # events or lead-field columns per block (bounds memory)


def _cable(length_m, lam_m, soma_ratio, n_seg, freq_hz, tau_m_ms, basal_length_m, basal_lam_m, basal_axial):
    """Passive ball-and-stick(s) solved for a unit injection at every node. Node 0 is the soma; apical nodes follow at
    distances k h along +axis, then basal nodes at electrical distances k h_b, placed at -k h_b * basal_axial on the
    axis. Both cables have the same axial resistance per length (1); lam sets each cable's membrane leak. Returns
    node_z (n,), seg_z (n - 1,), seg_dz (n - 1,) axis length of each segment (away from the soma), node currents
    (n, n) and segment axial currents (n - 1, n) for unit injection at each node (column), the latter positive away
    from the soma."""
    if length_m <= 0 or lam_m <= 0:
        raise ValueError("length_m and lam_m must be positive")
    na = int(n_seg)
    ha = length_m / na
    nb = 0
    if basal_length_m and basal_length_m > 0:
        nb = max(1, int(round(n_seg * basal_length_m / length_m)))
        hb = basal_length_m / nb
        lam_b = basal_lam_m or lam_m
    jw = 1j * 2 * np.pi * freq_hz * tau_m_ms * 1e-3 if freq_hz else 0.0
    n = 1 + na + nb
    parent = np.concatenate([[-1], np.arange(na), [0] if nb else [], na + np.arange(1, nb)]).astype(int)
    node_z = np.concatenate([np.arange(na + 1) * ha, -np.arange(1, nb + 1) * hb * basal_axial if nb else []])
    seg_len = np.concatenate([np.full(na, ha), np.full(nb, hb) if nb else []])
    g_m = np.concatenate([np.full(na, 1.0 / lam_m ** 2), np.full(nb, 1.0 / lam_b ** 2) if nb else []])
    child = np.arange(1, n)
    par = parent[1:]
    y = np.zeros(n, complex)
    np.add.at(y, child, 0.5 * g_m * seg_len)
    np.add.at(y, par, 0.5 * g_m * seg_len)
    y[0] += soma_ratio / lam_m
    y *= 1 + jw
    g = 1.0 / seg_len
    a = np.zeros((n, n), complex)
    np.add.at(a, (child, child), g)
    np.add.at(a, (par, par), g)
    np.add.at(a, (child, par), -g)
    np.add.at(a, (par, child), -g)
    a[np.arange(n), np.arange(n)] += y
    v = np.linalg.solve(a, np.eye(n))
    i_m = y[:, None] * v                                   # outward membrane currents per unit injection
    i_ax = g[:, None] * (v[par] - v[child])                # axial current from parent to child
    seg_z = 0.5 * (node_z[par] + node_z[child])
    seg_dz = node_z[child] - node_z[par]
    if not freq_hz:
        i_m, i_ax = i_m.real, i_ax.real
    return node_z, seg_z, seg_dz, i_m, i_ax, (na, nb, ha, hb if nb else 0.0)


def _injection_weights(x, geom):
    """(len(x), n_nodes) weights spreading each injection over its two neighbouring nodes (x >= 0 apical distance,
    x < 0 basal distance)."""
    na, nb, ha, hb = geom
    n = 1 + na + nb
    w = np.zeros((len(x), n))
    for i, xi in enumerate(x):
        if xi >= 0:
            k = min(int(xi / ha), na - 1)
            f = xi / ha - k
            w[i, k] += 1 - f
            w[i, k + 1] += f
        else:
            d = -xi / hb
            k = min(int(d), nb - 1)
            f = d - k
            lo = 0 if k == 0 else na + k
            w[i, lo] += 1 - f
            w[i, na + k + 1] += f
    return w


def cable_currents(x_m, length_m: float, lam_m: float, soma_ratio: float = 1.0, n_seg: int = 64, freq_hz: float = 0.0,
                   tau_m_ms: float = 20.0, basal_length_m: float = 0.0, basal_lam_m: float = None,
                   basal_axial: float = 1.0) -> dict:
    """Currents of a passive neuron for a unit inward current (1 A) injected at `x_m` (array, m): x >= 0 is the
    distance along the apical dendrite (`length_m`, space constant `lam_m`, sealed end), x < 0 the distance along an
    optional basal dendrite (`basal_length_m`, `basal_lam_m`, default `lam_m`) that leaves the soma the opposite way;
    `basal_axial` in [0, 1] is the mean projection of basal dendrites on the cell axis (they radiate; 0 = closed).
    The soma's input conductance is `soma_ratio` times that of a semi-infinite apical dendrite (1 / (r_a lam)); a
    cable is cut into `n_seg` segments (basal in proportion); injections between nodes are split linearly. At
    `freq_hz` > 0 the membrane admittance is g (1 + i 2 pi f tau_m) and the results are complex.

    Returns dict with, along the cell axis (soma at 0, + towards the apical tip):

    - node_z (n,) and node_currents (len(x), n): transmembrane currents, outward positive, the synaptic inward current
      included, summing to 0: point sources for extracellular potentials (`point_source_potential`);
    - seg_z (n - 1,) and seg_moment (len(x), n - 1): primary current dipole of each segment along the axis (A·m per A):
      sources for the magnetic field. Their sum is `cable_dipole`'s m0."""
    x = np.asarray(x_m, np.float64).ravel()
    lo, eps = -(basal_length_m or 0.0), 1e-9 * length_m
    if np.any((x > length_m + eps) | (x < lo - eps)):
        raise ValueError("x_m must lie in [-basal_length_m, length_m]")
    x = np.clip(x, lo, length_m)
    node_z, seg_z, seg_dz, i_m, i_ax, geom = _cable(length_m, lam_m, soma_ratio, n_seg, freq_hz, tau_m_ms,
                                                    basal_length_m, basal_lam_m, basal_axial)
    w = _injection_weights(x, geom)
    node = w @ i_m.T - w
    seg = (w @ i_ax.T) * seg_dz
    return dict(node_z=node_z, node_currents=node, seg_z=seg_z, seg_moment=seg)


def cable_dipole(x_m, length_m: float, lam_m: float, soma_ratio: float = 1.0, n_seg: int = 64,
                 freq_hz: float = 0.0, tau_m_ms: float = 20.0, basal_length_m: float = 0.0, basal_lam_m: float = None,
                 basal_axial: float = 1.0):
    """Dipole of a unit current (1 A, inward) injected at `x_m` (array, m) of a passive ball-and-stick neuron (Rall
    1959, Exp Neurol): an apical dendrite of `length_m` with space constant `lam_m`, an optional basal dendrite
    (x < 0; see `cable_currents` for every argument) and a soma whose input conductance is `soma_ratio` times that of a
    semi-infinite dendrite. At `freq_hz` > 0 the results are complex (amplitude and phase relative to the current).

    Returns (m0, m1), arrays shaped like x: m0 (m) is the dipole moment per ampere along the cell axis (soma -> apical
    tip); an inward current at x > 0 flows back to the soma, so m0 < 0. m1 (m²) is its first moment about the soma;
    m1 / m0 is the centre of the primary current. In the limit of a large soma and lam >> length, m0 = -x and
    m1 = -x² / 2."""
    x = np.asarray(x_m, np.float64)
    c = cable_currents(x.ravel(), length_m, lam_m, soma_ratio, n_seg, freq_hz, tau_m_ms, basal_length_m, basal_lam_m,
                       basal_axial)
    m0 = c["seg_moment"].sum(1).reshape(x.shape)
    m1 = (c["seg_moment"] * c["seg_z"]).sum(1).reshape(x.shape)
    return m0, m1


def synaptic_dipoles(spike_times, spike_cells, pre, post, weight, delay, m0, m1, n_cells: int, ticks: int,
                     tau_ms=5.0, current_per_weight: float = 1.0, latency: int = 1):
    """Dipole moment and first moment of each cell over time, from presynaptic spikes.

    A spike of cell `pre[s]` at tick t starts a current `current_per_weight * weight[s]` in cell `post[s]` at tick
    t + delay[s] + `latency` (1 matches the `lif_int` kernels), decaying with `tau_ms` (scalar or per synapse; one
    tick = 1 ms). Positive weights are inward (excitatory) currents. Each synapse adds current x m0[s] to the cell's
    moment and current x m1[s] to its first moment (from `cable_dipole`, or 0 for synapses on closed-field cells).

    spike_times, spike_cells: (K,) ticks and cell indices of spikes. Returns dict(moment (T, N) A·m, first_moment
    (T, N) A·m², both float32, along each cell's axis). Cost: O(K x out-degree + N T) time, N T memory."""
    pre, post = np.asarray(pre, np.int64), np.asarray(post, np.int64)
    w = np.asarray(weight, np.float64) * current_per_weight
    d = np.asarray(delay, np.int64) + int(latency)
    m0, m1 = np.asarray(m0, np.float64), np.asarray(m1, np.float64)
    st, sc = np.asarray(spike_times, np.int64), np.asarray(spike_cells, np.int64)
    T, N, E = int(ticks), int(n_cells), len(pre)
    if not (len(post) == len(w) == len(d) == E and m0.shape == (E,) and m1.shape == (E,)):
        raise ValueError("pre, post, weight, delay, m0 and m1 need one entry per synapse")
    tau = np.broadcast_to(np.asarray(tau_ms, np.float64), (E,))
    out0 = np.zeros((T, N), np.float32)
    out1 = np.zeros((T, N), np.float32)
    if E == 0 or len(st) == 0 or T == 0:
        return dict(moment=out0, first_moment=out1)
    if pre.min() < 0 or pre.max() >= N or post.min() < 0 or post.max() >= N:
        raise ValueError("pre and post must index cells in [0, n_cells)")
    order = np.argsort(pre, kind="stable")
    keep = (sc >= 0) & (sc < N) & (st >= 0) & (st < T)
    st, sc = st[keep], sc[keep]
    for tv in np.unique(tau):
        group = order[tau[order] == tv]                  # synapses of this time constant, sorted by pre
        g_start = np.searchsorted(pre[group], np.arange(N + 1))
        deg = g_start[sc + 1] - g_start[sc]              # synapses reached by each spike
        cum = np.cumsum(deg)
        if len(cum) == 0 or cum[-1] == 0:
            continue
        cuts = np.unique(np.concatenate([[0], np.searchsorted(cum, np.arange(_BLOCK, cum[-1], _BLOCK), "right"),
                                         [len(st)]]))
        acc0 = np.zeros(T * N)
        acc1 = np.zeros(T * N)
        for lo, hi in zip(cuts[:-1], cuts[1:]):         # blocks of about _BLOCK synaptic events
            bt, bc, bd = st[lo:hi], sc[lo:hi], deg[lo:hi]
            tot = int(bd.sum())
            if tot == 0:
                continue
            syn = group[np.repeat(g_start[bc] - np.cumsum(bd) + bd, bd) + np.arange(tot)]
            t_arr = np.repeat(bt, bd) + d[syn]
            ok = t_arr < T
            syn, flat = syn[ok], t_arr[ok] * N + post[syn[ok]]
            acc0 += np.bincount(flat, w[syn] * m0[syn], minlength=T * N)
            acc1 += np.bincount(flat, w[syn] * m1[syn], minlength=T * N)
        a0, a1 = acc0.reshape(T, N), acc1.reshape(T, N)
        k = np.exp(-1.0 / tv) if tv > 0 else 0.0         # exponential current, one tick = 1 ms
        for t in range(1, T):
            a0[t] += k * a0[t - 1]
            a1[t] += k * a1[t - 1]
        out0 += a0.astype(np.float32)
        out1 += a1.astype(np.float32)
    return dict(moment=out0, first_moment=out1)


def sphere_lead_field(positions_m, orientations, sensor_positions_m, sensor_orientations, center_m=(0.0, 0.0, 0.0)):
    """(S, N) field (T) measured by each sensor for a 1 A·m dipole at each position along its orientation, in a
    spherically symmetric conductor centred at `center_m` (Sarvas 1987): B = mu0 / (4 pi F²) (F q x r0 - (q x r0 . r)
    grad F). Sensors are point magnetometers outside the sphere (unit `sensor_orientations`, S x 3); dipoles must be
    inside it. Orientations need not be unit vectors (they scale the moment). Cost O(S N), memory S x min(N, block)."""
    c = np.asarray(center_m, np.float64)
    r0s = np.asarray(positions_m, np.float64).reshape(-1, 3) - c
    qs = np.asarray(orientations, np.float64).reshape(-1, 3)
    rs = np.asarray(sensor_positions_m, np.float64).reshape(-1, 3) - c
    ns = np.asarray(sensor_orientations, np.float64).reshape(-1, 3)
    if len(r0s) != len(qs) or len(rs) != len(ns):
        raise ValueError("one orientation per dipole and per sensor")
    if len(r0s) and len(rs) and np.linalg.norm(r0s, axis=1).max() >= np.linalg.norm(rs, axis=1).min():
        raise ValueError("dipoles must be closer to the centre than every sensor")
    S, N = len(rs), len(r0s)
    out = np.zeros((S, N))
    step = max(1, _BLOCK // max(1, S))
    r = rs[:, None, :]
    rn = np.linalg.norm(rs, axis=1)[:, None]
    for b in range(0, N, step):
        r0, q = r0s[b:b + step][None], qs[b:b + step][None]
        a = r - r0
        an = np.linalg.norm(a, axis=2)
        adr = (a * r).sum(2)
        f = an * (rn * an + rn ** 2 - (r0 * r).sum(2))
        gf = ((an ** 2 / rn + adr / an + 2 * an + 2 * rn)[..., None] * r
              - (an + 2 * rn + adr / an)[..., None] * r0)
        qxr0 = np.cross(q, r0)
        bvec = MU0_4PI / f[..., None] ** 2 * (f[..., None] * qxr0 - (qxr0 * r).sum(2)[..., None] * gf)
        out[:, b:b + step] = (bvec * ns[:, None, :]).sum(2)
    return out


def _shell_factors(n, radii, sigma):
    """Surface potential per order n of a source in the innermost of concentric shells, relative to its field in an
    infinite medium (sphere of radius 1). From the outside in, X is the ratio of the growing to the decaying solution at
    each interface; only ratios of radii to the power 2n + 1 appear, so high orders do not overflow."""
    x = (n + 1) / n                                                   # no current leaves the outer surface
    f = (2 * n + 1) / n
    for j in range(len(radii) - 2, -1, -1):
        x = x * (radii[j] / radii[j + 1]) ** (2 * n + 1)
        s = sigma[j + 1] / sigma[j]
        b = (n * (x + 1) - s * (n * x - (n + 1))) / (2 * n + 1)
        a = ((n + 1) * (x + 1) + s * (n * x - (n + 1))) / (2 * n + 1)
        f = f / b
        x = a / b
    return f


def sphere_eeg_lead_field(positions_m, orientations, electrode_positions_m, radii_m=(0.079, 0.080, 0.085, 0.090),
                          conductivities=(0.3, 1.5, 0.015, 0.3), center_m=(0.0, 0.0, 0.0), average_reference: bool = False,
                          tol: float = 1e-9):
    """(S, N) potential (V) at each electrode for a 1 A·m dipole at each position along its orientation, in a head of
    concentric spherical shells: outer `radii_m` and `conductivities` (S/m) from the inside out. The defaults are brain,
    cerebrospinal fluid, skull and scalp of the four-sphere model of Naess et al. 2017 (Front Hum Neurosci 11:490); one
    shell is a homogeneous sphere. Electrodes sit on the outer surface (a position is moved there along its radius);
    dipoles must lie inside the innermost shell. Reference: at infinity, or the mean of the electrodes.

    Legendre series, summed up to the order where the remaining terms fall below `tol` (relative; more terms close to the
    edge of the brain). Unlike the magnetic field, the potential sees radial dipoles, and it depends on the conductivity
    of the skull, which is not well known. Cost O(S N orders)."""
    c = np.asarray(center_m, np.float64)
    radii, sigma = np.atleast_1d(np.asarray(radii_m, np.float64)), np.atleast_1d(np.asarray(conductivities, np.float64))
    if len(radii) != len(sigma) or np.any(np.diff(radii) <= 0) or radii[0] <= 0 or np.any(sigma <= 0):
        raise ValueError("radii_m must increase and conductivities be positive, one of each per shell")
    r0 = np.asarray(positions_m, np.float64).reshape(-1, 3) - c
    q = np.asarray(orientations, np.float64).reshape(-1, 3)
    e = np.asarray(electrode_positions_m, np.float64).reshape(-1, 3) - c
    if len(r0) != len(q):
        raise ValueError("one orientation per dipole")
    dist = np.linalg.norm(r0, axis=1)
    if len(r0) and dist.max() >= radii[0]:
        raise ValueError("dipoles must lie inside the innermost shell")
    R = radii[-1]
    e = e / np.linalg.norm(e, axis=1, keepdims=True)
    t = dist / R
    top = float(t.max()) if len(t) else 0.0
    orders = 2 if top < 1e-6 else int(min(5000, np.ceil(np.log(tol * (1 - top)) / np.log(top)) + 10))
    f = [_shell_factors(float(n), radii / R, sigma) for n in range(1, orders + 1)]
    u = np.where(dist[:, None] > 1e-12, r0 / np.maximum(dist, 1e-12)[:, None], np.array([0.0, 0.0, 1.0]))
    S, N = len(e), len(r0)
    out = np.zeros((S, N))
    step = max(1, _BLOCK // max(1, S))
    for b in range(0, N, step):
        ub, qb, tb = u[b:b + step], q[b:b + step], t[b:b + step]
        x = np.clip(e @ ub.T, -1.0, 1.0)                              # cosine of the angle dipole - centre - electrode
        radial = (qb * ub).sum(1)[None]
        tangential = e @ qb.T - x * radial
        p0, p1 = np.ones_like(x), x                                   # Legendre P_{n-1}, P_n and the derivative P_n'
        d0, d1 = np.zeros_like(x), np.ones_like(x)
        power, total = np.ones_like(tb), np.zeros_like(x)
        for n in range(1, orders + 1):
            total += f[n - 1] * power * (n * p1 * radial + d1 * tangential)
            p0, p1 = p1, ((2 * n + 1) * x * p1 - n * p0) / (n + 1)
            d0, d1 = d1, d0 + (2 * n + 1) * p0
            power = power * tb
        out[:, b:b + step] = total / (4 * np.pi * sigma[0] * R ** 2)
    return out - out.mean(0, keepdims=True) if average_reference else out


def sphere_meg(moment, positions_m, axes, sensor_positions_m, sensor_orientations, first_moment=None,
               center_m=(0.0, 0.0, 0.0), step_m: float = 1e-5):
    """(T, S) field (T) of cells with dipole `moment` (T, N) along unit `axes` (N, 3) at `positions_m` (N, 3), e.g.
    from `synaptic_dipoles`. With `first_moment` (T, N), each dipole sits at the centre of its primary current: the
    field is moment x L(p) + first_moment x dL/du(p), the lead field's derivative along the axis taken by central
    differences of `step_m`; exact to first order in the size of the cell."""
    pos = np.asarray(positions_m, np.float64)
    u = np.asarray(axes, np.float64)
    lf = sphere_lead_field(pos, u, sensor_positions_m, sensor_orientations, center_m)
    out = np.asarray(moment, np.float64) @ lf.T
    if first_moment is not None:
        dl = (sphere_lead_field(pos + step_m * u, u, sensor_positions_m, sensor_orientations, center_m)
              - sphere_lead_field(pos - step_m * u, u, sensor_positions_m, sensor_orientations, center_m)) / (2 * step_m)
        out += np.asarray(first_moment, np.float64) @ dl.T
    return out


def cancellation_index(lead_field, amplitudes) -> float:
    """Cancellation index of simultaneous sources (Ahlfors et al. 2010): norm(L a) / sum_j abs(a_j) norm(L_j), from a
    lead field (S, N) and source amplitudes (N,). 1: all fields add; 0: they cancel. nan when every source is silent."""
    lf = np.asarray(lead_field, np.float64)
    a = np.asarray(amplitudes, np.float64)
    den = float((np.abs(a) * np.linalg.norm(lf, axis=0)).sum())
    return float(np.linalg.norm(lf @ a) / den) if den > 0 else float("nan")


def cap_sensors(n: int, radius_m: float, max_polar_deg: float = 90.0, axis=(0.0, 0.0, 1.0), triaxial: bool = False,
                center_m=(0.0, 0.0, 0.0)):
    """`n` point magnetometers spread evenly (Fibonacci lattice) on a spherical cap of `radius_m` around `axis`, up to
    `max_polar_deg` from it. Returns (positions (S, 3), orientations (S, 3)): radial sensors (S = n), or with
    `triaxial` three channels per position (radial and two tangential, S = 3 n)."""
    k = np.arange(n) + 0.5
    cos_t = 1 - (1 - np.cos(np.radians(max_polar_deg))) * k / n
    sin_t = np.sqrt(1 - cos_t ** 2)
    phi = np.pi * (1 + 5 ** 0.5) * k
    local = np.stack([sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t], 1)
    ez = np.asarray(axis, np.float64) / np.linalg.norm(axis)
    helper = np.array([1.0, 0, 0]) if abs(ez[0]) < 0.9 else np.array([0, 1.0, 0])
    ex = np.cross(helper, ez)
    ex /= np.linalg.norm(ex)
    ey = np.cross(ez, ex)
    rot = np.stack([ex, ey, ez], 1)
    radial = local @ rot.T
    pos = radial * radius_m + np.asarray(center_m, np.float64)
    if not triaxial:
        return pos, radial
    t1 = np.cross(radial, ez)
    small = np.linalg.norm(t1, axis=1) < 1e-9
    t1[small] = ex
    t1 /= np.linalg.norm(t1, axis=1)[:, None]
    t2 = np.cross(radial, t1)
    return np.repeat(pos, 3, 0), np.stack([radial, t1, t2], 1).reshape(-1, 3)


def point_source_potential(source_positions_m, currents, electrode_positions_m, sigma: float = 0.3,
                           r_min_m: float = 5e-6):
    """(T, E) extracellular potential (V) at electrodes from point current sources in an infinite homogeneous
    conductor of conductivity `sigma` (S/m): phi = sum_k I_k / (4 pi sigma max(r, r_min)) (the point-source
    approximation used for LFPs, e.g. Lindén et al. 2014, Front Neuroinform). currents: (T, K) outward currents (A)
    at the K sources (e.g. `cable_currents` node currents times synaptic currents), or (K,). Cost O(T K E) through
    one (K, E) matrix."""
    src = np.asarray(source_positions_m, np.float64).reshape(-1, 3)
    el = np.asarray(electrode_positions_m, np.float64).reshape(-1, 3)
    cur = np.asarray(currents, np.float64)
    one = cur.ndim == 1
    cur = cur.reshape(-1 if not one else 1, len(src)) if one else cur
    r = np.maximum(np.linalg.norm(src[:, None, :] - el[None], axis=2), r_min_m)
    out = cur @ (1.0 / (4 * np.pi * sigma * r))
    return out[0] if one else out


def standard_csd(lfp, spacing_m: float, sigma: float = 0.3):
    """Current source density (A/m³) from potentials (T, C) on C equally spaced contacts of a laminar probe:
    -sigma d²phi/dz² by second differences (Nicholson & Freeman 1975, J Neurophysiol; Mitzdorf 1985, Physiol Rev).
    Returns (T, C - 2) for the inner contacts; negative values are sinks (net inward current)."""
    p = np.asarray(lfp, np.float64)
    return -sigma * (p[:, 2:] - 2 * p[:, 1:-1] + p[:, :-2]) / spacing_m ** 2


def mne_lead_field(positions_m, orientations, sensor_positions_m, sensor_orientations, bem):
    """(S, N) MEG field (T) of 1 A·m dipoles along `orientations` at `positions_m`, computed by MNE-Python (optional:
    `pip install "neurogenesis-sim[meg]"`) for point magnetometers at `sensor_positions_m` with unit
    `sensor_orientations`, all in the same (MRI surface RAS, metres) coordinates. `bem`: an MNE BEM solution (or its
    file name, e.g. fsaverage's 3-layer solution) or sphere model (`mne.make_sphere_model`). Dipoles must lie inside
    the inner skull (or the sphere)."""
    try:
        import mne
        from mne.io.constants import FIFF
    except ImportError as e:   # pragma: no cover - the extra is installed in CI
        raise ImportError('mne_lead_field needs MNE-Python: pip install "neurogenesis-sim[meg]"') from e
    pos = np.asarray(positions_m, np.float64).reshape(-1, 3)
    ori = np.asarray(orientations, np.float64).reshape(-1, 3)
    sp = np.asarray(sensor_positions_m, np.float64).reshape(-1, 3)
    so = np.asarray(sensor_orientations, np.float64).reshape(-1, 3)
    so = so / np.linalg.norm(so, axis=1)[:, None]
    info = mne.create_info([f"M{i:04d}" for i in range(len(sp))], 1000.0, "mag")
    for ch, p, z in zip(info["chs"], sp, so):
        helper = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
        x = np.cross(helper, z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        ch["loc"][:12] = np.concatenate([p, x, y, z])
        ch["coil_type"] = FIFF.FIFFV_COIL_POINT_MAGNETOMETER
        ch["coord_frame"] = FIFF.FIFFV_COORD_DEVICE
    with info._unlock():
        info["dev_head_t"] = mne.transforms.Transform("meg", "head")   # identity: device = head = MRI coordinates
    nn = np.tile([0.0, 0.0, 1.0], (len(pos), 1))
    src = mne.setup_volume_source_space(pos=dict(rr=pos, nn=nn), verbose=False)
    trans = mne.transforms.Transform("head", "mri")
    fwd = mne.make_forward_solution(info, trans, src, bem, meg=True, eeg=False, verbose=False)
    if fwd["nsource"] != len(pos):
        raise ValueError("some dipoles fall outside the conductor model")
    g = fwd["sol"]["data"].reshape(len(sp), len(pos), 3)
    return np.einsum("snk,nk->sn", g, ori)


def depth_log_evidence(data, patch_fields, noise_var: float):
    """Log evidence of each candidate source model for sensor data (S, T) under white noise of variance `noise_var`
    (T²): y_t ~ N(0, lam g gᵀ + noise_var I), g the summed lead field (S,) of a candidate patch (one per depth
    surface, `patch_fields` (M, S)), lam >= 0 at its maximum-likelihood value (lam = (B / a - noise_var) / a, a = g·g,
    B = mean_t (gᵀ y_t)², 0 if negative). With one patch prior per model this is the form of the depth comparison of
    Bonaiuto et al. (2018, NeuroImage 167:372) and Szul et al. (2026), with the free energy replaced by the exact
    log evidence of the linear Gaussian model. Returns (M,) log evidences (nats); differences > 3 are conventionally
    strong."""
    y = np.asarray(data, np.float64)
    g = np.asarray(patch_fields, np.float64)
    S, T = y.shape
    a = (g ** 2).sum(1)
    b = ((g @ y) ** 2).mean(1)
    lam = np.maximum((b / a - noise_var) / a, 0.0)
    quad = (y ** 2).sum() / noise_var
    out = -0.5 * T * (S * np.log(2 * np.pi * noise_var) + np.log1p(lam * a / noise_var))
    out -= 0.5 * (quad - lam / (noise_var * (noise_var + lam * a)) * ((g @ y) ** 2).sum(1))
    return out


def tree_membrane_area(xyz_m, radius_m, parent, spine_factor=1.0):
    """(n,) membrane area (m²) owned by each node of a tree: half of each adjacent frustum's lateral area (2 pi a l,
    a the mean radius) times `spine_factor` (scalar or per node, applied by the child node), plus a sphere of its radius
    at each root (soma). Synapses spread evenly over membrane go to nodes in proportion to it."""
    pos = np.asarray(xyz_m, np.float64).reshape(-1, 3)
    rad = np.asarray(radius_m, np.float64).reshape(-1)
    par = np.asarray(parent, np.int64).reshape(-1)
    n = len(pos)
    child = np.flatnonzero(par >= 0)
    p = par[child]
    length = np.linalg.norm(pos[child] - pos[p], axis=1)
    a = 0.5 * (rad[child] + rad[p])
    sf = np.broadcast_to(np.asarray(spine_factor, np.float64), (n,))
    area = 2 * np.pi * a * length * sf[child]
    out = np.zeros(n)
    np.add.at(out, child, 0.5 * area)
    np.add.at(out, p, 0.5 * area)
    roots = np.flatnonzero(par < 0)
    out[roots] += 4 * np.pi * rad[roots] ** 2
    return out


def _tree_system(xyz_m, radius_m, parent, rm, ri, cm, freq_hz, spine_factor):
    """Conductance matrix of a passive tree (or forest) and its parts: node positions, child and parent index, vector and
    axial conductance of each segment, membrane admittance of each node, sparse matrix (n, n)."""
    from scipy.sparse import coo_matrix
    pos = np.asarray(xyz_m, np.float64).reshape(-1, 3)
    rad = np.asarray(radius_m, np.float64).reshape(-1)
    par = np.asarray(parent, np.int64).reshape(-1)
    n = len(pos)
    child = np.flatnonzero(par >= 0)
    p = par[child]
    seg = pos[child] - pos[p]
    length = np.maximum(np.linalg.norm(seg, axis=1), 1e-9)
    a = np.maximum(0.5 * (rad[child] + rad[p]), 1e-8)
    g = np.pi * a ** 2 / (ri * length)
    node_area = tree_membrane_area(pos, rad, par, spine_factor)
    jw = 1j * 2 * np.pi * freq_hz if freq_hz else 0.0
    y = node_area * (1.0 / rm + jw * cm)
    rows = np.concatenate([child, p, child, p, np.arange(n)])
    cols = np.concatenate([child, p, p, child, np.arange(n)])
    vals = np.concatenate([g, g, -g, -g, y]).astype(complex if freq_hz else float)
    return pos, child, p, seg, g, y, coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsc()


def tree_currents(xyz_m, radius_m, parent, inputs, rm: float = 3.89, ri: float = 2.03, cm: float = 0.005,
                  freq_hz: float = 0.0, spine_factor=1.0):
    """Currents of a passive neuron with a reconstructed dendritic tree (e.g. `neurogenesis.arbors.read_swc`, axon
    removed) for K input patterns.

    xyz_m (n, 3), radius_m (n,): node positions and radii (m); parent (n,): parent node index (-1 for the root, the
    soma; parent[i] < i not required). Each node except the root ends a frustum from its parent (axial conductance
    pi a² / (ri l), membrane area 2 pi a l times `spine_factor`, scalar or per node, half to each end); the root adds a
    sphere of its radius. inputs (n, K): inward current (A) injected at each node for each pattern. Membrane: specific
    resistance `rm` (ohm·m²; 3.89 = 38 907 ohm·cm²), axial resistivity `ri` (ohm·m; 2.03 = 203 ohm·cm), capacitance
    `cm` (F/m²; 0.005 = 0.5 µF/cm²): human layer 2/3 pyramidal cells (Eyal et al. 2016, eLife 5:e16553). At `freq_hz`
    > 0 the results are complex. Sparse LU of the tree: O(n) per pattern.

    Returns dict: seg_mid (n - roots, 3) segment midpoints; seg_moment (K, n - roots, 3) primary current dipole of
    each segment (A·m), the sources of the magnetic field; dipole (K, 3) their sum; node_currents (K, n)
    transmembrane currents (A, outward positive, inputs included, summing to 0), the sources of the LFP."""
    from scipy.sparse.linalg import splu
    pos, child, p, seg, g, y, mat = _tree_system(xyz_m, radius_m, parent, rm, ri, cm, freq_hz, spine_factor)
    inp = np.asarray(inputs, np.float64).reshape(len(pos), -1)
    v = splu(mat).solve(inp.astype(mat.dtype))                       # (n, K)
    i_ax = g[:, None] * (v[p] - v[child])                              # parent -> child, (n_seg, K)
    seg_moment = i_ax.T[:, :, None] * seg[None]                        # (K, n_seg, 3)
    node = (y[:, None] * v - inp).T
    return dict(seg_mid=0.5 * (pos[child] + pos[p]), seg_moment=seg_moment, dipole=seg_moment.sum(1),
                node_currents=node)


def arbor_dipoles(store, unit_m: float, compartments=("soma", "dendrite", "neurite", "undefined"), rm: float = 3.89,
                  ri: float = 2.03, cm: float = 0.005, freq_hz: float = 0.0, spine_factor: float = 1.0):
    """(nodes, 3) current dipole (A·m) of the whole cell for a current of 1 A entering at each node of an `ArborStore`, all
    cells at once: the same passive trees as `tree_currents`, solved from the output side. The dipole is a linear function
    of the inputs, so three solves of the (symmetric) tree matrix give it for every node: O(nodes), where one solve per
    synapse would cost O(synapses x nodes).

    `unit_m`: metres per space unit of the store (positions and radii). Only nodes of `compartments`, connected to their root
    through such nodes, belong to the tree (default: without axons, whose current loops are thin and long); the others
    get 0. A cell without processes has no dipole. Reversal potentials are ignored (current-based synapses)."""
    from scipy.sparse.linalg import splu
    from ..arbors import compartment_id
    M = store.n_nodes
    out = np.zeros((M, 3), complex if freq_hz else float)
    keep = np.isin(store.compartment, [compartment_id(c) for c in compartments])
    par = store.parent.astype(np.int64)
    while M:                                                          # a node whose parent is left out is left out too
        cut = keep & (par >= 0) & ~keep[np.maximum(par, 0)]
        if not cut.any():
            break
        keep[cut] = False
    idx = np.flatnonzero(keep)
    if len(idx) == 0:
        return out
    new = np.full(M, -1, np.int64)
    new[idx] = np.arange(len(idx))
    q = np.where(par[idx] >= 0, new[np.maximum(par[idx], 0)], -1)
    # nanometre floor on the radius of an isolated root, so that every tree has some membrane
    pos, child, p, seg, g, _, mat = _tree_system(store.xyz[idx].astype(np.float64) * unit_m,
                                                 np.maximum(store.radius[idx].astype(np.float64) * unit_m, 1e-9), q, rm, ri,
                                                 cm, freq_hz, spine_factor)
    c = np.zeros((len(idx), 3))                                       # dipole = c^T v, c from i_ax = g (v_p - v_child)
    np.add.at(c, p, g[:, None] * seg)
    np.add.at(c, child, -g[:, None] * seg)
    out[idx] = splu(mat).solve(c.astype(mat.dtype))
    return out


def arbor_synaptic_dipoles(spike_times, spike_cells, connectivity, store, unit_m: float, n_cells: int, ticks: int,
                           tau_ms=5.0, current_per_weight: float = 1.0, latency: int = 1, **tree):
    """(ticks, n_cells, 3) dipole moment (A·m, float32) of each cell over time, from presynaptic spikes and the place of
    every synapse on the grown arbor (`post_node` of a `SparseConnectivity`; a synapse without one enters at the root of its
    cell). Timing, `tau_ms`, `current_per_weight` as in `synaptic_dipoles`; `tree` goes to `arbor_dipoles`. Put each dipole at
    its cell for `sphere_lead_field` or `sphere_eeg_lead_field`: from centimetres away the size of the cell does not matter."""
    c = connectivity
    if tree.get("freq_hz"):
        raise ValueError("the dipoles over time are quasi-static: use arbor_dipoles for one frequency")
    unit = arbor_dipoles(store, unit_m, **tree)
    root = np.full(int(n_cells), -1, np.int64)
    roots = np.flatnonzero(store.parent < 0)[::-1]                    # the first root of a cell wins
    root[store.cell[roots]] = roots
    post = np.asarray(c.post, np.int64)
    node = np.full(len(post), -1, np.int64) if c.post_node is None else np.asarray(c.post_node, np.int64)
    node = np.where(node >= 0, node, root[post])
    if np.any(store.cell[node[node >= 0]] != post[node >= 0]):
        raise ValueError("post_node points to a node of another cell: the store and the connectivity do not match")
    m = np.where(node[:, None] >= 0, unit[np.maximum(node, 0)] if len(unit) else 0.0, 0.0).reshape(-1, 3)
    args = (spike_times, spike_cells, c.pre, post, c.weight, c.delay)
    kw = dict(n_cells=n_cells, ticks=ticks, tau_ms=tau_ms, current_per_weight=current_per_weight, latency=latency)
    xy = synaptic_dipoles(*args, m[:, 0], m[:, 1], **kw)
    z = synaptic_dipoles(*args, m[:, 2], np.zeros(len(post)), **kw)
    return np.stack([xy["moment"], xy["first_moment"], z["moment"]], axis=2)


def csd_current_centre(csd, z_m, dz_m: float = None):
    """Dipole moment per unit area and centre of the primary current from a laminar current source density profile.
    csd: (T, C) outward transmembrane current density (A/m³; sinks negative, as from `standard_csd` up to its sign
    convention) at positions z_m (C,) along the column axis. For any neuron (any tree), the axial dipole is
    p = sum_n s_n z_n and its first moment m1 = sum_n s_n z_n² / 2 (s_n the transmembrane currents, summing to zero),
    so the centre of the primary current, the depth laminar MEG reports, is m1 / p (see `tree_currents`). Applied to
    a column-averaged CSD this gives, per unit cortical area, p (A/m) and the centre (m), without any cell model.
    The identity needs every source and sink of the column on the probe: `balance` = abs(sum CSD) / sum abs(CSD) (0 when the
    currents on the probe sum to zero); with a large balance the centre depends on the origin of z and is not valid.
    The centre is meaningful only when the currents form one dominant dipole: `coherence` = abs(p) / sum_n abs(s_n) abs(z_n - z̄)
    (z̄ the mean position weighted by abs(s)) is 1 for a single sink-source pair and near 0 when opposite dipoles cancel
    (then MEG sees little, and the centre can fall outside the column). Unlike p and the centre, coherence depends
    on fine-scale structure: compute it on a profile smoothed to the probe's real spatial resolution, and report how
    it changes with that choice.
    Returns dict(p (T,), centre (T,), balance (T,), coherence (T,); nan where undefined)."""
    s = np.asarray(csd, np.float64)
    z = np.asarray(z_m, np.float64)
    if s.ndim == 1:
        s = s[None]
    dz = dz_m if dz_m is not None else (np.abs(np.diff(z)).mean() if len(z) > 1 else 1.0)
    p = (s * z).sum(1) * dz
    m1 = (s * z ** 2).sum(1) * dz / 2
    with np.errstate(invalid="ignore", divide="ignore"):
        centre = np.where(p != 0, m1 / p, np.nan)
        tot = np.abs(s).sum(1)
        balance = np.where(tot > 0, np.abs(s.sum(1)) / tot, np.nan)
        zbar = (np.abs(s) * z).sum(1) / tot
        spread = (np.abs(s) * np.abs(z[None] - zbar[:, None])).sum(1) * dz
        coherence = np.where(spread > 0, np.abs(p) / spread, np.nan)
    return dict(p=p, centre=centre, balance=balance, coherence=coherence)
