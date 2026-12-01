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
- `cancellation_index`: the norm of the summed field over the sum of the norms of each source's field, for
  simultaneous sources (Ahlfors et al. 2010, Hum Brain Mapp 31:140): 1 when all sources add, 0 when they cancel.
- `cap_sensors`: point magnetometers spread evenly on a spherical cap, radial or triaxial.

Units: SI. Lengths in metres, currents in amperes (or weight units times `current_per_weight`), dipole moments in
A·m, first moments in A·m², fields in tesla, one tick = 1 ms. Cost: `synaptic_dipoles` O(spikes x out-degree + N T)
time and N T memory; `sphere_lead_field` O(S N) for S sensors and N dipoles; nothing dense in N x N.
"""
from __future__ import annotations

import numpy as np

MU0_4PI = 1e-7          # mu_0 / (4 pi), T·m/A
_BLOCK = 1 << 20        # events or lead-field columns per block (bounds memory)


def cable_dipole(x_m, length_m: float, lam_m: float, soma_ratio: float = 1.0, n_seg: int = 64,
                 freq_hz: float = 0.0, tau_m_ms: float = 20.0):
    """Dipole of a unit current (1 A, inward) injected at distance `x_m` (array, m) along a passive dendrite of
    `length_m` (sealed end) with space constant `lam_m`, attached at x = 0 to a soma whose input conductance is
    `soma_ratio` times that of a semi-infinite dendrite (1 / (r_a lam)). The cable is cut into `n_seg` segments; values
    between nodes are interpolated linearly. At `freq_hz` > 0 the membrane admittance is g (1 + i 2 pi f tau_m) and the
    results are complex (amplitude and phase relative to the current).

    Returns (m0, m1), arrays shaped like x: m0 (m) is the dipole moment per ampere along the cell axis (soma -> tip);
    an inward current at x > 0 flows back to the soma, so m0 < 0. m1 (m²) is its first moment about the soma; m1 / m0
    is the centre of the primary current. In the limit of a large soma and lam >> length, m0 = -x and m1 = -x² / 2."""
    x = np.asarray(x_m, np.float64)
    if length_m <= 0 or lam_m <= 0:
        raise ValueError("length_m and lam_m must be positive")
    if np.any((x < 0) | (x > length_m)):
        raise ValueError("x_m must lie in [0, length_m]")
    n = int(n_seg)
    h = length_m / n
    z = np.arange(n + 1) * h
    jw = 1j * 2 * np.pi * freq_hz * tau_m_ms * 1e-3 if freq_hz else 0.0
    g_m = 1.0 / lam_m ** 2                               # membrane conductance per length, with r_a = 1 per length
    y = np.full(n + 1, g_m * h, complex) * (1 + jw)
    y[[0, n]] *= 0.5                                     # end nodes own half a segment
    y[0] += soma_ratio / lam_m * (1 + jw)
    a = np.zeros((n + 1, n + 1), complex)
    g_ax = 1.0 / h
    i = np.arange(n)
    a[i, i] += g_ax
    a[i + 1, i + 1] += g_ax
    a[i, i + 1] -= g_ax
    a[i + 1, i] -= g_ax
    a[np.arange(n + 1), np.arange(n + 1)] += y
    v = np.linalg.solve(a, np.eye(n + 1))                # column k: voltages for unit injection at node k
    i_ax = g_ax * (v[:-1] - v[1:])                       # axial current in segment s (+ = towards the tip), (n, n+1)
    mid = z[:-1] + h / 2
    m0_n = h * i_ax.sum(0)
    m1_n = h * (mid[:, None] * i_ax).sum(0)
    if not freq_hz:
        m0_n, m1_n = m0_n.real, m1_n.real
    m0 = np.interp(x, z, m0_n.real) + (1j * np.interp(x, z, m0_n.imag) if freq_hz else 0)
    m1 = np.interp(x, z, m1_n.real) + (1j * np.interp(x, z, m1_n.imag) if freq_hz else 0)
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
