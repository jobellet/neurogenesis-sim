"""Known answers for neurogenesis.analysis.extracellular: cable limits, the spherical MEG field, synaptic dipoles over
time and the cancellation index."""
import numpy as np
import pytest

from neurogenesis.analysis import extracellular as ex

L = 1e-3


def test_cable_compact_limit():
    """Large soma and lam >> length: all current returns at the soma, so m0 = -x and m1 = -x^2 / 2."""
    x = np.linspace(0, L, 7)
    m0, m1 = ex.cable_dipole(x, L, 100 * L, soma_ratio=1e6)
    np.testing.assert_allclose(m0, -x, atol=1e-7)
    np.testing.assert_allclose(m1, -x ** 2 / 2, atol=1e-10)


def test_cable_isopotential_without_soma():
    """No soma and lam >> length: the current leaves evenly along the dendrite (centre L / 2), m0 = -(x - L / 2)."""
    x = np.linspace(0, L, 5)
    m0, _ = ex.cable_dipole(x, L, 1e3 * L, soma_ratio=0.0)
    np.testing.assert_allclose(m0, -(x - L / 2), atol=1e-8)


def test_cable_monotonic_and_filtered():
    """More distal inputs give larger (more negative) moments; at 100 Hz the membrane capacitance shortens the
    current loop, so the amplitude falls (dendritic filtering)."""
    x = np.linspace(0, L, 11)
    m0, _ = ex.cable_dipole(x, L, 0.6e-3)
    assert np.all(np.diff(m0) < 0)
    m0f, _ = ex.cable_dipole(x[-1:], L, 0.6e-3, freq_hz=100.0)
    assert abs(m0f[0]) < abs(m0[-1])
    with pytest.raises(ValueError):
        ex.cable_dipole([2 * L], L, 0.6e-3)


def _biot_savart_radial(r0, q, sensors):
    a = sensors[:, None, :] - r0[None]
    b = 1e-7 * np.cross(q[None], a) / np.linalg.norm(a, axis=2)[..., None] ** 3
    radial = sensors / np.linalg.norm(sensors, axis=1)[:, None]
    return (b * radial[:, None, :]).sum(2)


def test_sphere_radial_component_is_biot_savart():
    """In a spherical conductor the volume currents do not change the radial field: it equals the Biot-Savart field
    of the dipole alone (Sarvas 1987)."""
    rng = np.random.default_rng(0)
    r0, q = rng.normal(size=(6, 3)) * 0.02, rng.normal(size=(6, 3))
    sp, so = ex.cap_sensors(50, 0.1)
    lf = ex.sphere_lead_field(r0, q, sp, so)
    np.testing.assert_allclose(lf, _biot_savart_radial(r0, q, sp), rtol=1e-9, atol=1e-25)


def test_sphere_radial_and_central_dipoles_are_silent():
    rng = np.random.default_rng(1)
    r0 = rng.normal(size=(5, 3)) * 0.03
    sp, so = ex.cap_sensors(30, 0.11, triaxial=True)
    assert np.abs(ex.sphere_lead_field(r0, r0, sp, so)).max() == 0.0          # radial dipoles
    assert np.abs(ex.sphere_lead_field(np.zeros((1, 3)), [[1.0, 0, 0]], sp, so)).max() == 0.0
    with pytest.raises(ValueError):
        ex.sphere_lead_field([[0, 0, 0.2]], [[1.0, 0, 0]], sp, so)              # dipole outside the sensors


def test_sphere_lead_field_linear_and_blocked():
    rng = np.random.default_rng(2)
    r0, q = rng.normal(size=(40, 3)) * 0.02, rng.normal(size=(40, 3))
    sp, so = ex.cap_sensors(20, 0.1, triaxial=True)
    full = ex.sphere_lead_field(r0, q, sp, so)
    np.testing.assert_allclose(ex.sphere_lead_field(r0, 3 * q, sp, so), 3 * full)
    old = ex._BLOCK
    try:
        ex._BLOCK = 64                                                          # several column blocks
        np.testing.assert_allclose(ex.sphere_lead_field(r0, q, sp, so), full)
    finally:
        ex._BLOCK = old


def test_cap_sensors_geometry():
    p, o = ex.cap_sensors(100, 0.1, max_polar_deg=60, axis=(0, 1, 0))
    np.testing.assert_allclose(np.linalg.norm(p, axis=1), 0.1)
    assert np.all(p[:, 1] / 0.1 >= np.cos(np.radians(60)) - 1e-12)
    p3, o3 = ex.cap_sensors(10, 0.1, triaxial=True)
    assert p3.shape == (30, 3)
    np.testing.assert_allclose(np.linalg.norm(o3, axis=1), 1)
    g = o3.reshape(10, 3, 3)
    np.testing.assert_allclose(np.einsum("nij,nkj->nik", g, g), np.broadcast_to(np.eye(3), (10, 3, 3)), atol=1e-12)


def test_synaptic_dipoles_single_spike_kernel():
    """One spike through one synapse: an exponential current starting at t + delay + 1, times m0 and m1."""
    out = ex.synaptic_dipoles([3], [0], pre=[0], post=[1], weight=[2], delay=[4], m0=[-1e-4], m1=[-2e-8],
                              n_cells=2, ticks=20, tau_ms=5.0, current_per_weight=1e-12)
    m = out["moment"][:, 1].astype(np.float64)
    assert np.all(m[:8] == 0) and np.all(out["moment"][:, 0] == 0)
    t = np.arange(8, 20)
    np.testing.assert_allclose(m[8:], -2e-16 * np.exp(-(t - 8) / 5.0), rtol=1e-6)
    np.testing.assert_allclose(out["first_moment"][8:, 1] / out["moment"][8:, 1], 2e-4, rtol=1e-6)


def test_synaptic_dipoles_matches_direct_sum_and_blocks():
    """Random network: the vectorised result equals a direct loop over spikes and synapses, for per-synapse time
    constants and when events are processed in many blocks."""
    rng = np.random.default_rng(3)
    N, E, T = 30, 200, 60
    pre, post = rng.integers(0, N, E), rng.integers(0, N, E)
    w, d = rng.integers(-5, 10, E), rng.integers(0, 6, E)
    m0, m1 = rng.normal(size=E), rng.normal(size=E)
    tau = rng.choice([2.0, 7.0], E)
    st, sc = rng.integers(0, T, 150), rng.integers(0, N, 150)
    ref0 = np.zeros((T, N))
    for t, c in zip(st, sc):
        for s in np.flatnonzero(pre == c):
            t0 = t + d[s] + 1
            if t0 < T:
                ref0[t0:, post[s]] += w[s] * m0[s] * np.exp(-(np.arange(t0, T) - t0) / tau[s])
    out = ex.synaptic_dipoles(st, sc, pre, post, w, d, m0, m1, N, T, tau_ms=tau)
    np.testing.assert_allclose(out["moment"], ref0, rtol=1e-4, atol=1e-4)
    old = ex._BLOCK
    try:
        ex._BLOCK = 7
        again = ex.synaptic_dipoles(st, sc, pre, post, w, d, m0, m1, N, T, tau_ms=tau)
    finally:
        ex._BLOCK = old
    np.testing.assert_allclose(again["moment"], out["moment"], rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(ex.synaptic_dipoles(st, sc, pre, post, w, d, m0, m1, N, T, tau_ms=tau)["moment"],
                                  out["moment"])                                # deterministic


def test_synaptic_dipoles_degenerate_inputs():
    empty = ex.synaptic_dipoles([], [], [], [], [], [], [], [], n_cells=3, ticks=5)
    assert empty["moment"].shape == (5, 3) and not empty["moment"].any()
    closed = ex.synaptic_dipoles([0], [0], [0], [1], [5], [0], [0.0], [0.0], n_cells=2, ticks=5)
    assert not closed["moment"].any()                                           # closed-field cell: no dipole
    with pytest.raises(ValueError):
        ex.synaptic_dipoles([0], [0], [0], [1], [5], [0], [0.0, 1.0], [0.0], n_cells=2, ticks=5)


def test_sphere_meg_first_moment_shifts_the_source():
    """A cell whose primary current is centred 1 mm up its axis gives (to first order) the field of a dipole moved
    there."""
    sp, so = ex.cap_sensors(60, 0.11)
    pos, axis = np.array([[0.06, 0.0, 0.03]]), np.array([[1.0, 0, 0]])
    q, c = 1e-12, 1e-3
    shifted = ex.sphere_meg([[q]], pos, axis, sp, so, first_moment=[[q * c]])
    moved = ex.sphere_meg([[q]], pos + c * axis, axis, sp, so)
    np.testing.assert_allclose(shifted, moved, rtol=2e-2, atol=1e-3 * np.abs(moved).max())


def test_cancellation_index_known_answers():
    rng = np.random.default_rng(4)
    lf = rng.normal(size=(30, 1))
    assert ex.cancellation_index(np.hstack([lf, lf]), [1, 1]) == pytest.approx(1.0)
    assert ex.cancellation_index(np.hstack([lf, lf]), [1, -1]) == pytest.approx(0.0)
    assert np.isnan(ex.cancellation_index(np.zeros((5, 2)), [1, 1]))


def test_cable_currents_conserve_charge_and_match_dipole():
    """Transmembrane node currents sum to zero; their dipole equals the summed segment moments and `cable_dipole`."""
    x = np.array([0.5e-3, -0.1e-3, 0.0, 1e-3])
    kw = dict(basal_length_m=0.2e-3, basal_axial=0.5)
    c = ex.cable_currents(x, L, 0.6e-3, **kw)
    np.testing.assert_allclose(c["node_currents"].sum(1), 0, atol=1e-12)
    np.testing.assert_allclose((c["node_currents"] * c["node_z"]).sum(1), c["seg_moment"].sum(1), atol=1e-12)
    np.testing.assert_allclose(ex.cable_dipole(x, L, 0.6e-3, **kw)[0], c["seg_moment"].sum(1))


def test_cable_basal_compact_limit_and_closed_basal():
    """Large soma: a basal input at distance d returns at the soma, m0 = +d * basal_axial (current flows towards the
    apical side); with basal_axial = 0 (radiating basal dendrites) it has no dipole."""
    kw = dict(soma_ratio=1e6, basal_length_m=0.2e-3)
    m0, m1 = ex.cable_dipole([-0.1e-3], L, 100 * L, basal_axial=0.5, **kw)
    np.testing.assert_allclose(m0, 0.5e-4, rtol=1e-3)
    np.testing.assert_allclose(m1, -(0.5e-4) ** 2 / 2, rtol=1e-2)
    m0c, _ = ex.cable_dipole([-0.1e-3], L, 100 * L, basal_axial=0.0, **kw)
    assert abs(m0c[0]) < 1e-4 * 0.5e-4                        # only the tiny apical leak remains
    with pytest.raises(ValueError):
        ex.cable_dipole([-0.3e-3], L, 0.6e-3, basal_length_m=0.2e-3)


def test_point_source_potential_and_csd_known_answers():
    """A single source gives I / (4 pi sigma r); the standard CSD of a contact-centred source pair recovers a sink
    where current enters."""
    phi = ex.point_source_potential([[0, 0, 0]], [[1e-9]], [[0, 0, 1e-3], [0, 0, 2e-3]], sigma=0.3)
    np.testing.assert_allclose(phi[0], 1e-9 / (4 * np.pi * 0.3 * np.array([1e-3, 2e-3])))
    z = np.linspace(-1e-3, 1e-3, 21)
    contacts = np.stack([np.zeros_like(z), np.zeros_like(z), z], 1)
    src = [[0, 0, -0.5e-3], [0, 0, 0.5e-3]]                     # source below, sink above (outward currents)
    lfp = ex.point_source_potential(src, [[1e-9, -1e-9]], contacts, r_min_m=20e-6)
    csd = ex.standard_csd(lfp, z[1] - z[0])[0]
    zi = z[1:-1]
    assert csd[np.argmin(np.abs(zi - 0.5e-3))] < 0 < csd[np.argmin(np.abs(zi + 0.5e-3))]
    quad = np.tile(3.0 * z ** 2, (2, 1))
    np.testing.assert_allclose(ex.standard_csd(quad, z[1] - z[0], sigma=0.3), -0.3 * 6.0, rtol=1e-9)


def test_mne_sphere_matches_sarvas():
    """MNE-Python's spherical forward model gives the same field as `sphere_lead_field` (both Sarvas 1987)."""
    mne = pytest.importorskip("mne")
    rng = np.random.default_rng(5)
    r0, q = rng.normal(size=(6, 3)) * 0.02, rng.normal(size=(6, 3))
    sp, so = ex.cap_sensors(40, 0.11, triaxial=True)
    sph = mne.make_sphere_model(r0=(0.0, 0.0, 0.0), head_radius=None, verbose=False)
    np.testing.assert_allclose(ex.mne_lead_field(r0, q, sp, so, sph), ex.sphere_lead_field(r0, q, sp, so),
                               rtol=1e-9, atol=1e-12 * 1e-15)


def test_depth_log_evidence_picks_the_generating_surface():
    """Data from patch k plus white noise: model k has the highest evidence; with pure noise no model is strongly
    preferred."""
    rng = np.random.default_rng(6)
    S, T, M = 80, 50, 5
    g = rng.normal(size=(M, S)) + 3 * rng.normal(size=(1, S))   # similar but distinct candidate fields
    for k in range(M):
        y = np.outer(g[k], np.sin(np.linspace(0, 3, T))) * 2.0 + rng.normal(size=(S, T)) * 0.5
        ev = ex.depth_log_evidence(y, g, 0.25)
        assert int(np.argmax(ev)) == k
    ev0 = ex.depth_log_evidence(rng.normal(size=(S, T)) * 0.5, g, 0.25)
    assert ev0.max() - ev0.min() < 3


def test_tree_currents_matches_ball_and_stick():
    """A uniform cylinder on a spherical soma, solved as a reconstructed tree, gives the dipole of `cable_dipole` with
    the matching space constant lam = sqrt(rm a / (2 ri)) and soma ratio (soma conductance / 1 over (r_a lam))."""
    rm, ri, a, rs, length, n = 3.89, 2.03, 1e-6, 10e-6, 1e-3, 400
    xyz = np.zeros((n + 2, 3))                        # soma node, then the dendrite starting 1 nm away
    xyz[1:, 2] = np.linspace(1e-9, length, n + 1)
    rad = np.full(n + 2, a)
    par = np.arange(-1, n + 1)
    k = [1 + int(0.3 * n), 1 + int(0.7 * n), n + 1]
    inp = np.zeros((n + 2, len(k)))
    inp[k, np.arange(len(k))] = 1.0
    lam = np.sqrt(rm * a / (2 * ri))
    g_inf = np.pi * a ** 2 / (ri * lam)
    soma_area = 4 * np.pi * rs ** 2
    rad[0] = rs
    r = ex.tree_currents(xyz, rad, par, inp, rm=rm, ri=ri)
    soma_ratio = (ex.tree_membrane_area(xyz, rad, par)[0] / rm) / g_inf
    m0, _ = ex.cable_dipole(xyz[k, 2], length, lam, soma_ratio=soma_ratio, n_seg=n)
    assert soma_ratio == pytest.approx((soma_area / rm) / g_inf, rel=1e-3)
    np.testing.assert_allclose(r["dipole"][:, 2], m0, rtol=2e-3, atol=1e-3 * np.abs(m0).max())
    np.testing.assert_allclose(r["node_currents"].sum(1), 0, atol=1e-6)        # of a 1 A input
    np.testing.assert_allclose((r["node_currents"][:, :, None] * xyz[None]).sum(1), r["dipole"], atol=1e-9)


def test_tree_membrane_area_cylinder_and_soma():
    xyz = np.zeros((3, 3))
    xyz[:, 2] = [0, 1e-4, 2e-4]
    area = ex.tree_membrane_area(xyz, [5e-6, 1e-6, 1e-6], [-1, 0, 1], spine_factor=2.0)
    first = 2 * np.pi * 3e-6 * 1e-4 * 2
    second = 2 * np.pi * 1e-6 * 1e-4 * 2
    np.testing.assert_allclose(area, [first / 2 + 4 * np.pi * 25e-12, first / 2 + second / 2, second / 2])


def test_csd_moments_give_the_current_centre_of_any_tree():
    """For a random branched tree, the dipole and first moment along any axis follow exactly from the transmembrane
    currents (sum s z, sum s z² / 2): the depth laminar MEG reports can be read from a CSD profile."""
    rng = np.random.default_rng(7)
    n = 300
    par = np.concatenate([[-1], [rng.integers(0, i) for i in range(1, n)]])
    xyz = np.zeros((n, 3))
    for i in range(1, n):
        xyz[i] = xyz[par[i]] + rng.normal(size=3) * 20e-6
    rad = np.full(n, 0.8e-6)
    rad[0] = 8e-6
    inp = np.zeros((n, 3))
    inp[rng.integers(1, n, 3), np.arange(3)] = 1.0
    r = ex.tree_currents(xyz, rad, par, inp)
    for axis in range(3):
        z = xyz[:, axis]
        m1 = (r["seg_moment"][:, :, axis] * r["seg_mid"][None, :, axis]).sum(1)
        np.testing.assert_allclose((r["node_currents"] * z).sum(1), r["dipole"][:, axis], atol=1e-12)
        np.testing.assert_allclose((r["node_currents"] * z ** 2).sum(1) / 2, m1, atol=1e-15)
        c = ex.csd_current_centre(r["node_currents"], z, dz_m=1.0)
        np.testing.assert_allclose(c["centre"], m1 / r["dipole"][:, axis], rtol=1e-9)
        assert np.all(c["balance"] < 1e-9)                          # every source and sink present
    part = ex.csd_current_centre(r["node_currents"][:, : n // 2], xyz[: n // 2, 2], dz_m=1.0)
    assert np.nanmax(part["balance"]) > 1e-3                        # a truncated profile is flagged


def test_csd_coherence_single_loop_and_cancelling_loops():
    """One sink-source pair is a coherent dipole (coherence 1, centre midway); two opposite pairs cancel (coherence
    near 0)."""
    z = np.linspace(0, 1e-3, 101)
    one = np.zeros(101)
    one[20], one[60] = -1.0, 1.0
    r = ex.csd_current_centre(one, z, dz_m=1.0)
    assert r["coherence"][0] == pytest.approx(1.0) and r["centre"][0] == pytest.approx(z[40], rel=1e-9)
    two = np.zeros(101)
    two[20], two[40], two[60] = -1.0, 2.0, -1.0                     # sink, source, sink: a quadrupole
    q = ex.csd_current_centre(two, z, dz_m=1.0)
    assert q["coherence"][0] < 1e-9 and q["balance"][0] == pytest.approx(0.0)


def test_delta_icsd_recovers_discs_and_matches_standard_csd_for_wide_sheets():
    z = np.arange(24) * 40e-6
    rng = np.random.default_rng(0)
    c = rng.normal(size=(3, 24))
    h, R, sig = 40e-6, 300e-6, 0.3
    d = np.abs(z[:, None] - z[None, :])
    phi = c @ (h / (2 * sig) * (np.sqrt(d ** 2 + R ** 2) - d)).T
    assert np.allclose(ex.delta_icsd(phi, z, R, sig), c, rtol=1e-6, atol=1e-6 * np.abs(c).max())
    # a smooth profile from very wide sheets: equal to the standard CSD away from the edges
    prof = np.exp(-((z - z.mean()) / 150e-6) ** 2) - 0.5 * np.exp(-((z - z.mean() - 200e-6) / 150e-6) ** 2)
    big = 0.05
    phi = (h / (2 * sig) * (np.sqrt(d ** 2 + big ** 2) - d)) @ prof
    std = -sig * (phi[2:] - 2 * phi[1:-1] + phi[:-2]) / h ** 2
    icsd = ex.delta_icsd(phi[None], z, big, sig)[0]
    assert np.allclose(icsd[6:-6], prof[6:-6], atol=0.02 * np.abs(prof).max())
    assert np.allclose(std[5:-5], prof[6:-6], atol=0.05 * np.abs(prof).max())


def test_axial_current_integrates_to_the_dipole_and_closes():
    z = np.arange(30) * 40e-6
    rng = np.random.default_rng(1)
    s = rng.normal(size=(4, 30))
    s -= s.mean(1, keepdims=True)                     # balanced column
    j = ex.axial_current(s, z)
    assert np.allclose(j[:, -1], 0.0, atol=1e-12)     # no current leaves the column
    p = ex.csd_current_centre(s, z)["p"]
    assert np.allclose(j.sum(1) * 40e-6, p, rtol=1e-9)
    # contacts listed in the other order: the same dipole
    assert np.allclose(ex.axial_current(s[:, ::-1], z[::-1]).sum(1) * 40e-6, p, rtol=1e-9)


def test_null_log_evidence_is_the_zero_source_limit():
    rng = np.random.default_rng(2)
    y = rng.normal(size=(20, 15))
    g = rng.normal(size=(3, 20)) * 1e-9                 # undetectable patches: evidence equals the null
    ev = ex.depth_log_evidence(y, g, 1.0)
    assert np.allclose(ev, ex.null_log_evidence(y, 1.0), atol=1e-6)
    strong = y + np.outer(g[0] * 1e9, np.ones(15)) * 3
    assert ex.depth_log_evidence(strong, g * 1e9, 1.0)[0] > ex.null_log_evidence(strong, 1.0) + 3
