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


def _homogeneous_potential(r0, e, R, sigma):
    """Potential at e (on the surface) of a unit point source at r0 in a homogeneous sphere, up to a constant, in closed form
    (generating functions of the Legendre polynomials)."""
    t = np.linalg.norm(r0) / R
    x = r0 @ e / (np.linalg.norm(r0) * R)
    d = np.sqrt(1 - 2 * x * t + t * t)
    return (2 / d + np.log(2 / (1 - x * t + d))) / (4 * np.pi * sigma * R)


def test_eeg_homogeneous_sphere_matches_the_closed_form():
    R, sigma, h = 0.09, 0.3, 1e-7
    rng = np.random.default_rng(1)
    r0 = rng.normal(size=(5, 3))
    r0 *= (np.array([0.01, 0.03, 0.05, 0.07, 0.084]) / np.linalg.norm(r0, axis=1))[:, None]
    q = rng.normal(size=(5, 3))
    e = rng.normal(size=(12, 3))
    e *= R / np.linalg.norm(e, axis=1, keepdims=True)
    want = np.array([[(_homogeneous_potential(p + h * o, s, R, sigma) - _homogeneous_potential(p - h * o, s, R, sigma)) / (2 * h)
                      for p, o in zip(r0, q)] for s in e])
    np.testing.assert_allclose(ex.sphere_eeg_lead_field(r0, q, e, [R], [sigma]), want, rtol=1e-5, atol=1e-7 * np.abs(want).max())
    same = ex.sphere_eeg_lead_field(r0, q, 2 * e, [0.085, 0.087, R], [sigma] * 3)        # shells of one conductivity are one sphere
    np.testing.assert_allclose(same, want, rtol=1e-5, atol=1e-7 * np.abs(want).max())
    centre = ex.sphere_eeg_lead_field([[0, 0, 0]], [[0, 0, 2.0]], e, [R], [sigma])[:, 0]
    np.testing.assert_allclose(centre, 3 * 2.0 * e[:, 2] / R / (4 * np.pi * sigma * R ** 2), rtol=1e-9)


def test_eeg_shell_factors_solve_the_boundary_conditions():
    """The recursion equals a dense solve of continuity of potential and current at every interface."""
    radii, sigma = np.array([0.079, 0.080, 0.085, 0.090]) / 0.09, np.array([0.3, 1.5, 0.015, 0.3])
    for n in (1, 2, 5, 12, 25):
        k = len(radii)
        a, rhs = np.zeros((2 * k - 1, 2 * k - 1)), np.zeros(2 * k - 1)          # unknowns A_1 .. A_k, B_2 .. B_k (B_1 = 1)
        up = lambda j, r: (r ** n, n * r ** (n - 1) * sigma[j])
        dn = lambda j, r: (r ** -(n + 1.0), -(n + 1) * r ** -(n + 2.0) * sigma[j])
        for j in range(k - 1):
            for row, (value) in enumerate(zip(up(j, radii[j]), dn(j, radii[j]), up(j + 1, radii[j]), dn(j + 1, radii[j]))):
                i = 2 * j + row
                a[i, j], a[i, j + 1], a[i, k + j] = value[0], -value[2], -value[3]
                if j:
                    a[i, k + j - 1] = value[1]
                else:
                    rhs[i] = -value[1]
        a[-1, k - 1], a[-1, -1] = up(k - 1, 1.0)[1], dn(k - 1, 1.0)[1]
        sol = np.linalg.solve(a / np.abs(a).max(1, keepdims=True), rhs / np.abs(a).max(1))
        assert ex._shell_factors(float(n), radii, sigma) == pytest.approx(sol[k - 1] + sol[-1], rel=1e-6)


def test_eeg_head_model_properties():
    angle = np.radians(np.concatenate([np.arange(0, 20, 0.5), np.arange(20, 181, 5)]))
    e = 0.09 * np.stack([np.sin(angle), 0 * angle, np.cos(angle)], 1)
    r0 = np.array([[0, 0, 0.07], [0, 0, 0.07], [0, 0, 0.078]])
    q = np.array([[0, 0, 1.0], [1.0, 0, 0], [0, 0, 1.0]])
    head = ex.sphere_eeg_lead_field(r0, q, e)
    bare = ex.sphere_eeg_lead_field(r0, q, e, [0.09], [0.3])
    # the skull attenuates the peak and blurs it: the potential falls to half its peak at a larger angle
    assert np.all(np.abs(head).max(0) < 0.5 * np.abs(bare).max(0))
    half = lambda v: angle[np.argmax(v < 0.5 * v[0])]
    assert half(head[:, 0]) > 1.4 * half(bare[:, 0]) and half(head[:, 2]) > 1.4 * half(bare[:, 2])
    assert np.abs(head[:, 0]).max() > np.abs(head[:, 1]).max()                           # radial above tangential
    assert np.all(ex.sphere_lead_field(r0[:1], q[:1], 1.2 * e, e / 0.09) < 1e-20)        # and silent in MEG
    ref = ex.sphere_eeg_lead_field(r0, q, e, average_reference=True)
    np.testing.assert_allclose(ref, head - head.mean(0), atol=1e-12)
    old = ex._BLOCK
    try:
        ex._BLOCK = 60
        np.testing.assert_allclose(ex.sphere_eeg_lead_field(r0[:2], q[:2], e), head[:, :2], rtol=1e-6)
    finally:
        ex._BLOCK = old
    with pytest.raises(ValueError, match="innermost"):
        ex.sphere_eeg_lead_field([[0, 0, 0.0795]], [[0, 0, 1]], e)
    with pytest.raises(ValueError, match="increase"):
        ex.sphere_eeg_lead_field(r0, q, e, [0.09, 0.08], [1, 1])


def _random_store(cells=3, nodes=40, seed=0):
    from neurogenesis.arbors import ArborStore
    rng = np.random.default_rng(seed)
    xyz, par, comp, cell = [], [], [], []
    for c in range(cells):
        base = len(par)
        for i in range(nodes):
            p = -1 if i == 0 else base + int(rng.integers(0, i))
            xyz.append(np.array([c * 100.0, 0, 0]) if i == 0 else xyz[p] + rng.normal(size=3) * 10)
            par.append(p)
            comp.append(1 if i == 0 else 3)
            cell.append(c)
    return ArborStore(np.array(xyz), np.where(np.array(par) < 0, 6.0, 0.6), par, comp, cell)


def test_arbor_dipoles_equal_one_solve_per_input():
    s = _random_store()
    for freq in (0.0, 40.0):
        direct = ex.tree_currents(s.xyz.astype(float) * 1e-6, s.radius.astype(float) * 1e-6, s.parent, np.eye(s.n_nodes), freq_hz=freq)
        np.testing.assert_allclose(ex.arbor_dipoles(s, 1e-6, freq_hz=freq), direct["dipole"], rtol=1e-8, atol=1e-16)
    axon = s.compartment.copy()
    sub = np.flatnonzero((s.parent == 0))[0]
    axon[sub] = 2                                                       # a whole subtree hangs on an axon node
    from neurogenesis.arbors import ArborStore
    cut = ArborStore(s.xyz, s.radius, s.parent, axon, s.cell)
    below = np.zeros(s.n_nodes, bool)
    for i in range(s.n_nodes):
        below[i] = i == sub or (s.parent[i] >= 0 and below[s.parent[i]])
    d = ex.arbor_dipoles(cut, 1e-6)
    assert np.all(d[below] == 0)
    np.testing.assert_allclose(d[~below], ex.arbor_dipoles(cut.take(~below), 1e-6), rtol=1e-10)


def test_arbor_synaptic_dipoles_over_time():
    from neurogenesis.tissue import SparseConnectivity
    s = _random_store()
    unit = ex.arbor_dipoles(s, 1e-6)
    c = SparseConnectivity(np.array([0, 0, 1], np.int32), np.array([1, 2, 2], np.int32), np.array([10, -4, 6], np.int32),
                           np.array([1, 3, 2], np.int32), post_node=np.array([55, 100, -1], np.int32))
    m = ex.arbor_synaptic_dipoles([5], [0], c, s, 1e-6, n_cells=4, ticks=40, tau_ms=8.0, current_per_weight=1e-12)
    assert m.shape == (40, 4, 3) and np.all(m[:, [0, 3]] == 0) and np.all(m[:7, 1] == 0)
    np.testing.assert_allclose(m[7, 1], 10e-12 * unit[55], rtol=1e-5)          # delay 1 + latency 1
    np.testing.assert_allclose(m[17, 2], -4e-12 * unit[100] * np.exp(-8 / 8.0), rtol=1e-5)
    m = ex.arbor_synaptic_dipoles([5], [1], c, s, 1e-6, n_cells=3, ticks=12, current_per_weight=1e-12)
    np.testing.assert_allclose(m[8, 2], 6e-12 * unit[80], rtol=1e-5)          # no node: the root of cell 2
    c.post_node = np.array([5, 100, -1], np.int32)
    with pytest.raises(ValueError, match="another cell"):
        ex.arbor_synaptic_dipoles([5], [0], c, s, 1e-6, n_cells=3, ticks=10)


def test_aligned_arbors_add_and_symmetric_arbors_cancel():
    """Grown cells: dendrites that all climb give an open field, dendrites in every direction a closed one."""
    from neurogenesis.arbors import ArborStore
    def cell(directions):
        xyz, par = [np.zeros(3)], [-1]
        for d in np.asarray(directions, float):
            p = 0
            for k in range(1, 21):
                xyz.append(d * k * 10.0)
                par.append(p)
                p = len(par) - 1
        return ArborStore(np.array(xyz), np.where(np.array(par) < 0, 6.0, 0.5), par, np.where(np.array(par) < 0, 1, 3), np.zeros(len(par)))
    up, star = cell([[0, 0, 1]]), cell(np.concatenate([np.eye(3), -np.eye(3)]))
    away = lambda s: ex.arbor_dipoles(s, 1e-6)[s.compartment == 3].mean(0)
    assert np.linalg.norm(away(star)) < 1e-6 * np.linalg.norm(away(up))
    assert away(up)[2] < 0                                             # current enters far out and flows down to the soma
