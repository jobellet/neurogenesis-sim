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
