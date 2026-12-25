"""Recordings as fit targets (J9): NWB and neo readers, statistics, event histograms, and a fit to a recorded rate."""
import datetime

import numpy as np
import pytest

from neurogenesis.analysis.spikes import psth, spike_statistics
from neurogenesis.data.recordings import Recording, bootstrap_error, from_neo, psth_target, read_nwb, recording_targets
from neurogenesis.fitting import METRICS, fit, target_loss
from neurogenesis.tissue import Tissue


def _poisson(rate, ms, n, seed=0, start=0.0):
    rng = np.random.default_rng(seed)
    return [np.sort(rng.uniform(start, start + ms, rng.poisson(rate * ms / 1000))) for _ in range(n)]


def test_nwb_units_and_trials(tmp_path):
    from pynwb import NWBHDF5IO, NWBFile
    f = NWBFile("made for a test", "id", datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc))
    f.add_unit_column("quality", "sorting quality")
    f.add_trial_column("cue", "cue")
    times = _poisson(20, 4000, 3, start=1000)
    for t, q in zip(times, ("good", "noise", "good")):
        f.add_unit(spike_times=t / 1000, obs_intervals=[[1.0, 5.0]], quality=q)
    for k, cue in enumerate("abab"):
        f.add_trial(start_time=1.0 + k, stop_time=1.5 + k, cue=cue)
    with NWBHDF5IO(str(tmp_path / "x.nwb"), "w") as io:
        io.write(f)
    r = read_nwb(tmp_path / "x.nwb")
    assert (r.start, r.stop, r.n_units) == (1000.0, 5000.0, 3)
    assert all(np.allclose(a, b) for a, b in zip(r.times, times))
    assert r.units["quality"].tolist() == ["good", "noise", "good"]
    assert r.events["start_time"].tolist() == [1000, 2000, 3000, 4000] and r.events["cue=b"].tolist() == [2000, 4000]
    good = r.select(r.units["quality"] == "good")
    assert good.n_units == 2 and np.array_equal(good.times[1], r.times[2]) and good.raster().shape == (4000, 2)
    assert good.raster().sum() == len(times[0]) + len(times[2])
    empty = NWBFile("made for a test", "id", datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc))
    with NWBHDF5IO(str(tmp_path / "e.nwb"), "w") as io:
        io.write(empty)
    with pytest.raises(ValueError, match="no units"):
        read_nwb(tmp_path / "e.nwb")


def test_nwb_pauses_and_undefined_times(tmp_path):
    from pynwb import NWBHDF5IO, NWBFile
    f = NWBFile("made for a test", "id", datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc))
    f.add_unit(spike_times=[0.1, 0.5, 3.2], obs_intervals=[[0.0, 1.0], [3.0, 4.0]])
    f.add_trial(start_time=0.0, stop_time=float("nan"))
    f.add_trial(start_time=3.0, stop_time=float("nan"))
    with NWBHDF5IO(str(tmp_path / "x.nwb"), "w") as io:
        io.write(f)
    with pytest.warns(UserWarning, match="not observed during 50%"):
        r = read_nwb(tmp_path / "x.nwb")
    assert list(r.events) == ["start_time"] and r.duration == 4000
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*not observed.*")
        assert read_nwb(tmp_path / "x.nwb", 0, 1000).raster().sum() == 2


def test_neo_segments_and_windows():
    import neo
    import quantities as pq
    times = _poisson(30, 2000, 4)
    seg = neo.Segment()
    for k, t in enumerate(times):
        seg.spiketrains.append(neo.SpikeTrain(t / 1000 * pq.s, t_start=0 * pq.s, t_stop=(2 + k) * pq.s, depth=10 * k))
    seg.events.append(neo.Event(np.array([0.5, 1.0]) * pq.s, labels=["x", "x"], name="light"))
    block = neo.Block()
    block.segments.append(seg)
    r = from_neo(block)
    assert (r.start, r.stop) == (0.0, 2000.0) and r.units["depth"].tolist() == [0, 10, 20, 30]
    assert r.events["light"].tolist() == [500, 1000]
    assert np.array_equal(from_neo(list(seg.spiketrains)).raster(), r.raster())
    half = r.window(500, 1500)
    assert half.duration == 1000 and np.array_equal(half.raster(), r.raster()[500:1500])
    with pytest.raises(ValueError, match="empty window"):
        r.window(3000, 4000)


def test_psth_of_known_responses():
    s = np.zeros((1000, 2), int)
    events = np.arange(100, 900, 200)
    for e in events:
        s[e + 20:e + 30, 0] = 1                                                    # ten spikes, 20 to 30 ms after the event
    t, rate = psth(s, list(events) + [990.0], before=50, after=100, bin_ms=10)     # the last window leaves the raster
    assert t[0] == -45 and rate[7] == 500 and np.delete(rate, 7).max() == 0         # 1000 Hz in one of two cells
    with pytest.raises(ValueError, match="no event"):
        psth(s, [990.0])


def test_targets_carry_the_value_and_its_error():
    r = Recording(_poisson(12, 20000, 25), 0.0, 20000.0)
    targets = {t["statistic"]: t for t in recording_targets(r, cell_type=1, ticks=5000)}
    assert targets["rate"]["value"] == pytest.approx(12, abs=0.6) and targets["cv"]["value"] == pytest.approx(1, abs=0.05)
    assert abs(targets["pair_correlation"]["value"]) < 0.02
    assert all(t["metric"] == "spike_statistic" and t["cell_type"] == 1 and t["ticks"] == 5000 for t in targets.values())
    # the bootstrap error of the mean rate is the error seen over new recordings of other units
    again = [spike_statistics(Recording(_poisson(12, 20000, 25, seed=k), 0.0, 20000.0).raster())["rate"] for k in range(1, 25)]
    assert bootstrap_error(r, ["rate"])["rate"] == pytest.approx(np.std(again), rel=0.6)
    silent = Recording([np.zeros(0)] * 3, 0.0, 1000.0)
    assert [t["statistic"] for t in recording_targets(silent)] == ["rate"]


def _drivers(n=60, hz=30.0):
    t = Tissue.empty()
    t.add_cells(n, positions=np.zeros((n, 3)), cell_type=np.arange(n) % 2, mode=np.ones(n, int), poisson_hz=np.full(n, hz),
                refractory=np.zeros(n, int))
    return t


def test_the_model_is_measured_like_the_recording():
    t = _drivers()
    o = dict(ticks=4000, cell_type=1)
    assert METRICS["spike_statistic"](t, dict(o, statistic="rate")) == pytest.approx(30, rel=0.05)
    assert METRICS["spike_statistic"](t, dict(o, statistic="cv")) == pytest.approx(1, abs=0.05)
    assert METRICS["spike_statistic"](t, dict(o, statistic="pair_correlation")) == pytest.approx(0, abs=0.02)
    assert METRICS["spike_statistic"](_drivers(hz=0.0), dict(o, statistic="cv")) == 0.0
    with pytest.raises(ValueError, match="unknown spike statistic"):
        METRICS["spike_statistic"](t, dict(statistic="colour"))
    same = Recording(_poisson(30, 4000, 30, seed=4), 0.0, 4000.0)
    loss, values = target_loss(t, recording_targets(same, ticks=4000))
    assert loss < 20 and len(values) == 3
    other = Recording(_poisson(60, 4000, 30, seed=4), 0.0, 4000.0)
    assert target_loss(t, recording_targets(other, ticks=4000))[0] > 100


def test_targets_of_one_call_share_the_simulation(monkeypatch):
    import neurogenesis.stages.refinement as refinement
    calls, real = [], refinement.simulate_tissue
    monkeypatch.setattr(refinement, "simulate_tissue", lambda *a: calls.append(1) or real(*a))
    targets = [dict(metric="spike_statistic", statistic=k, value=0, ticks=300) for k in ("rate", "cv", "pair_correlation")]
    target_loss(_drivers(10), targets)
    assert len(calls) == 1
    target_loss(_drivers(10), targets)                                             # nothing is kept between calls
    assert len(calls) == 2


def test_event_response_of_a_model():
    """Cells that a current makes fire: the target made from their own response has distance 0 to the right amplitude."""
    t = Tissue.empty()
    t.add_cells(20, positions=np.zeros((20, 3)), region=np.repeat([1, 2], 10), shift_v=np.full(20, 4), shift_s=np.full(20, 3))
    o = dict(input_region=1, region=1, duration=30, before=50.0, bin_ms=10.0, events=[50.0 + 200 * k for k in range(5)], ticks=1000)
    strong = np.zeros(20)
    d = lambda a, ref: METRICS["psth_distance"](t, dict(o, amplitude=a, reference=ref))
    silent = d(0, strong)
    response = d(400, strong)
    assert silent == 0.0 and response > 10.0
    assert METRICS["psth_distance"](t, dict(o, amplitude=400, reference=strong, region=2)) == 0.0


def test_psth_target_from_a_recording():
    rng = np.random.default_rng(3)
    events = np.arange(200.0, 9000.0, 400.0)
    times = [np.sort(np.concatenate([rng.uniform(0, 10000, 50), (events[:, None] + rng.uniform(20, 60, (len(events), 3))).ravel()]))
             for _ in range(12)]
    g = psth_target(Recording(times, 0.0, 10000.0), events, before=100, after=200, input_region=1, amplitude=300, repeats=4)
    ref = np.asarray(g["reference"])
    assert len(ref) == 30 and ref[12:16].mean() == pytest.approx(75 + 5, rel=0.15) and np.delete(ref, range(11, 17)).mean() < 9
    assert g["events"] == [100.0, 400.0, 700.0, 1000.0] and g["ticks"] == 1200 and 0 < g["scale"] < 5


def test_fit_a_drive_to_a_recorded_rate():
    project = {"version": "1.0.0", "geometry": {"box": {"type": "Box", "center": [0.5, 0.5, 0.5], "size": [1.0, 1.0, 1.0]}},
               "fields": {}, "genome": {}, "plugins": [], "metadata": {}, "schedule": [
                   {"name": "seed", "operator": "seed_cells", "params": {"N": 60, "geometry": "box"}},
                   {"name": "drive", "operator": "differentiate", "params": {"types": [
                       {"type_id": 1, "mode": 1, "poisson_hz": {"target": "hz", "init": 60.0, "lo": 1.0, "hi": 100.0}}]}}]}
    rec = Recording(_poisson(25, 10000, 30), 0.0, 10000.0)
    r = fit(project, recording_targets(rec, statistics=["rate"], ticks=1000), seeds=(0,), iterations=6)
    model = r.metrics[0][0]
    assert model == pytest.approx(25, rel=0.12)
