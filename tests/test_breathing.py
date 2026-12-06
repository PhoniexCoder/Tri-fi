"""Breathing-rhythm detector: finds 6-30/min rhythms in noisy CSI, ignores drift, sway and noise;
through the pipeline, an empty room raises no breathing flag and a survivor is found in time."""

import numpy as np
import pytest
from synthetic import raw_packet

from trifi.config import Config
from trifi.features import MIN_BREATHING_SECONDS, detect_breathing_fft, get_breathing_info
from trifi.pipeline import BREATHING_PERSIST_S, NodeState, Pipeline


def csi(seconds=30.0, fs=100.0, bpm=None, amp=0.2, noise=1.0, seed=0, n_sub=64, extra=None):
    """(n_sub, n) amplitudes: per-subcarrier white noise plus an optional common rhythm."""
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    t = np.arange(n) / fs
    x = 20 + rng.normal(0, noise, (n_sub, n))
    if bpm:
        x += amp * np.sin(2 * np.pi * bpm / 60 * t)[None, :]
    if extra is not None:
        x += extra(t)[None, :]
    return x


@pytest.mark.parametrize("bpm,fs", [(15, 100.0), (8, 100.0), (28, 100.0), (12, 20.0), (20, 33.0)])
def test_detects_breathing_and_its_rate(bpm, fs):
    info = get_breathing_info(csi(fs=fs, bpm=bpm), sample_rate=fs)
    assert info["detected"]
    assert info["bpm"] == pytest.approx(bpm, abs=1.0)


def test_regression_old_moving_average_removed_the_band():
    # The old 10-sample detrend high-passed at several Hz, so a clear 100 Hz
    # breathing signal was never detected.
    assert detect_breathing_fft(csi(bpm=15, amp=0.5), 100.0)["detected"]


def test_noise_alone_rarely_triggers():
    hits = sum(detect_breathing_fft(csi(seed=s), 100.0)["detected"] for s in range(40))
    assert hits <= 2


@pytest.mark.parametrize("name,extra", [
    ("linear drift", lambda t: 0.2 * t),
    ("slow wander", lambda t: 3.0 * np.sin(2 * np.pi * 0.03 * t)),
    ("body sway 1 Hz", lambda t: 1.0 * np.sin(2 * np.pi * 1.0 * t)),
])
def test_drift_and_motion_are_not_breathing(name, extra):
    assert not detect_breathing_fft(csi(extra=extra), 100.0)["detected"], name


def test_breathing_survives_drift():
    info = get_breathing_info(csi(bpm=15, amp=0.4, extra=lambda t: 0.2 * t), 100.0)
    assert info["detected"] and info["bpm"] == pytest.approx(15, abs=1.0)


def test_short_buffers_are_not_analysed():
    info = detect_breathing_fft(csi(seconds=MIN_BREATHING_SECONDS - 1, bpm=15, amp=1.0), 100.0)
    assert not info["detected"] and info["dominant_freq"] == 0.0


def test_flat_input_is_safe():
    assert not detect_breathing_fft(np.full((64, 3000), 20.0), 100.0)["detected"]


# ── Through the pipeline: empty-room false flags and time to detect ──────────
#
# Mirrors scripts/simulate_nodes.py: a static per-subcarrier pattern plus white
# noise, int8-quantised, 33 Hz, 64 subcarriers, three receivers; the "survivor"
# is a 16/min sine of amplitude 6 on nodes 1 and 2. Synthetic only: it says
# nothing about real-hardware accuracy.

RATE_HZ = 33
SURVIVOR_BPM = 16.0


def run_room(seed, seconds, onset=None, amp=6.0):
    """Feed a Pipeline; return {node: [(t, detected, bpm)]} sampled after each estimate."""
    rng = np.random.default_rng(seed)
    k = np.arange(64)
    base = {n: 25.0 + 8.0 * np.sin(k / 5.0 + n) for n in (1, 2, 3)}
    pipe = Pipeline(Config(), start_t=0.0)
    half = Config().window_frames // 2
    out: dict[int, list] = {1: [], 2: [], 3: []}
    for i in range(int(seconds * RATE_HZ)):
        t = i / RATE_HZ
        for n in (1, 2, 3):
            a = base[n] + rng.normal(0, 0.4, 64)
            if onset is not None and t >= onset and n in (1, 2):
                a = a + amp * np.sin(2 * np.pi * SURVIVOR_BPM / 60 * t)
            pipe.on_packet(raw_packet(n, i + 1, a, -50), f"10.0.0.{n}:1", t)
            if i + 1 >= 2 * half and (i + 1) % half == 0:     # just after an estimate
                b = pipe.nodes[n].breathing
                out[n].append((t, b["detected"], b["bpm"]))
    return out


def test_empty_room_raises_no_breathing_flags():
    # Before the ripple fix, threshold 20 and persistence: 5 of these 24 node-runs flagged
    # breathing at least once (~0.7% of states).
    states = flagged = 0
    for seed in range(8):
        for samples in run_room(seed, 60.0).values():
            states += len(samples)
            flagged += sum(d for _, d, _ in samples)
    assert states > 600
    assert flagged == 0


def test_survivor_is_found_within_20_s_and_held():
    onset = 30.0
    out = run_room(seed=11, seconds=onset + 30.0, onset=onset)
    for n in (1, 2):
        hits = [(t, bpm) for t, d, bpm in out[n] if d]
        assert hits, f"node {n} never detected the survivor"
        first_t, bpm = hits[0]
        assert first_t - onset <= 20.0
        assert bpm == pytest.approx(SURVIVOR_BPM, abs=1.0)
        assert all(d for t, d, _ in out[n] if t >= first_t)     # no drop-outs once found
    assert not any(d for _, d, _ in out[3])                     # node 3 has no survivor


def test_one_estimate_is_not_enough(monkeypatch):
    """Display needs BREATHING_PERSIST_S of consecutive hits; one miss clears it."""
    import trifi.pipeline as pl

    hits = iter([True, False, True, True, True, True, False])
    monkeypatch.setattr(pl, "get_breathing_info", lambda x, sample_rate: {
        "detected": next(hits), "bpm": 15.0, "band_power": 0.5})
    node = NodeState(Config())
    shown = []
    for i in range(7):
        t = 30.0 + 1.5 * i                       # ~one estimate per 1.5 s at 33 Hz
        node.breath.extend([np.zeros(64)] * 50)
        node.breath_t.extend(np.linspace(t - 1.5, t, 50, endpoint=False) + 1.5 / 50)
        Pipeline._update_breathing(node)
        shown.append(node.breathing["detected"])
    held = int(np.ceil(BREATHING_PERSIST_S / 1.5))
    assert shown == [False, False] + [False] * held + [True] * (4 - held) + [False]
