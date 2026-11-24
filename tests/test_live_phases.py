from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from respi_net.breath_phases import IGNORE
from respi_net.live_phases import LivePhaseNetwork, LivePhaseTrack
from respi_net.nn_dataset import causal_normalise
from respi_net.phase_model import CausalTCN, OnlinePhaseSmoother, save_checkpoint


@pytest.fixture()
def checkpoint(tmp_path):
    torch.manual_seed(0)
    model = CausalTCN(in_channels=3, num_classes=4, channels=8, kernel_size=3, dilations=(1, 2, 4))
    path = tmp_path / "model.pt"
    save_checkpoint(path, model, channels=["chest", "velocity", "echo_db"], fs=20.0,
                    decoding={"switch_prob": 0.02, "min_phase_s": 0.3, "confirm_frames": 3, "threshold": 0.0})
    return path


def _signal(n: int = 1400, fs: float = 20.0):
    t = np.arange(n) / fs
    rng = np.random.default_rng(1)
    chest = 3.0 * np.sin(2 * np.pi * 0.25 * t) + 0.05 * rng.standard_normal(n)
    chest[n // 2 : n // 2 + 160] = chest[n // 2]  # a hold
    echo = 40.0 + 0.3 * rng.standard_normal(n)
    return t, chest, echo


def test_live_network_matches_offline_pipeline(checkpoint):
    net = LivePhaseNetwork(checkpoint)
    t, chest, echo = _signal()
    out = [net.push(t[i : i + 7], chest[i : i + 7], echo[i : i + 7]) for i in range(0, len(t), 7)]
    times = np.concatenate([o[0] for o in out])
    live = np.concatenate([o[1] for o in out])
    assert len(live) == len(t) - 1  # the last frame waits for its successor
    np.testing.assert_allclose(times, t[:-1])

    features = np.vstack([chest, np.gradient(chest) * 20.0, echo])
    with torch.no_grad():
        probs = torch.softmax(net.detector.model(torch.as_tensor(causal_normalise(features, 20.0))[None]), dim=1)[0].T.numpy()
    smoother = OnlinePhaseSmoother(20.0, min_phase_s=0.3, confirm_frames=3, threshold=0.0)
    offline = np.array([smoother.step(p) for p in probs])
    np.testing.assert_array_equal(live, offline[:-1])


def test_track_restarts_with_the_processor_and_builds_spans(checkpoint):
    track = LivePhaseTrack(LivePhaseNetwork(checkpoint))
    t, chest, echo = _signal(600)
    processor = SimpleNamespace(processed_count=0, first_timestamp_ms=1000.0)
    for stop in range(50, 601, 50):
        processor.processed_count = stop
        result = SimpleNamespace(sample_rate_hz=20.0, times_s=t[:stop][-300:], chest_mm=chest[:stop][-300:], echo_db=echo[:stop][-300:])
        track.update(processor, result)
    assert len(track.phases) == 599
    spans = track.spans()
    assert spans and all(end > start for start, end, _ in spans)
    assert {name for _, _, name in spans} <= {"exhale", "hold", "inhale", "noise"}

    processor.processed_count, processor.first_timestamp_ms = 20, 5000.0  # reconnect: a new stream
    track.update(processor, SimpleNamespace(sample_rate_hz=20.0, times_s=t[:20], chest_mm=chest[:20], echo_db=echo[:20]))
    assert len(track.phases) == 19


def test_track_refuses_a_different_frame_rate(checkpoint):
    track = LivePhaseTrack(LivePhaseNetwork(checkpoint))
    processor = SimpleNamespace(processed_count=10, first_timestamp_ms=0.0)
    track.update(processor, SimpleNamespace(sample_rate_hz=50.0, times_s=np.arange(10) / 50, chest_mm=np.zeros(10), echo_db=np.zeros(10)))
    assert track.current() == IGNORE and "20 Hz" in track.status
