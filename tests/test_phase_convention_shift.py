from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from phase_convention_shift import boundary_type, choose_per_type, relabel  # noqa: E402

E, H, I, N, X = 0, 1, 2, 3, -1  # exhale, hold, inhale, noise, IGNORE
#             0  1  2  3  4  5  6  7  8  9 10 11
SEQ = np.array([I, I, I, I, E, E, E, E, H, H, I, I])  # boundaries: I->E at 4, E->H at 8, H->I at 10


def test_no_lag_is_identity():
    assert np.array_equal(relabel(SEQ, {}), SEQ)
    assert np.array_equal(relabel(SEQ, {"inhale_to_exhale": 0}), SEQ)


def test_boundary_types():
    assert boundary_type(I, E) == "inhale_to_exhale"
    assert boundary_type(E, I) == "exhale_to_inhale"
    assert boundary_type(E, H) == boundary_type(I, H) == "into_hold"
    assert boundary_type(H, I) == boundary_type(H, E) == "out_of_hold"
    assert boundary_type(I, N) is None and boundary_type(X, I) is None and boundary_type(E, E) is None


def test_late_inhale_end_moved_earlier_only_that_type():
    out = relabel(SEQ, {"inhale_to_exhale": 2})  # method late by 2 samples at inhale -> exhale
    assert out.tolist() == [I, I, E, E, E, E, E, E, H, H, I, I]


def test_negative_lag_moves_later():
    out = relabel(SEQ, {"inhale_to_exhale": -1})
    assert out.tolist() == [I, I, I, I, I, E, E, E, H, H, I, I]


def test_types_independent():
    out = relabel(SEQ, {"into_hold": 1, "out_of_hold": -1})
    assert out.tolist() == [I, I, I, I, E, E, E, H, H, H, H, I]


def test_move_stops_at_neighbouring_boundary_and_segment_can_vanish():
    out = relabel(SEQ, {"into_hold": 10})  # would pass the I->E boundary at 4: stops there, exhale vanishes
    assert out.tolist() == [I, I, I, I, H, H, H, H, H, H, I, I]
    out = relabel(SEQ, {"out_of_hold": 5})  # the hold before it disappears, never more
    assert out.tolist() == [I, I, I, I, E, E, E, E, I, I, I, I]


def test_crossing_boundaries_do_not_reorder():
    out = relabel(SEQ, {"into_hold": -2, "out_of_hold": 2})  # hold boundaries swap places: the hold disappears
    assert len(out) == len(SEQ)
    assert H not in out.tolist()
    assert out[:4].tolist() == [I] * 4 and out[-1] == I


def test_ignore_and_noise_boundaries_stay():
    seq = np.array([X, X, I, I, N, N, E, E])
    assert np.array_equal(relabel(seq, {t: 1 for t in ("inhale_to_exhale", "exhale_to_inhale", "into_hold", "out_of_hold")}), seq)


def test_choose_per_type_recovers_a_type_specific_lag():
    rng = np.random.default_rng(0)
    truth, pred = [], []
    for _ in range(20):
        durations = rng.integers(20, 40, size=12)
        y = np.repeat(np.array([I, E] * 6), durations)
        truth.append(y)
        pred.append(relabel(y, {"inhale_to_exhale": -4}))  # prediction ends every inhale 4 samples late
    lags = choose_per_type(truth, pred, fs=20.0)
    assert lags["inhale_to_exhale"] == 4 and lags["exhale_to_inhale"] == 0
    assert all(np.array_equal(relabel(p, lags), y) for p, y in zip(pred, truth))
