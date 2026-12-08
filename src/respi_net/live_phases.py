"""The breathing-phase network on live radar frames.

:class:`LivePhaseNetwork` takes the chest trace and echo strength that
:class:`respi_net.a121_vitals.A121LiveTraceProcessor` appends for every A121
frame (2 Hz zero-phase low-pass on a window ending 0.1 s later, mm, inhale up -- the
network's input path) and
returns one phase per frame.  It prepares the frames exactly as the training
windows were prepared (:mod:`respi_net.nn_dataset`):

* velocity is ``np.gradient(chest) * fs`` -- a central difference, so a frame
  is decided when the next one has arrived (one frame, 50 ms, of delay);
* chest, velocity and echo are scaled with :func:`nn_dataset.causal_normalise`
  -- every 0.5 s the median and the 5th-95th percentile spread of the chest
  over the past 30 s, the echo median over the same samples;

then streams them through the causal TCN (:class:`StreamingPhaseDetector`,
exact for a stream) and the live anti-flicker
(:class:`OnlinePhaseSmoother`) with the decoding settings saved in the
checkpoint.  The datasets filtered the whole run zero-phase; live the same
filter runs on the last ~5 s up to 0.1 s after the frame, so frames arrive 0.1 s
late but nearly identical; ``tools/replay_live_phases.py`` and
``tools/replay_phase_filter.py`` check this on recorded sessions.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from .breath_phases import CLASS_NAMES, IGNORE
from .paths import PROJECT_ROOT

RESEARCH_PHASE_MODEL = PROJECT_ROOT / "runs" / "breath_phase" / "compare_v1" / "pretrain_tcn_s0" / "model.pt"
BUNDLED_PHASE_MODEL = PROJECT_ROOT / "models" / "a121-tcn.pt"
DEFAULT_PHASE_MODEL = RESEARCH_PHASE_MODEL if RESEARCH_PHASE_MODEL.is_file() else BUNDLED_PHASE_MODEL
NORMALISE_HISTORY_S = 30.0
NORMALISE_STEP_S = 0.5
NORMALISE_MIN_SCALE = 1e-3
FS_TOLERANCE = 0.10  # the network was trained at 20 Hz; further off than this it is not used


class LivePhaseNetwork:
    """Per-frame breathing phases from a live chest trace.

    :meth:`push` takes the newly appended frames (times, chest in mm, echo in
    dB) and returns the frames it has decided: their times and classes
    (indices into :data:`respi_net.breath_phases.CLASS_NAMES`; IGNORE = -1
    until the smoother has confirmed a first phase).  Frames come out one
    behind the input because of the central-difference velocity.
    """

    def __init__(self, checkpoint: str | Path | None = None, *, device: str = "cpu") -> None:
        import torch

        from .phase_model import OnlinePhaseSmoother, StreamingPhaseDetector, load_checkpoint

        self.checkpoint = Path(checkpoint) if checkpoint is not None else DEFAULT_PHASE_MODEL
        model, info = load_checkpoint(self.checkpoint, map_location=device)
        channels = list(info.get("channels", []))
        if channels != ["chest", "velocity", "echo_db"]:
            raise ValueError(f"{self.checkpoint} expects inputs {channels}; the live path gives chest, velocity, echo_db")
        self.info = info
        self.fs = float(info["fs"])
        self.class_names = tuple(info.get("class_names", CLASS_NAMES))
        decoding = info.get("decoding", {})
        self._torch = torch
        self.detector = StreamingPhaseDetector(model, self.fs)
        self.smoother = OnlinePhaseSmoother(
            self.fs,
            min_phase_s=float(decoding.get("min_phase_s", 0.3)),
            confirm_frames=int(decoding.get("confirm_frames", 3)),
            threshold=float(decoding.get("threshold", 0.5)),
        )
        self.history = max(1, int(round(NORMALISE_HISTORY_S * self.fs)))
        self.step = max(1, int(round(NORMALISE_STEP_S * self.fs)))
        self.reset()

    def reset(self) -> None:
        """Start a new stream (after the radar reconnects or the trace restarts)."""

        self.detector.reset()
        self.smoother.reset()
        self.count = 0  # frames received
        self.decided = 0  # frames passed through the network
        # Raw chest/echo of the last history + step frames: enough for the stats of any block still open.
        keep = self.history + self.step + 2
        self._chest: deque[float] = deque(maxlen=keep)
        self._echo: deque[float] = deque(maxlen=keep)
        self._times: deque[float] = deque(maxlen=keep)
        self._stats: tuple[float, float, float] | None = None  # (chest median, scale, echo median) of the current block
        self.last_probs = np.zeros(len(self.class_names), dtype=np.float32)

    def compatible(self, fs: float) -> bool:
        return fs > 0 and abs(fs - self.fs) / self.fs <= FS_TOLERANCE

    def _raw(self, index: int) -> tuple[float, float, float]:
        """time, chest, echo of frame ``index`` (must still be buffered)."""

        pos = len(self._chest) - (self.count - index)
        return self._times[pos], self._chest[pos], self._echo[pos]

    def _block_stats(self, start: int) -> tuple[float, float, float]:
        lo = max(0, start - self.history)
        first = len(self._chest) - (self.count - lo)
        last = len(self._chest) - (self.count - start)
        chest = np.fromiter((self._chest[i] for i in range(first, last + 1)), dtype=float)
        echo = np.fromiter((self._echo[i] for i in range(first, last + 1)), dtype=float)
        scale = max(float(np.percentile(chest, 95) - np.percentile(chest, 5)), NORMALISE_MIN_SCALE)
        return float(np.median(chest)), scale, float(np.median(echo))

    def push(self, times_s: np.ndarray, chest_mm: np.ndarray, echo_db: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        times_s = np.asarray(times_s, dtype=float)
        chest_mm = np.asarray(chest_mm, dtype=float)
        echo_db = np.asarray(echo_db, dtype=float)
        if not (len(times_s) == len(chest_mm) == len(echo_db)):
            raise ValueError("times, chest and echo differ in length")
        rows: list[list[float]] = []
        out_times: list[float] = []
        for t, c, e in zip(times_s, chest_mm, echo_db):
            self._times.append(float(t))
            self._chest.append(float(c) if np.isfinite(c) else (self._chest[-1] if self._chest else 0.0))
            self._echo.append(float(e) if np.isfinite(e) else (self._echo[-1] if self._echo else 0.0))
            self.count += 1
            # Frame i = count - 2 now has both neighbours (frame 0 uses a forward difference, as np.gradient).
            while self.decided < self.count - 1:
                i = self.decided
                if i % self.step == 0:
                    self._stats = self._block_stats(i)
                assert self._stats is not None
                median, scale, echo_median = self._stats
                t_i, c_i, e_i = self._raw(i)
                if i == 0:
                    velocity = (self._raw(1)[1] - c_i) * self.fs
                else:
                    velocity = (self._raw(i + 1)[1] - self._raw(i - 1)[1]) * 0.5 * self.fs
                rows.append([(c_i - median) / scale, velocity / scale, e_i - echo_median])
                out_times.append(t_i)
                self.decided += 1
        if not rows:
            return np.zeros(0), np.zeros(0, dtype=int)
        frames = np.asarray(rows, dtype=np.float32).T
        frames[~np.isfinite(frames)] = 0.0
        probs = self.detector.push(frames)
        self.last_probs = probs[-1]
        phases = np.fromiter((self.smoother.step(p) for p in probs), dtype=int, count=len(probs))
        return np.asarray(out_times), phases


class LivePhaseTrack:
    """Glue between :class:`A121LiveTraceProcessor` results and :class:`LivePhaseNetwork`.

    It feeds only the frames appended since the last call (the processor keeps
    a rolling history), restarts the network when the processor restarts,
    and keeps the decided phases of the last ``keep_s`` seconds for drawing.
    """

    def __init__(self, network: LivePhaseNetwork, keep_s: float = 180.0) -> None:
        self.network = network
        self.keep_s = float(keep_s)
        self.reset()

    def reset(self) -> None:
        self.network.reset()
        self._seen = 0
        self._first_time: float | None = None
        self.times: deque[float] = deque()
        self.phases: deque[int] = deque()
        self.status = ""

    def update(self, processor: Any, result: Any) -> None:
        if result is None or not len(result.times_s):
            return
        if not self.network.compatible(float(result.sample_rate_hz)):
            self.status = f"network needs {self.network.fs:.0f} Hz frames, radar gives {result.sample_rate_hz:.1f} Hz"
            return
        processed = int(processor.processed_count)
        first = float(processor.first_timestamp_ms or 0.0)
        if processed < self._seen or first != self._first_time:
            self.reset()  # the processor restarted: a new stream
            self._first_time = first
        new = min(processed - self._seen, len(result.times_s))
        self._seen = processed
        if new <= 0:
            return
        times, phases = self.network.push(result.times_s[-new:], result.chest_mm[-new:], result.echo_db[-new:])
        self.times.extend(times.tolist())
        self.phases.extend(phases.tolist())
        if self.times:
            cutoff = self.times[-1] - self.keep_s
            while self.times and self.times[0] < cutoff:
                self.times.popleft()
                self.phases.popleft()
        self.status = ""

    def current(self) -> int:
        return int(self.phases[-1]) if self.phases else IGNORE

    def spans(self, start_s: float | None = None) -> list[tuple[float, float, str]]:
        """Contiguous phases as (start, end, class name), from ``start_s`` on."""

        if not self.times:
            return []
        times = np.asarray(self.times)
        phases = np.asarray(self.phases)
        if start_s is not None:
            keep = times >= start_s
            times, phases = times[keep], phases[keep]
        if not len(times):
            return []
        cuts = np.flatnonzero(np.diff(phases) != 0) + 1
        bounds = np.concatenate([[0], cuts, [len(phases)]])
        half = 0.5 / self.network.fs
        names = self.network.class_names
        return [
            (float(times[a]) - half, float(times[b - 1]) + half, names[int(phases[a])])
            for a, b in zip(bounds[:-1], bounds[1:])
            if phases[a] != IGNORE
        ]


def phase_names() -> tuple[str, ...]:
    return tuple(CLASS_NAMES)
