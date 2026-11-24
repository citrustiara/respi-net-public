"""RespiNet: the everyday window -- live breathing and heart rate, and a night with a morning report.

Everything the radar needs is set to the configuration the experiments settled on and kept under
"Ustawienia"; the full sensor studio (every parameter, HB100, IMUs, raw views) is one button away
there, or ``respi studio``.

* **Na żywo** -- one Start button.  Breaths per minute, heart rate and the current breathing phase in
  large type, the chest trace of the last 30 s coloured by phase.  Phases come from the breathing-phase
  network of the evaluation running on the live frames (:mod:`respi_net.live_phases`).
* **Noc** -- start before sleep, stop in the morning; the recording is then analysed (gated vitals,
  :mod:`respi_net.a121_sleep`) and shown as a report: time asleep, efficiency, median breathing rate,
  resting heart rate, and body movement, heart rate and breathing through the night (no sleep stages or sleep
  score: they could not be checked without polysomnography).  Earlier nights can be opened from the list.

Every session is written straight to a CSV in ``data/raw/a121`` as frames arrive (nothing is held in
memory for a whole night), and the Mac is kept from idle-sleeping while one runs.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, fields
from datetime import datetime
import json
from pathlib import Path
import subprocess
import os
import threading
import time
from typing import Any

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from .a121 import A121_CAPTURE_COLUMNS, A121Capture, A121Config, find_a121_serial_ports
from .a121_vitals import A121_RESP_BAND_HZ, RESP_RATE_CONFIDENCE_MIN, A121LiveTraceProcessor, HeartRateKalmanTracker
from .live_phases import DEFAULT_PHASE_MODEL, LivePhaseNetwork, LivePhaseTrack
from .paths import RAW_A121_DIR, SLEEP_PLOTS_DIR

PHASE_COLORS = {"inhale": "#3b82f6", "exhale": "#f59e0b", "hold": "#8b5cf6", "noise": "#9ca3af"}
PHASE_NAMES_PL = {"inhale": "Wdech", "exhale": "Wydech", "hold": "Pauza", "noise": "Ruch / zakłócenia"}
LIVE_WINDOW_S = 30.0
TICK_MS = 200
ANALYSIS_INTERVAL_S = 1.0
HEART_WINDOW_S = 30.0
NETWORK_WARMUP_S = 25.0  # the TCN's receptive field

BG, TEXT, TEXT_DIM, TEXT_MUTE, ACCENT = "#f4f6f8", "#10181f", "#4a5b6a", "#7a8a98", "#2563eb"

# One flat surface: no boxes around numbers or plots; hierarchy comes from size and weight only.
STYLE = f"""
QWidget {{ background: {BG}; color: {TEXT}; font-size: 13px; }}
QTabWidget::pane {{ border: 0; }}
QTabWidget::tab-bar {{ left: 28px; }}
QTabBar {{ qproperty-drawBase: 0; }}
QTabBar::tab {{ background: transparent; color: {TEXT_MUTE}; padding: 6px 2px; margin-right: 22px; font-size: 14px; font-weight: 600; border: 0; }}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom: 2px solid {ACCENT}; }}
QLabel#metricLabel {{ color: {TEXT_MUTE}; font-size: 11px; font-weight: 700; background: transparent; }}
QLabel#metricValue {{ font-weight: 700; background: transparent; }}
QLabel#metricUnit {{ color: {TEXT_MUTE}; font-size: 14px; font-weight: 600; background: transparent; }}
QLabel#muted {{ color: {TEXT_MUTE}; background: transparent; }}
QLabel#title {{ font-size: 20px; font-weight: 800; }}
QPushButton {{ background: {ACCENT}; color: white; border: 0; border-radius: 10px; padding: 10px 28px; font-weight: 700; }}
QPushButton:hover {{ background: #1d4ed8; }}
QPushButton:disabled {{ background: #d5dbe1; color: #f9fafb; }}
QPushButton#secondary {{ background: transparent; color: {TEXT_DIM}; padding: 9px 10px; border-radius: 8px; }}
QPushButton#secondary:hover {{ background: #e8ecf0; color: {TEXT}; }}
QPushButton#stop {{ background: #dc2626; }}
QComboBox, QLineEdit, QDoubleSpinBox, QSpinBox {{ background: #e8ecf0; border: 0; border-radius: 8px; padding: 6px 10px; }}
QComboBox::drop-down {{ border: 0; }}
QProgressBar {{ background: #e3e8ed; border: 0; border-radius: 2px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 2px; }}
"""


# ----------------------------------------------------------------------------------------------- settings


@dataclass
class AppSettings:
    port: str = ""  # empty = find the A121 automatically
    live_start_m: float = 0.20
    live_end_m: float = 1.00
    night_start_m: float = 0.20
    night_end_m: float = 1.20
    profile: int = 3
    hwaas: int = 32
    sweeps_per_frame: int = 16
    frame_rate_hz: float = 20.0
    phase_model: str = str(DEFAULT_PHASE_MODEL)

    @classmethod
    def load(cls) -> "AppSettings":
        store = QtCore.QSettings("respi-net", "RespiNet")
        values = {}
        for f in fields(cls):
            raw = store.value(f.name)
            if raw is None:
                continue
            try:
                values[f.name] = type(getattr(cls(), f.name))(raw)
            except (TypeError, ValueError):
                pass
        return cls(**values)

    def save(self) -> None:
        store = QtCore.QSettings("respi-net", "RespiNet")
        for key, value in asdict(self).items():
            store.setValue(key, value)

    def radar_config(self, night: bool) -> A121Config:
        start, end = (self.night_start_m, self.night_end_m) if night else (self.live_start_m, self.live_end_m)
        return A121Config(start_m=start, end_m=end, profile=self.profile, hwaas=self.hwaas,
                          sweeps_per_frame=self.sweeps_per_frame, frame_rate_hz=self.frame_rate_hz)


class SettingsDialog(QtWidgets.QDialog):
    open_studio = QtCore.Signal()

    def __init__(self, settings: AppSettings, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Ustawienia")
        self.settings = settings
        form = QtWidgets.QFormLayout()
        self.port = QtWidgets.QComboBox()
        self.port.setEditable(True)
        self.port.addItem("Automatycznie", "")
        for port in find_a121_serial_ports():
            self.port.addItem(port, port)
        if settings.port:
            index = self.port.findData(settings.port)
            if index < 0:
                self.port.addItem(settings.port, settings.port)
                index = self.port.count() - 1
            self.port.setCurrentIndex(index)
        form.addRow("Port radaru", self.port)

        def distance(value: float) -> QtWidgets.QDoubleSpinBox:
            box = QtWidgets.QDoubleSpinBox()
            box.setRange(0.05, 5.0)
            box.setSingleStep(0.05)
            box.setDecimals(2)
            box.setSuffix(" m")
            box.setValue(value)
            return box

        self.live_start, self.live_end = distance(settings.live_start_m), distance(settings.live_end_m)
        self.night_start, self.night_end = distance(settings.night_start_m), distance(settings.night_end_m)
        live = QtWidgets.QHBoxLayout()
        live.addWidget(self.live_start)
        live.addWidget(QtWidgets.QLabel("–"))
        live.addWidget(self.live_end)
        night = QtWidgets.QHBoxLayout()
        night.addWidget(self.night_start)
        night.addWidget(QtWidgets.QLabel("–"))
        night.addWidget(self.night_end)
        form.addRow("Zakres: na żywo", live)
        form.addRow("Zakres: noc", night)

        self.advanced = QtWidgets.QGroupBox("Parametry radaru (zwykle nie trzeba zmieniać)")
        self.advanced.setCheckable(True)
        self.advanced.setChecked(False)
        adv = QtWidgets.QFormLayout(self.advanced)
        self.profile = QtWidgets.QSpinBox()
        self.profile.setRange(1, 5)
        self.profile.setValue(settings.profile)
        self.hwaas = QtWidgets.QSpinBox()
        self.hwaas.setRange(1, 511)
        self.hwaas.setValue(settings.hwaas)
        self.sweeps = QtWidgets.QSpinBox()
        self.sweeps.setRange(1, 128)
        self.sweeps.setValue(settings.sweeps_per_frame)
        self.fps = QtWidgets.QDoubleSpinBox()
        self.fps.setRange(5.0, 100.0)
        self.fps.setValue(settings.frame_rate_hz)
        self.fps.setSuffix(" Hz")
        self.model = QtWidgets.QLineEdit(settings.phase_model)
        adv.addRow("Profil", self.profile)
        adv.addRow("HWAAS", self.hwaas)
        adv.addRow("Przemiatania / ramkę", self.sweeps)
        adv.addRow("Ramki / s (sieć: 20 Hz)", self.fps)
        adv.addRow("Model faz oddechu", self.model)
        self.advanced.toggled.connect(lambda on: [w.setEnabled(on) for w in (self.profile, self.hwaas, self.sweeps, self.fps, self.model)])
        self.advanced.toggled.emit(False)

        studio = QtWidgets.QPushButton("Otwórz pełne studio czujników…")
        studio.setObjectName("secondary")
        studio.clicked.connect(self._studio)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Save | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.advanced)
        layout.addWidget(studio)
        layout.addWidget(buttons)

    def _studio(self) -> None:
        self.open_studio.emit()
        self.reject()

    def _save(self) -> None:
        s = self.settings
        s.port = str(self.port.currentData() if self.port.currentData() is not None else self.port.currentText()).strip()
        if s.port == "Automatycznie":
            s.port = ""
        s.live_start_m, s.live_end_m = self.live_start.value(), self.live_end.value()
        s.night_start_m, s.night_end_m = self.night_start.value(), self.night_end.value()
        s.profile, s.hwaas, s.sweeps_per_frame = self.profile.value(), self.hwaas.value(), self.sweeps.value()
        s.frame_rate_hz, s.phase_model = self.fps.value(), self.model.text().strip() or str(DEFAULT_PHASE_MODEL)
        if s.live_end_m <= s.live_start_m or s.night_end_m <= s.night_start_m:
            QtWidgets.QMessageBox.warning(self, "Ustawienia", "Koniec zakresu musi być dalej niż początek.")
            return
        s.save()
        self.accept()


# ------------------------------------------------------------------------------------------- recording


class RadarSession:
    """An A121 capture that writes every frame to a CSV as it arrives and keeps the Mac awake."""

    def __init__(self, config: A121Config, csv_path: Path) -> None:
        self.csv_path = csv_path
        self.rows = 0
        self._lock = threading.Lock()
        self._file: Any = None
        self._writer: Any = None
        self._awake: subprocess.Popen | None = None
        self.capture = A121Capture(output_dir=csv_path.parent, config=config, storage_max_rows=0, on_storage_row=self._write)
        self.started = 0.0

    def _write(self, row: list[Any]) -> None:
        with self._lock:
            if self._writer is not None:
                self._writer.writerow(row)
                self.rows += 1

    def start(self, port: str | None) -> bool:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.csv_path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(A121_CAPTURE_COLUMNS)
        if not self.capture.connect(port or None):
            self._close()
            self.csv_path.unlink(missing_ok=True)
            return False
        self.started = time.monotonic()
        try:  # macOS: no idle sleep while this process records
            self._awake = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
        except OSError:
            self._awake = None
        return True

    @property
    def running(self) -> bool:
        return bool(self.capture.running)

    def elapsed_s(self) -> float:
        return time.monotonic() - self.started if self.started else 0.0

    def flush(self) -> None:
        with self._lock:
            if self._file is not None:
                self._file.flush()

    def _close(self) -> None:
        with self._lock:
            if self._file is not None:
                self._file.flush()
                self._file.close()
            self._file = self._writer = None

    def stop(self) -> Path | None:
        """Stop and return the CSV, or None (and delete it) when nothing was recorded."""

        self.capture.stop()
        self._close()
        if self._awake is not None:
            self._awake.terminate()
            self._awake = None
        if self.rows == 0:
            self.csv_path.unlink(missing_ok=True)
            return None
        return self.csv_path


def _stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


# --------------------------------------------------------------------------------------- live vitals


class RespRateDisplay:
    """Steadies the breathing rate shown: a new value must repeat before it replaces the old one.

    The same rules as the studio's live display (``app.MainWindow._update_a121_resp_display``).
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.hz = 0.0
        self.pending_hz = 0.0
        self.pending = 0
        self.missed = 0

    def update(self, analysis: Any) -> float:
        measured = float(getattr(analysis, "resp_hz", 0.0) or 0.0)
        confidence = float(getattr(analysis, "resp_confidence", 0.0) or 0.0)
        quality = float(getattr(analysis, "signal_quality", 0.0) or 0.0)
        if not bool(getattr(analysis, "present", False)):
            self.reset()
            return 0.0
        valid = A121_RESP_BAND_HZ[0] * 0.90 <= measured <= A121_RESP_BAND_HZ[1] * 1.05 and confidence >= RESP_RATE_CONFIDENCE_MIN and quality >= 0.25
        if not valid:
            self.missed += 1
            if self.missed > 40:
                self.hz, self.pending = 0.0, 0
            return self.hz
        self.missed = 0
        if self.hz > 0 and abs(measured - self.hz) <= 0.10:
            alpha = 0.20 if confidence >= 8.0 else 0.10
            self.hz = (1.0 - alpha) * self.hz + alpha * measured
            self.pending = 0
            return self.hz
        if abs(measured - self.pending_hz) <= 0.06:
            self.pending += 1
        else:
            self.pending_hz, self.pending = measured, 1
        if self.pending >= (4 if self.hz > 0 else 2) or (self.hz <= 0 and confidence >= 8.0):
            self.hz, self.pending = measured, 0
        return self.hz


class LiveVitals(QtCore.QObject):
    """Rates, heart rate and phases from the live frames of one capture."""

    def __init__(self, phase_model: str, parent: QtCore.QObject | None = None) -> None:
        super().__init__(parent)
        self.trace = A121LiveTraceProcessor()
        self.heart = HeartRateKalmanTracker()
        self.resp = RespRateDisplay()
        self.track: LivePhaseTrack | None = None
        self.network_error = ""
        try:
            self.track = LivePhaseTrack(LivePhaseNetwork(phase_model))
        except Exception as exc:  # a missing model must not stop the vitals
            self.network_error = f"Sieć faz niedostępna: {exc}"
        self.result: Any = None
        self.analysis: Any = None
        self._thread: QtCore.QThread | None = None
        self._last_analysis = 0.0
        self._last_heart = 0.0
        self._request = 0

    def reset(self) -> None:
        self.trace.reset()
        self.heart.reset()
        self.resp.reset()
        if self.track is not None:
            self.track.reset()
        self.result = self.analysis = None
        self._request += 1

    def update(self, capture: A121Capture) -> None:
        rows = capture.snapshot_live_buffer()
        if not rows:
            return
        last = self.trace.last_frame
        if last is not None:
            new = [row for row in rows[-400:] if int(row[1]) > last]
            if len(new) == 400:  # fell behind by more than the slice: take everything still buffered
                new = [row for row in rows if int(row[1]) > last]
        else:
            new = rows[-int(max(HEART_WINDOW_S, LIVE_WINDOW_S) * 25):]
        selection = capture.snapshot_acconeer_selection()
        target = selection.get("target_distance_m")
        if target is None and selection.get("app_state") == "DETERMINE_DISTANCE_ESTIMATE":
            target = selection.get("presence_distance_m")
        target = float(target) if target is not None and np.isfinite(float(target)) and float(target) > 0 else None
        from .app import MainWindow  # the studio's gate width rule, kept in one place

        half_width = MainWindow._a121_effective_gate_half_width(selection, target, 0.05)
        self.result = self.trace.process_rows(new, target_distance_m=target, use_gating=target is not None, gate_half_width_m=half_width)
        if self.track is not None:
            self.track.update(self.trace, self.result)

        now = time.monotonic()
        if now - self._last_analysis >= ANALYSIS_INTERVAL_S and (self._thread is None or self._thread.isFinished()):
            from .app import A121AnalysisThread

            self._request += 1
            latest_ms = float(rows[-1][0])
            self._thread = A121AnalysisThread(
                request_id=self._request, rows=list(rows), cutoff_ms=latest_ms - HEART_WINDOW_S * 1000.0, gate_half_width=half_width,
                target_distance_m=target, heart_prior_hz=self.heart.current_hz,
                heart_prior_std_hz=self.heart.current_std_hz if self.heart.current_hz is not None else None,
                use_gating=target is not None, auto_gate=True, heart_window_s=HEART_WINDOW_S,
            )
            self._thread.analysis_completed.connect(self._analysed)
            self._thread.start()
            self._last_analysis = now

    def _analysed(self, request: int, analysis: Any) -> None:
        if request != self._request:
            return
        self.analysis = analysis
        self.resp.update(analysis)
        now = time.monotonic()
        if analysis.present:
            self.heart.update(analysis.heart_hz, now - self._last_heart if self._last_heart else 1.0,
                              confidence=analysis.heart_confidence, quality=analysis.signal_quality)
            self._last_heart = now
        else:
            self.heart.reset()

    def wait(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            self._thread.wait()

    @property
    def breaths_per_min(self) -> float:
        return self.resp.hz * 60.0

    @property
    def heart_per_min(self) -> float:
        return (self.heart.current_hz or 0.0) * 60.0


# ------------------------------------------------------------------------------------------- widgets


def metric(label: str, unit: str = "", size: int = 44) -> tuple[QtWidgets.QWidget, QtWidgets.QLabel, QtWidgets.QLabel]:
    """A small spaced caps label over a big number with its unit beside it -- no frame."""

    box = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(box)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(0)
    head = QtWidgets.QLabel(label.upper())
    head.setObjectName("metricLabel")
    font = head.font()
    font.setLetterSpacing(QtGui.QFont.SpacingType.AbsoluteSpacing, 1.4)
    head.setFont(font)
    value = QtWidgets.QLabel("—")
    value.setObjectName("metricValue")
    value.setStyleSheet(f"font-size: {size}px")
    sub = QtWidgets.QLabel(unit)
    sub.setObjectName("metricUnit")
    row = QtWidgets.QHBoxLayout()
    row.setSpacing(6)
    row.addWidget(value, 0, QtCore.Qt.AlignmentFlag.AlignBottom)
    row.addWidget(sub, 0, QtCore.Qt.AlignmentFlag.AlignBottom)
    row.addStretch(1)
    layout.addWidget(head)
    layout.addLayout(row)
    return box, value, sub


def _style_plot(plot: pg.PlotWidget, left: str = "") -> pg.PlotWidget:
    """Plots sit on the window itself: no background box, no axis lines, faint horizontal grid only."""

    plot.setBackground(None)
    plot.showGrid(x=False, y=True, alpha=0.12)
    for axis in ("left", "bottom"):
        item = plot.getAxis(axis)
        item.setPen(pg.mkPen(None))
        item.setTextPen(pg.mkPen(TEXT_MUTE))
        item.setStyle(tickLength=0)
    if left:
        plot.setLabel("left", left, color=TEXT_MUTE)
    plot.setMenuEnabled(False)
    plot.hideButtons()
    return plot


def _plot(left: str = "") -> pg.PlotWidget:
    return _style_plot(pg.PlotWidget(), left)


class LiveTab(QtWidgets.QWidget):
    def __init__(self, window: "RespiWindow") -> None:
        super().__init__()
        self.window_ = window
        self.vitals: LiveVitals | None = None
        self.session: RadarSession | None = None
        self.span_items: list[Any] = []

        # The phase is the headline; rate and heart rate sit beside it as two plain numbers.
        phase_box, self.phase_value, self.phase_sub = metric("Faza oddechu", "", size=72)
        self.phase_sub.setObjectName("muted")
        phase_box.layout().addWidget(self.phase_sub)
        self.phase_sub.setText("sieć neuronowa (TCN)")
        breath_box, self.breath_value, self.breath_unit = metric("Oddech", "/ min")
        heart_box, self.heart_value, self.heart_unit = metric("Tętno", "/ min")
        self.breath_sub = QtWidgets.QLabel("")
        self.heart_sub = QtWidgets.QLabel("")
        for box, sub in ((breath_box, self.breath_sub), (heart_box, self.heart_sub)):
            sub.setObjectName("muted")
            box.layout().addWidget(sub)
        cards = QtWidgets.QHBoxLayout()
        cards.setSpacing(56)
        cards.addWidget(phase_box, 0, QtCore.Qt.AlignmentFlag.AlignBottom)
        cards.addStretch(1)
        cards.addWidget(breath_box, 0, QtCore.Qt.AlignmentFlag.AlignBottom)
        cards.addWidget(heart_box, 0, QtCore.Qt.AlignmentFlag.AlignBottom)

        self.plot = _plot("ruch klatki [mm]")
        self.plot.setLabel("bottom", "sekundy temu", color=TEXT_MUTE)
        self.plot.setMouseEnabled(x=False, y=False)
        self.curve = self.plot.plot(pen=pg.mkPen("#111827", width=2))
        self.plot.setXRange(-LIVE_WINDOW_S, 0, padding=0)

        legend = QtWidgets.QHBoxLayout()
        for key in ("inhale", "exhale", "hold", "noise"):
            swatch = QtWidgets.QLabel(f"<span style='color:{PHASE_COLORS[key]}; font-size:16px'>■</span> {PHASE_NAMES_PL[key]}")
            swatch.setObjectName("muted")
            legend.addWidget(swatch)
        legend.addStretch(1)
        self.info = QtWidgets.QLabel("Naciśnij Start. Usiądź lub połóż się przodem do radaru, 0,3–1 m od niego.")
        self.info.setObjectName("muted")
        legend.addWidget(self.info)

        self.start_btn = QtWidgets.QPushButton("Start")
        self.start_btn.setMinimumWidth(140)
        self.start_btn.clicked.connect(self.toggle)
        bottom = QtWidgets.QHBoxLayout()
        self.saved = QtWidgets.QLabel("")
        self.saved.setObjectName("muted")
        bottom.addWidget(self.saved, 1)
        bottom.addWidget(self.start_btn)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(28, 22, 28, 18)
        layout.setSpacing(14)
        layout.addLayout(cards)
        layout.addSpacing(8)
        layout.addWidget(self.plot, 1)
        layout.addLayout(legend)
        layout.addLayout(bottom)

        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(TICK_MS)
        self.timer.timeout.connect(self.tick)

    @property
    def running(self) -> bool:
        return self.session is not None

    def toggle(self) -> None:
        self.stop() if self.running else self.start()

    def start(self) -> None:
        settings = self.window_.settings
        path = RAW_A121_DIR / f"a121_sparse_iq_{_stamp()}.csv"
        session = RadarSession(settings.radar_config(night=False), path)
        self.window_.set_status("Łączenie z radarem…")
        QtWidgets.QApplication.processEvents()
        if not session.start(settings.port):
            self.window_.set_status("Brak połączenia")
            QtWidgets.QMessageBox.warning(self, "Radar", "Nie udało się połączyć z radarem A121. Sprawdź kabel USB albo port w Ustawieniach.")
            return
        self.session = session
        self.vitals = LiveVitals(settings.phase_model, self)
        self.saved.setText("")
        self.phase_sub.setText(self.vitals.network_error or "sieć neuronowa (TCN)")
        self.start_btn.setText("Stop")
        self.start_btn.setObjectName("stop")
        self.start_btn.setStyle(self.start_btn.style())
        self.window_.session_started(self)
        self.window_.set_status("Pomiar na żywo")
        self.timer.start()

    def stop(self) -> None:
        if self.session is None:
            return
        self.timer.stop()
        if self.vitals is not None:
            self.vitals.wait()
        path = self.session.stop()
        self.session = None
        self.start_btn.setText("Start")
        self.start_btn.setObjectName("")
        self.start_btn.setStyle(self.start_btn.style())
        self.saved.setText(f"Zapisano: {path}" if path else "Nic nie nagrano.")
        self.window_.session_stopped()
        self.window_.set_status("Gotowy")

    def tick(self) -> None:
        if self.session is None or self.vitals is None:
            return
        if not self.session.running:
            self.stop()
            QtWidgets.QMessageBox.warning(self, "Radar", "Radar przestał wysyłać dane; nagranie zostało zapisane.")
            return
        self.session.flush()
        self.vitals.update(self.session.capture)
        self.show_vitals(self.vitals)

    def show_vitals(self, vitals: LiveVitals) -> None:
        result = vitals.result
        bpm, hr = vitals.breaths_per_min, vitals.heart_per_min
        self.breath_value.setText(f"{bpm:.0f}" if bpm > 0 else "—")
        self.heart_value.setText(f"{hr:.0f}" if hr > 0 else "—")
        present = vitals.analysis is not None and bool(vitals.analysis.present)
        self.heart_sub.setText("orientacyjnie" if hr > 0 else "szukam tętna…" if present else "")
        self.breath_sub.setText("" if bpm > 0 else "szukam oddechu…" if result is not None else "")
        if result is None or not len(result.times_s):
            self.info.setText("Czekam na dane z radaru…")
            return
        times = result.times_s - result.times_s[-1]
        keep = times >= -LIVE_WINDOW_S
        chest = result.chest_mm[keep]
        self.curve.setData(times[keep], chest)
        if len(chest):
            lo, hi = float(np.min(chest)), float(np.max(chest))
            pad = max((hi - lo) * 0.15, 0.25)
            self.plot.setYRange(lo - pad, hi + pad, padding=0)
        for item in self.span_items:
            self.plot.removeItem(item)
        self.span_items.clear()
        track = vitals.track
        distance = f"klatka w odległości {result.target_distance_m:.2f} m"
        if track is None:
            self.phase_value.setText("—")
            self.phase_value.setStyleSheet(f"font-size: 72px; color: {TEXT_MUTE}")
            self.info.setText(distance)
            return
        latest = float(result.times_s[-1])
        for start, end, name in track.spans(latest - LIVE_WINDOW_S):
            color = QtGui.QColor(PHASE_COLORS.get(name, "#9ca3af"))
            color.setAlpha(55)
            region = pg.LinearRegionItem((start - latest, end - latest), movable=False, brush=pg.mkBrush(color), pen=pg.mkPen(None))
            region.setZValue(-10)
            self.plot.addItem(region)
            self.span_items.append(region)
        elapsed = float(result.times_s[-1] - result.times_s[0])
        current = track.current()
        if track.status:
            self.phase_value.setText("—")
            self.phase_value.setStyleSheet(f"font-size: 72px; color: {TEXT_MUTE}")
            self.phase_sub.setText(track.status)
        elif current < 0 or elapsed < NETWORK_WARMUP_S:
            self.phase_value.setText("…")
            self.phase_value.setStyleSheet(f"font-size: 72px; color: {TEXT_MUTE}")
            self.phase_sub.setText(f"sieć się rozgrzewa ({max(0.0, NETWORK_WARMUP_S - elapsed):.0f} s)")
        else:
            name = track.network.class_names[current]
            self.phase_value.setText(PHASE_NAMES_PL.get(name, name))
            self.phase_value.setStyleSheet(f"font-size: 72px; color: {PHASE_COLORS.get(name, TEXT)}")
            self.phase_sub.setText("sieć neuronowa (TCN)")
        self.info.setText(distance)


# ---------------------------------------------------------------------------------------------- night


class NightAnalysisThread(QtCore.QThread):
    done = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, source: Path) -> None:
        super().__init__()
        self.source = source

    def run(self) -> None:
        try:
            from .a121_sleep import write_sleep_outputs
            from .cli import _default_sleep_outputs, _run_gated_sleep_analysis

            trend = self.source
            if not self.source.name.endswith("_gated_sleep_vitals.csv"):
                _, trend = _run_gated_sleep_analysis(self.source, SLEEP_PLOTS_DIR)
            _, phases_csv, score_json = _default_sleep_outputs(Path(trend))
            write_sleep_outputs(Path(trend), None, csv_output=phases_csv, score_output=score_json)
            self.done.emit(phases_csv)
        except Exception as exc:
            self.failed.emit(str(exc))


def score_path_for(phases_csv: Path) -> Path:
    return phases_csv.with_name(phases_csv.name.replace("_sleep_phases.csv", "_radar_sleep_score.json"))


def recent_nights(limit: int = 30) -> list[Path]:
    paths = [p for p in SLEEP_PLOTS_DIR.glob("*_sleep_phases.csv") if "garmin_overlay" not in p.name]
    return sorted(paths, key=lambda p: p.stat().st_mtime, reverse=True)[:limit]


def night_title(path: Path) -> str:
    name = path.name.replace("_sleep_phases.csv", "").replace("a121_sleep_", "")
    return name


def _minutes(value: Any) -> str:
    try:
        minutes = float(value)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(minutes):
        return "—"
    return f"{int(minutes // 60)} h {int(round(minutes % 60)):02d} min"


class NightReport(QtWidgets.QWidget):
    """Body movement, heart rate and breathing over one night, with the summary numbers on top.

    Sleep stages and a sleep score are not shown: without polysomnography they could not be checked (the watch used
    as the only reference agrees with polysomnography poorly itself).
    """

    def __init__(self) -> None:
        super().__init__()
        # One line of plain numbers: total sleep leads, the rest follow at a smaller size.
        cards = QtWidgets.QHBoxLayout()
        cards.setSpacing(48)
        c1, self.sleep_value, self.sleep_unit = metric("Sen", "", size=44)
        c2, self.eff_value, self.eff_unit = metric("Wydajność snu", "", size=30)
        c3, self.deep_value, self.deep_unit = metric("Oddech", "/ min", size=30)
        c4, self.hr_value, self.hr_unit = metric("Tętno spoczynkowe", "/ min", size=30)
        self.sleep_sub, self.eff_sub, self.deep_sub, self.hr_sub = (QtWidgets.QLabel("") for _ in range(4))
        for box, sub in ((c1, self.sleep_sub), (c2, self.eff_sub), (c3, self.deep_sub), (c4, self.hr_sub)):
            sub.setObjectName("muted")
            box.layout().addWidget(sub)
            cards.addWidget(box, 0, QtCore.Qt.AlignmentFlag.AlignBottom)
        cards.addStretch(1)
        self.eff_sub.setText("czas snu / czas w łóżku")

        axis = lambda: pg.DateAxisItem(orientation="bottom")  # noqa: E731
        self.stages = pg.PlotWidget(axisItems={"bottom": axis()})  # body movement (kept name: shared x axis)
        self.hr = pg.PlotWidget(axisItems={"bottom": axis()})
        self.rr = pg.PlotWidget(axisItems={"bottom": axis()})
        for plot, label in ((self.stages, "ruch [%]"), (self.hr, "tętno [/min]"), (self.rr, "oddech [/min]")):
            _style_plot(plot, label)
            plot.setMouseEnabled(x=True, y=False)
        for plot in (self.stages, self.hr):  # one time axis, under the last plot
            plot.getAxis("bottom").setStyle(showValues=False)
            plot.getAxis("bottom").setHeight(4)
        self.hr.setXLink(self.stages)
        self.rr.setXLink(self.stages)
        self.stages.setYRange(0, 100, padding=0.02)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        layout.addLayout(cards)
        layout.addSpacing(10)
        layout.addWidget(self.stages, 2)
        layout.addWidget(self.hr, 2)
        layout.addWidget(self.rr, 2)

    def show_night(self, phases_csv: Path) -> None:
        frame = pd.read_csv(phases_csv)
        times = pd.to_datetime(frame["clock_time"], errors="coerce")
        # Clock times are local wall-clock; a naive datetime's timestamp() reads it as local, as DateAxisItem shows it.
        t = np.array([ts.to_pydatetime().timestamp() if not pd.isna(ts) else np.nan for ts in times], dtype=float)
        movement = 100.0 * pd.to_numeric(frame.get("movement_fraction"), errors="coerce").to_numpy(dtype=float)
        for plot in (self.stages, self.hr, self.rr):
            plot.clear()
        step = float(np.nanmedian(np.diff(t))) if len(t) > 1 else 30.0
        ok = np.isfinite(t) & np.isfinite(movement)
        if ok.any():
            self.stages.addItem(pg.BarGraphItem(x0=t[ok], x1=t[ok] + step, y0=0, y1=movement[ok],
                                                brush=pg.mkBrush("#f97316"), pen=pg.mkPen(None)))
        hr = pd.to_numeric(frame.get("hr_bpm_connected", frame.get("hr_bpm")), errors="coerce").to_numpy(dtype=float)
        rr = pd.to_numeric(frame.get("rr_bpm_connected", frame.get("rr_bpm")), errors="coerce").to_numpy(dtype=float)
        self.hr.plot(t, hr, pen=pg.mkPen("#dc2626", width=2), connect="finite")
        self.rr.plot(t, rr, pen=pg.mkPen("#2563eb", width=2), connect="finite")
        if np.isfinite(t).any():
            self.stages.setXRange(np.nanmin(t), np.nanmax(t) + step, padding=0.01)
        for plot, values in ((self.hr, hr), (self.rr, rr)):
            if np.isfinite(values).any():
                lo, hi = np.nanpercentile(values, [1, 99])
                plot.setYRange(lo - 3, hi + 3, padding=0)

        score: dict[str, Any] = {}
        score_file = score_path_for(phases_csv)
        if score_file.exists():
            score = json.loads(score_file.read_text())
        self.sleep_value.setText(_minutes(score.get("total_sleep_minutes")))
        onset, wake = score.get("onset_time"), score.get("wake_time")
        self.sleep_sub.setText(f"{str(onset)[11:16]} – {str(wake)[11:16]}" if onset and wake else "")
        eff = score.get("sleep_efficiency_pct")
        self.eff_value.setText(f"{float(eff):.0f}%" if eff is not None else "—")
        breathing = rr[np.isfinite(rr)]
        self.deep_value.setText(f"{np.median(breathing):.0f}" if breathing.size else "—")
        self.deep_sub.setText("mediana z całej nocy" if breathing.size else "")
        resting = score.get("estimated_resting_hr_bpm")
        self.hr_value.setText(f"{float(resting):.0f}" if resting is not None else "—")


class NightTab(QtWidgets.QWidget):
    def __init__(self, window: "RespiWindow") -> None:
        super().__init__()
        self.window_ = window
        self.session: RadarSession | None = None
        self.thread: NightAnalysisThread | None = None

        self.start_btn = QtWidgets.QPushButton("Zacznij noc")
        self.start_btn.setMinimumWidth(160)
        self.start_btn.clicked.connect(self.toggle)
        self.open_btn = QtWidgets.QPushButton("Otwórz plik…")
        self.open_btn.setObjectName("secondary")
        self.open_btn.clicked.connect(self.open_file)
        self.nights = QtWidgets.QComboBox()
        self.nights.setMinimumWidth(320)
        self.nights.activated.connect(self._night_chosen)
        top = QtWidgets.QHBoxLayout()
        label = QtWidgets.QLabel("Poprzednie noce:")
        label.setObjectName("muted")
        top.addWidget(label)
        top.addWidget(self.nights)
        top.addWidget(self.open_btn)
        top.addStretch(1)
        top.addWidget(self.start_btn)

        self.status = QtWidgets.QLabel(
            "Przed snem naciśnij „Zacznij noc”. Radar ustaw 0,3–1 m od klatki piersiowej; Mac nie zaśnie w trakcie nagrania, "
            "ale nie zamykaj klapy. Rano naciśnij „Zakończ noc” – raport policzy się sam."
        )
        self.status.setObjectName("muted")
        self.status.setWordWrap(True)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setVisible(False)
        self.progress.setMaximumHeight(6)
        self.progress.setTextVisible(False)
        self.report = NightReport()
        self.report.setVisible(False)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(28, 22, 28, 18)
        layout.setSpacing(12)
        layout.addLayout(top)
        layout.addWidget(self.status)
        layout.addWidget(self.progress)
        layout.addWidget(self.report, 1)

        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self.tick)
        self.refresh_nights()

    @property
    def running(self) -> bool:
        return self.session is not None

    def refresh_nights(self, select: Path | None = None) -> None:
        self.nights.clear()
        self.nights.addItem("— wybierz —", None)
        for path in recent_nights():
            self.nights.addItem(night_title(path), str(path))
        if select is not None:
            index = self.nights.findData(str(select))
            if index >= 0:
                self.nights.setCurrentIndex(index)

    def _night_chosen(self, index: int) -> None:
        data = self.nights.itemData(index)
        if data:
            self.show_report(Path(data))

    def toggle(self) -> None:
        self.stop() if self.running else self.start()

    def start(self) -> None:
        settings = self.window_.settings
        path = RAW_A121_DIR / f"a121_sleep_noc-{datetime.now():%Y-%m-%d}_{_stamp()}.csv"
        session = RadarSession(settings.radar_config(night=True), path)
        self.window_.set_status("Łączenie z radarem…")
        QtWidgets.QApplication.processEvents()
        if not session.start(settings.port):
            self.window_.set_status("Brak połączenia")
            QtWidgets.QMessageBox.warning(self, "Radar", "Nie udało się połączyć z radarem A121. Sprawdź kabel USB albo port w Ustawieniach.")
            return
        self.session = session
        self.report.setVisible(False)
        self.start_btn.setText("Zakończ noc")
        self.start_btn.setObjectName("stop")
        self.start_btn.setStyle(self.start_btn.style())
        self.open_btn.setEnabled(False)
        self.nights.setEnabled(False)
        self.window_.session_started(self)
        self.window_.set_status("Nagrywanie nocy")
        self.timer.start()
        self.tick()

    def tick(self) -> None:
        if self.session is None:
            return
        if not self.session.running:
            self._say("Radar przestał wysyłać dane – kończę noc i zapisuję, co jest.")
            self.stop()
            return
        self.session.flush()
        elapsed = self.session.elapsed_s()
        selection = self.session.capture.snapshot_acconeer_selection()
        rr = selection.get("breathing_rate_bpm")
        target = selection.get("target_distance_m") or selection.get("presence_distance_m")
        parts = [f"Nagrywam od {int(elapsed // 3600)} h {int(elapsed % 3600 // 60):02d} min", f"{self.session.rows:,} ramek".replace(",", " ")]
        if target:
            parts.append(f"osoba w odległości {float(target):.2f} m")
        if rr:
            parts.append(f"oddech ok. {float(rr):.0f} / min")
        self._say(" · ".join(parts) + f"\nPlik: {self.session.csv_path}")

    def stop(self) -> None:
        if self.session is None:
            return
        self.timer.stop()
        path = self.session.stop()
        self.session = None
        self.start_btn.setText("Zacznij noc")
        self.start_btn.setObjectName("")
        self.start_btn.setStyle(self.start_btn.style())
        self.open_btn.setEnabled(True)
        self.nights.setEnabled(True)
        self.window_.session_stopped()
        if path is None:
            self._say("Nic nie nagrano.")
            self.window_.set_status("Gotowy")
            return
        self.analyse(path)

    def open_file(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Otwórz noc", str(RAW_A121_DIR), "Nagrania i wyniki (*.csv)"
        )
        if not path:
            return
        path = Path(path)
        if path.name.endswith("_sleep_phases.csv"):
            self.show_report(path)
        else:
            self.analyse(path)

    def analyse(self, source: Path) -> None:
        if self.thread is not None and self.thread.isRunning():
            return
        self._say(f"Liczę raport z {source.name}… Dla całej nocy to może potrwać kilka–kilkanaście minut.")
        self.window_.set_status("Analiza nocy")
        self.progress.setVisible(True)
        self.start_btn.setEnabled(False)
        self.open_btn.setEnabled(False)
        self.thread = NightAnalysisThread(source)
        self.thread.done.connect(self._analysed)
        self.thread.failed.connect(self._failed)
        self.thread.start(QtCore.QThread.LowPriority)

    def _finish_analysis(self) -> None:
        self.progress.setVisible(False)
        self.start_btn.setEnabled(True)
        self.open_btn.setEnabled(True)
        self.window_.set_status("Gotowy")

    def _analysed(self, phases_csv: Path) -> None:
        self._finish_analysis()
        self.refresh_nights(select=phases_csv)
        self.show_report(phases_csv)

    def _failed(self, message: str) -> None:
        self._finish_analysis()
        self._say(f"Analiza się nie udała: {message}")

    def _say(self, text: str) -> None:
        self.status.setText(text)
        self.status.setVisible(bool(text))

    def show_report(self, phases_csv: Path) -> None:
        try:
            self.report.show_night(phases_csv)
        except Exception as exc:
            self._say(f"Nie mogę pokazać raportu: {exc}")
            return
        index = self.nights.findData(str(phases_csv))
        if index >= 0:
            self.nights.setCurrentIndex(index)
        self._say("")
        self.report.setVisible(True)


# ---------------------------------------------------------------------------------------------- window


class RespiWindow(QtWidgets.QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Oddech i sen")
        self.resize(1100, 760)
        self.setStyleSheet(STYLE)
        self.settings = AppSettings.load()
        self.studio: QtWidgets.QMainWindow | None = None

        self.status = QtWidgets.QLabel("Gotowy")
        self.status.setObjectName("muted")
        settings_btn = QtWidgets.QPushButton("Ustawienia")
        settings_btn.setObjectName("secondary")
        settings_btn.clicked.connect(self.open_settings)
        self.settings_btn = settings_btn
        # Status and settings share the tab row, at its right end: no separate header bar.
        corner = QtWidgets.QWidget()
        header = QtWidgets.QHBoxLayout(corner)
        header.setContentsMargins(0, 0, 22, 0)
        header.setSpacing(14)
        header.addWidget(self.status)
        header.addWidget(settings_btn)

        self.live = LiveTab(self)
        self.night = NightTab(self)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self.live, "Na żywo")
        self.tabs.addTab(self.night, "Noc")
        self.tabs.setDocumentMode(True)
        self.tabs.setCornerWidget(corner, QtCore.Qt.Corner.TopRightCorner)

        root = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(root)
        layout.setContentsMargins(0, 14, 0, 0)
        layout.addWidget(self.tabs, 1)
        self.setCentralWidget(root)

    def set_status(self, text: str) -> None:
        self.status.setText(text)

    def session_started(self, owner: QtWidgets.QWidget) -> None:
        """One radar session at a time: lock the other tab and the settings."""

        self.settings_btn.setEnabled(False)
        for index in range(self.tabs.count()):
            self.tabs.setTabEnabled(index, self.tabs.widget(index) is owner)

    def session_stopped(self) -> None:
        self.settings_btn.setEnabled(True)
        for index in range(self.tabs.count()):
            self.tabs.setTabEnabled(index, True)

    def open_settings(self) -> None:
        dialog = SettingsDialog(self.settings, self)
        dialog.open_studio.connect(self.open_studio)
        dialog.exec()

    def open_studio(self) -> None:
        from .app import MainWindow

        if self.studio is None:
            self.studio = MainWindow(default_sensor="a121", default_port=self.settings.port or None)
        self.studio.show()
        self.studio.raise_()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802 - Qt API
        if self.night.running:
            answer = QtWidgets.QMessageBox.question(self, "Noc", "Trwa nagrywanie nocy. Zakończyć je i zamknąć?")
            if answer != QtWidgets.QMessageBox.Yes:
                event.ignore()
                return
        self.live.stop()
        if self.night.session is not None:
            self.night.timer.stop()
            self.night.session.stop()
        super().closeEvent(event)


def launch_simple_app() -> int:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    pg.setConfigOptions(antialias=True)
    window = RespiWindow()
    window.show()
    return app.exec()
