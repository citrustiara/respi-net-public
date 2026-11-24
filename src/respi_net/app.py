from __future__ import annotations

import csv
import json
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets
from scipy.signal import find_peaks, welch

from .a121 import A121_CAPTURE_COLUMNS, A121_COLUMNS, A121Config, A121Capture, parse_json_array
from .a121_breaths import default_breath_annotations_path, generate_a121_breath_annotations
from .chest_signal import A121_CHEST_SIGN, PHASE_TO_MM, a121_chest_signal
from .phase_baseline import FAST_BREATHING_HZ, FAST_DISPLAY_BAND_HZ, fast_breathing_hz, local_rate_hz
from .a121_vitals import (
    A121_RATE_WINDOW_S,
    A121_RESP_BAND_HZ,
    HEART_BAND_HZ,
    RESP_BAND_HZ,
    RESP_RATE_CONFIDENCE_MIN,
    A121LiveTraceProcessor,
    HeartRateKalmanTracker,
    analyze_a121_vitals,
    bandpass_filter,
    clean_signal,
)
from .imu import DEFAULT_IMU_BAUD, IMU_COLUMNS, LSM6DS3_CAPTURE_COLUMNS, BreathCapture
from .iphone_imu import IPhoneIMUBluetoothCapture
from .paths import (
    DATA_DIR,
    PROJECT_ROOT,
    RAW_A121_DIR,
    RAW_IMU_DIR,
    RAW_RADAR_DIR,
    resolve_recordings_db_path,
)
from .radar import DEFAULT_RADAR_BAUD, DOPPLER_HZ_PER_MPS, RADAR_COLUMNS, RadarCapture
from .serial_utils import list_serial_ports

DB_PATH = resolve_recordings_db_path()
# Shading of breathing phases on the live/history plots: inhale blue, exhale orange, hold violet, noise grey.
BREATH_PHASE_RGBA = {
    "inhale": (59, 130, 246, 36),
    "exhale": (249, 115, 22, 36),
    "hold": (139, 92, 246, 60),
    "noise": (156, 163, 175, 40),
}


class RecordingStore:
    """Small SQLite store for live sessions and their raw samples."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path is not None else resolve_recordings_db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def _init_schema(self) -> None:
        with self._connect() as db:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sensor TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    stopped_at TEXT,
                    csv_path TEXT,
                    sample_count INTEGER DEFAULT 0,
                    stats_json TEXT DEFAULT '{}'
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS radar_samples (
                    session_id INTEGER NOT NULL,
                    timestamp_ms REAL NOT NULL,
                    raw_adc REAL NOT NULL,
                    voltage_mv REAL NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(id)
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS imu_samples (
                    session_id INTEGER NOT NULL,
                    time_ms REAL NOT NULL,
                    ax REAL NOT NULL,
                    ay REAL NOT NULL,
                    az REAL NOT NULL,
                    gx REAL NOT NULL,
                    gy REAL NOT NULL,
                    gz REAL NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(id)
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS a121_samples (
                    session_id INTEGER NOT NULL,
                    timestamp_ms REAL NOT NULL,
                    frame INTEGER NOT NULL,
                    peak_distance_m REAL NOT NULL,
                    peak_amplitude REAL NOT NULL,
                    peak_phase_rad REAL NOT NULL,
                    mean_amplitude REAL NOT NULL,
                    distances_m TEXT NOT NULL,
                    amplitude TEXT NOT NULL,
                    phase TEXT NOT NULL,
                    real TEXT NOT NULL,
                    imag TEXT NOT NULL,
                    acconeer_app_state TEXT,
                    acconeer_presence_detected INTEGER,
                    acconeer_presence_distance_m REAL,
                    acconeer_target_distance_m REAL,
                    acconeer_range_start_index INTEGER,
                    acconeer_range_end_index INTEGER,
                    acconeer_range_start_m REAL,
                    acconeer_range_end_m REAL,
                    acconeer_breathing_rate_bpm REAL,
                    FOREIGN KEY(session_id) REFERENCES sessions(id)
                )
                """
            )
            existing_a121_cols = {row[1] for row in db.execute("PRAGMA table_info(a121_samples)").fetchall()}
            for column_name, column_type in {
                "acconeer_app_state": "TEXT",
                "acconeer_presence_detected": "INTEGER",
                "acconeer_presence_distance_m": "REAL",
                "acconeer_target_distance_m": "REAL",
                "acconeer_range_start_index": "INTEGER",
                "acconeer_range_end_index": "INTEGER",
                "acconeer_range_start_m": "REAL",
                "acconeer_range_end_m": "REAL",
                "acconeer_breathing_rate_bpm": "REAL",
            }.items():
                if column_name not in existing_a121_cols:
                    db.execute(f"ALTER TABLE a121_samples ADD COLUMN {column_name} {column_type}")
            db.execute("CREATE INDEX IF NOT EXISTS idx_radar_session ON radar_samples(session_id)")
            db.execute("CREATE INDEX IF NOT EXISTS idx_imu_session ON imu_samples(session_id)")
            db.execute("CREATE INDEX IF NOT EXISTS idx_a121_session ON a121_samples(session_id)")

    def create_session(self, sensor: str, csv_path: Path | None) -> int:
        with self._connect() as db:
            cur = db.execute(
                "INSERT INTO sessions(sensor, started_at, csv_path) VALUES (?, ?, ?)",
                (sensor, datetime.now().isoformat(timespec="seconds"), str(csv_path) if csv_path else None),
            )
            return int(cur.lastrowid)

    def append_samples(self, sensor: str, session_id: int, rows: list[list[Any]]) -> None:
        if not rows:
            return
        with self._connect() as db:
            if sensor == "radar":
                db.executemany(
                    "INSERT INTO radar_samples(session_id, timestamp_ms, raw_adc, voltage_mv) VALUES (?, ?, ?, ?)",
                    [(session_id, row[0], row[1], row[2]) for row in rows],
                )
            elif sensor == "a121":
                normalized_rows = [
                    (list(row) + [None] * max(0, len(A121_CAPTURE_COLUMNS) - len(row)))[: len(A121_CAPTURE_COLUMNS)]
                    for row in rows
                ]
                db.executemany(
                    """
                    INSERT INTO a121_samples(
                        session_id, timestamp_ms, frame, peak_distance_m, peak_amplitude,
                        peak_phase_rad, mean_amplitude, distances_m, amplitude, phase, real, imag,
                        acconeer_app_state, acconeer_presence_detected,
                        acconeer_presence_distance_m, acconeer_target_distance_m,
                        acconeer_range_start_index, acconeer_range_end_index,
                        acconeer_range_start_m, acconeer_range_end_m,
                        acconeer_breathing_rate_bpm
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [(session_id, *row) for row in normalized_rows],
                )
            else:
                db.executemany(
                    """
                    INSERT INTO imu_samples(session_id, time_ms, ax, ay, az, gx, gy, gz)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [(session_id, *row) for row in rows],
                )

    def finish_session(self, session_id: int, sample_count: int, stats: dict[str, float | str]) -> None:
        with self._connect() as db:
            db.execute(
                "UPDATE sessions SET stopped_at = ?, sample_count = ?, stats_json = ? WHERE id = ?",
                (datetime.now().isoformat(timespec="seconds"), sample_count, json.dumps(stats), session_id),
            )

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._connect() as db:
            db.row_factory = sqlite3.Row
            rows = db.execute(
                "SELECT id, sensor, started_at, stopped_at, csv_path, sample_count, stats_json "
                "FROM sessions ORDER BY id DESC LIMIT 500"
            ).fetchall()
        return [dict(row) for row in rows]

    def load_session(self, session_id: int, sensor: str) -> pd.DataFrame:
        with self._connect() as db:
            if sensor == "radar":
                return pd.read_sql_query(
                    "SELECT timestamp_ms AS Timestamp_ms, raw_adc AS RawADC, voltage_mv AS Voltage_mV "
                    "FROM radar_samples WHERE session_id = ? ORDER BY rowid",
                    db,
                    params=(session_id,),
                )
            if sensor == "a121":
                return pd.read_sql_query(
                    """
                    SELECT timestamp_ms AS Timestamp_ms, frame AS Frame,
                           peak_distance_m AS PeakDistance_m, peak_amplitude AS PeakAmplitude,
                           peak_phase_rad AS PeakPhase_rad, mean_amplitude AS MeanAmplitude,
                           distances_m AS Distances_m, amplitude AS Amplitude,
                           phase AS Phase, real AS Real, imag AS Imag,
                           acconeer_app_state AS AcconeerAppState,
                           acconeer_presence_detected AS AcconeerPresenceDetected,
                           acconeer_presence_distance_m AS AcconeerPresenceDistance_m,
                           acconeer_target_distance_m AS AcconeerTargetDistance_m,
                           acconeer_range_start_index AS AcconeerRangeStartIndex,
                           acconeer_range_end_index AS AcconeerRangeEndIndex,
                           acconeer_range_start_m AS AcconeerRangeStart_m,
                           acconeer_range_end_m AS AcconeerRangeEnd_m,
                           acconeer_breathing_rate_bpm AS AcconeerBreathingRate_BPM
                    FROM a121_samples WHERE session_id = ? ORDER BY rowid
                    """,
                    db,
                    params=(session_id,),
                )
            return pd.read_sql_query(
                "SELECT time_ms AS Time_ms, ax, ay, az, gx, gy, gz FROM imu_samples "
                "WHERE session_id = ? ORDER BY rowid",
                db,
                params=(session_id,),
            )


def _sample_rate(times_ms: np.ndarray, default: float) -> float:
    if len(times_ms) < 2:
        return default
    diffs = np.diff(times_ms) / 1000.0
    diffs = diffs[diffs > 0]
    return float(1.0 / np.mean(diffs)) if len(diffs) else default


def _radar_stats(df: pd.DataFrame) -> dict[str, float]:
    if df.empty:
        return {"sample_rate_hz": 0.0, "peak_hz": 0.0, "resp_bpm": 0.0, "speed_mps": 0.0}
    fs = _sample_rate(df["Timestamp_ms"].to_numpy(dtype=float), 500.0)
    voltage = df["Voltage_mV"].to_numpy(dtype=float)
    peak_hz = 0.0
    resp_bpm = 0.0
    if len(voltage) > 32:
        window = voltage[-4096:] if len(voltage) > 4096 else voltage
        window = (window - np.mean(window)) * np.hanning(len(window))
        spectrum = np.abs(np.fft.rfft(window))
        freqs = np.fft.rfftfreq(len(window), d=1.0 / max(fs, 1e-9))
        valid = freqs >= 0.05
        if np.any(valid):
            idx = int(np.argmax(spectrum[valid]))
            peak_hz = float(freqs[valid][idx])
        resp_valid = (freqs >= 0.1) & (freqs <= 0.6)
        if np.any(resp_valid):
            idx = int(np.argmax(spectrum[resp_valid]))
            resp_bpm = float(freqs[resp_valid][idx] * 60.0)
    return {"sample_rate_hz": fs, "peak_hz": peak_hz, "resp_bpm": resp_bpm, "speed_mps": peak_hz / DOPPLER_HZ_PER_MPS}


def _a121_stats(df: pd.DataFrame) -> dict[str, float]:
    analysis = analyze_a121_vitals(df, max_frames=1200)
    return {
        "sample_rate_hz": analysis.sample_rate_hz,
        "peak_distance_m": analysis.peak_distance_m,
        "peak_amplitude": analysis.peak_amplitude,
        "mean_amplitude": analysis.mean_amplitude,
        "target_distance_m": analysis.target_distance_m,
        "gate_min_m": analysis.gate_min_m,
        "gate_max_m": analysis.gate_max_m,
        "presence_score": analysis.presence_score,
        "present": 1.0 if analysis.present else 0.0,
        "resp_bpm": analysis.resp_bpm,
        "heart_bpm": analysis.heart_bpm,
    }


def _imu_stats(df: pd.DataFrame) -> dict[str, float]:
    if df.empty:
        return {"sample_rate_hz": 0.0, "accel_rms_g": 0.0, "gyro_rms_dps": 0.0, "resp_bpm": 0.0, "heart_bpm": 0.0}
    fs = _sample_rate(df["Time_ms"].to_numpy(dtype=float), 100.0)
    accel = df[["ax", "ay", "az"]].to_numpy(dtype=float)
    gyro = df[["gx", "gy", "gz"]].to_numpy(dtype=float)
    accel_mag = np.linalg.norm(accel, axis=1)
    gyro_mag = np.linalg.norm(gyro, axis=1)
    resp_bpm = 0.0
    heart_bpm = 0.0
    if len(accel_mag) > 32:
        signal = (accel_mag - np.mean(accel_mag)) * np.hanning(len(accel_mag))
        spectrum = np.abs(np.fft.rfft(signal))
        freqs = np.fft.rfftfreq(len(signal), d=1.0 / max(fs, 1e-9))
        resp_valid = (freqs >= 0.1) & (freqs <= 0.6)
        heart_valid = (freqs >= 0.65) & (freqs <= 4.0)
        if np.any(resp_valid):
            resp_bpm = float(freqs[resp_valid][int(np.argmax(spectrum[resp_valid]))] * 60.0)
        if np.any(heart_valid):
            heart_bpm = float(freqs[heart_valid][int(np.argmax(spectrum[heart_valid]))] * 60.0)
    return {
        "sample_rate_hz": fs,
        "accel_rms_g": float(np.sqrt(np.mean(np.square(accel_mag)))) if len(accel_mag) else 0.0,
        "gyro_rms_dps": float(np.sqrt(np.mean(np.square(gyro_mag)))) if len(gyro_mag) else 0.0,
        "resp_bpm": resp_bpm,
        "heart_bpm": heart_bpm,
    }


def _detect_sensor(df: pd.DataFrame) -> str:
    if all(col in df.columns for col in RADAR_COLUMNS):
        return "radar"
    if all(col in df.columns for col in A121_COLUMNS):
        return "a121"
    if all(col in df.columns for col in IMU_COLUMNS):
        return "imu"
    raise ValueError("CSV does not contain recognized HB100 radar, A121 radar, or IMU columns.")


class HzBpmAxisItem(pg.AxisItem):
    """Bottom axis that shows frequency in Hz with BPM equivalent on each tick."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.enableAutoSIPrefix(False)

    def tickStrings(self, values: list[float], scale: float, spacing: float) -> list[str]:
        strings: list[str] = []
        for v in values:
            hz = float(v) * scale
            bpm = hz * 60.0
            if abs(hz) < 1e-9:
                strings.append("0")
            else:
                strings.append(f"{hz:.2f}\n{bpm:.0f} BPM")
        return strings


class A121AnalysisThread(QtCore.QThread):
    analysis_completed = QtCore.Signal(int, object)

    def __init__(
        self,
        request_id: int,
        rows: list[list[Any]],
        cutoff_ms: float,
        gate_half_width: float,
        target_distance_m: float | None,
        heart_prior_hz: float | None,
        heart_prior_std_hz: float | None,
        use_gating: bool,
        auto_gate: bool,
        heart_window_s: float | None,
    ) -> None:
        super().__init__()
        self.request_id = request_id
        self.rows = rows
        self.cutoff_ms = cutoff_ms
        self.gate_half_width = gate_half_width
        self.target_distance_m = target_distance_m
        self.heart_prior_hz = heart_prior_hz
        self.heart_prior_std_hz = heart_prior_std_hz
        self.use_gating = use_gating
        self.auto_gate = auto_gate
        self.heart_window_s = heart_window_s

    def run(self) -> None:
        try:
            analysis_rows = [row for row in self.rows if float(row[0]) >= self.cutoff_ms]
            if not analysis_rows and self.rows:
                analysis_rows = [self.rows[-1]]
            columns = A121_CAPTURE_COLUMNS if analysis_rows and len(analysis_rows[0]) >= len(A121_CAPTURE_COLUMNS) else A121_COLUMNS
            df = pd.DataFrame(analysis_rows, columns=columns)
            analysis = analyze_a121_vitals(
                df,
                auto_gate=self.auto_gate,
                gate_half_width_m=self.gate_half_width,
                max_frames=len(df),
                target_distance_m=self.target_distance_m,
                heart_prior_hz=self.heart_prior_hz,
                heart_prior_std_hz=self.heart_prior_std_hz,
                use_gating=self.use_gating,
                heart_window_s=self.heart_window_s,
            )
            self.analysis_completed.emit(self.request_id, analysis)
        except Exception as exc:
            print(f"A121 analysis failed: {exc}", file=sys.stderr)


class A121SignalTestWindow(QtWidgets.QWidget):
    """Small utility window for comparing A121 peak signal strength setups."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowFlag(QtCore.Qt.WindowType.Window, True)
        self.setWindowTitle("A121 max amplitude / distance test")
        self.resize(420, 260)
        self.active = False
        self.start_ms: float | None = None
        self.samples: list[tuple[float, float]] = []

        layout = QtWidgets.QVBoxLayout(self)
        self.current_label = QtWidgets.QLabel("Current peak: waiting for A121 samples…")
        self.current_label.setStyleSheet("font-size: 16px; font-weight: 600;")
        layout.addWidget(self.current_label)

        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Test duration"))
        self.duration_spin = QtWidgets.QDoubleSpinBox()
        self.duration_spin.setRange(1.0, 120.0)
        self.duration_spin.setDecimals(1)
        self.duration_spin.setValue(10.0)
        self.duration_spin.setSuffix(" s")
        row.addWidget(self.duration_spin, 1)
        self.start_btn = QtWidgets.QPushButton("Start test")
        self.start_btn.clicked.connect(self.start_test)
        row.addWidget(self.start_btn)
        layout.addLayout(row)

        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        layout.addWidget(self.progress)

        self.result_label = QtWidgets.QLabel("Run a test to average the max amplitude and its distance.")
        self.result_label.setWordWrap(True)
        layout.addWidget(self.result_label)
        layout.addStretch(1)

    def start_test(self) -> None:
        self.active = True
        self.start_ms = None
        self.samples = []
        self.progress.setValue(0)
        self.result_label.setText(f"Collecting for {self.duration_spin.value():.1f} s…")

    def update_sample(self, timestamp_ms: float, peak_distance_m: float, peak_amplitude: float) -> None:
        if not (np.isfinite(timestamp_ms) and np.isfinite(peak_distance_m) and np.isfinite(peak_amplitude)):
            return
        self.current_label.setText(f"Current peak: amp {peak_amplitude:.1f} at {peak_distance_m:.3f} m")
        if not self.active:
            return
        if self.start_ms is None:
            self.start_ms = float(timestamp_ms)
        elapsed_s = max(0.0, (float(timestamp_ms) - self.start_ms) / 1000.0)
        duration_s = float(self.duration_spin.value())
        self.samples.append((float(peak_amplitude), float(peak_distance_m)))
        self.progress.setValue(int(np.clip(100.0 * elapsed_s / max(duration_s, 1e-9), 0.0, 100.0)))
        if elapsed_s >= duration_s:
            self.finish_test()

    def finish_test(self) -> None:
        self.active = False
        self.progress.setValue(100)
        if not self.samples:
            self.result_label.setText("No valid A121 peak samples were collected.")
            return
        samples = np.asarray(self.samples, dtype=float)
        amp = samples[:, 0]
        dist = samples[:, 1]
        self.result_label.setText(
            f"Result over {len(samples)} frames:\n"
            f"Avg max amplitude: {float(np.mean(amp)):.1f}  (std {float(np.std(amp)):.1f})\n"
            f"Avg distance of max amplitude: {float(np.mean(dist)):.3f} m  (std {float(np.std(dist)):.3f} m)"
        )


class MainWindow(QtWidgets.QMainWindow):
    def __init__(
        self,
        default_sensor: str = "radar",
        default_port: str | None = None,
        default_baud: int | None = None,
    ) -> None:
        super().__init__()
        pg.setConfigOptions(antialias=False, background="#111827", foreground="#e5e7eb")
        self.setWindowTitle("RespiNet Sensor Studio")
        self.resize(1600, 1000)
        self.setMinimumSize(1350, 860)
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background: #0b1220; color: #e5e7eb; }
            QFrame { background: #111827; border: 1px solid #263244; border-radius: 10px; }
            QLabel { color: #e5e7eb; border: 0; background: transparent; }
            QCheckBox { background: transparent; }
            QScrollArea#sidePanelScroll { border: 0; background: transparent; }
            QScrollBar:vertical { background: #0b1220; width: 10px; margin: 0; border: 0; }
            QScrollBar::handle:vertical { background: #334155; border-radius: 5px; min-height: 30px; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: none; }
            QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit, QTableWidget {
                background: #0f172a; color: #e5e7eb; border: 1px solid #334155; border-radius: 6px; padding: 4px;
            }
            QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox { min-height: 22px; }
            QPushButton { background: #1d4ed8; color: white; border: 0; border-radius: 7px; padding: 8px; font-weight: 600; }
            QPushButton:hover { background: #2563eb; }
            QPushButton:disabled { background: #374151; color: #9ca3af; }
            QTabWidget::pane { border: 1px solid #263244; border-radius: 8px; }
            QTabBar::tab { background: #111827; color: #cbd5e1; padding: 8px 14px; border-top-left-radius: 7px; border-top-right-radius: 7px; }
            QTabBar::tab:selected { background: #1e293b; color: #ffffff; }
            """
        )
        self.default_sensor = default_sensor.lower().replace("-", "_")
        self.default_port = default_port
        self.baud_follows_sensor = default_baud is None
        automatic_baud = DEFAULT_RADAR_BAUD if self.default_sensor == "radar" else DEFAULT_IMU_BAUD
        self.default_baud = int(default_baud) if default_baud is not None else automatic_baud

        self.store = RecordingStore()
        self.capture: RadarCapture | A121Capture | BreathCapture | IPhoneIMUBluetoothCapture | None = None
        self.active_sensor = "radar"
        self.session_id: int | None = None
        self.persisted_index = 0
        self.csv_file: Any | None = None
        self.csv_writer: csv.writer | None = None
        self.csv_path: Path | None = None
        self.last_persist_monotonic = 0.0
        self.persist_interval_s = 0.75
        self.last_a121_analysis_monotonic = 0.0
        self.cached_a121_analysis: Any | None = None
        self.a121_gate_center_m: float | None = None
        self.a121_heart_tracker = HeartRateKalmanTracker()
        self.a121_live_trace = A121LiveTraceProcessor()
        self.a121_phase_track: Any = None  # LivePhaseTrack, built on first use (loads torch and the model)
        self.a121_phase_track_error = ""
        self.last_a121_tracker_update_monotonic = 0.0
        self.a121_analysis_thread = None
        self.a121_analysis_request_id = 0
        self.a121_analysis_interval_s = 1.0
        self.a121_resp_display_hz = 0.0
        self.a121_resp_pending_hz = 0.0
        self.a121_resp_pending_count = 0
        self.a121_resp_missed_count = 0
        self.a121_fast_resp_hz = 0.0
        self.a121_signal_window: A121SignalTestWindow | None = None
        self.a121_live_breath_items: list[Any] = []
        self.a121_history_breath_items: list[Any] = []

        self._build_ui()
        self._build_menu()
        self._refresh_ports()
        self._apply_startup_defaults()
        self._refresh_recordings()

        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(50)
        self.timer.timeout.connect(self._tick)

    def _build_ui(self) -> None:
        root = QtWidgets.QWidget()
        root_layout = QtWidgets.QHBoxLayout(root)
        root_layout.setContentsMargins(10, 10, 10, 10)

        side = QtWidgets.QFrame()
        side.setMinimumWidth(520)
        side.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        side_layout = QtWidgets.QVBoxLayout(side)

        title = QtWidgets.QLabel("RespiNet Studio")
        title.setStyleSheet("font-size: 22px; font-weight: 700;")
        side_layout.addWidget(title)

        form = QtWidgets.QFormLayout()
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.DontWrapRows)
        form.setHorizontalSpacing(14)
        form.setLabelAlignment(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter)
        self.sensor_combo = QtWidgets.QComboBox()
        self.sensor_combo.addItems(["HB100 Radar", "A121 Radar", "IMU", "iPhone IMU (BLE)"])
        self.sensor_combo.currentTextChanged.connect(self._sensor_changed)
        form.addRow("Sensor", self.sensor_combo)

        port_row = QtWidgets.QHBoxLayout()
        self.port_combo = QtWidgets.QComboBox()
        self.refresh_ports_btn = QtWidgets.QPushButton("↻")
        self.refresh_ports_btn.setFixedWidth(34)
        self.refresh_ports_btn.clicked.connect(self._refresh_ports)
        port_row.addWidget(self.port_combo, 1)
        port_row.addWidget(self.refresh_ports_btn)
        form.addRow("Port", port_row)

        self.baud_spin = QtWidgets.QSpinBox()
        self.baud_spin.setRange(9600, 2_000_000)
        self.baud_spin.setValue(self.default_baud)
        self.baud_spin.setSingleStep(115200)
        self.baud_spin.setMinimumWidth(220)
        form.addRow("Baud", self.baud_spin)

        self.storage_combo = QtWidgets.QComboBox()
        self.storage_combo.addItems(["CSV + SQLite", "CSV only", "SQLite only"])
        form.addRow("Record to", self.storage_combo)

        self.window_spin = QtWidgets.QSpinBox()
        self.window_spin.setRange(2, 120)
        self.window_spin.setValue(30)
        self.window_spin.setSuffix(" s")
        self.window_spin.setMinimumWidth(220)
        self.window_spin.valueChanged.connect(lambda _value: self._invalidate_a121_analysis())
        form.addRow("Live window", self.window_spin)

        self.a121_hr_window_spin = QtWidgets.QSpinBox()
        self.a121_hr_window_spin.setRange(10, 120)
        self.a121_hr_window_spin.setSingleStep(2)
        self.a121_hr_window_spin.setValue(30)
        self.a121_hr_window_spin.setSuffix(" s")
        self.a121_hr_window_spin.setMinimumWidth(220)
        self.a121_hr_window_spin.setToolTip(
            "Seconds of recent A121 samples passed to the heart-rate analyzer. "
            "Use 12/20/30 s to trade faster response against frequency resolution."
        )
        self.a121_hr_window_spin.valueChanged.connect(lambda _value: self._invalidate_a121_analysis(reset_tracker=True))
        form.addRow("A121 HR analyzer window", self.a121_hr_window_spin)

        self.a121_analysis_refresh_spin = QtWidgets.QDoubleSpinBox()
        self.a121_analysis_refresh_spin.setRange(0.20, 30.00)
        self.a121_analysis_refresh_spin.setDecimals(1)
        self.a121_analysis_refresh_spin.setSingleStep(0.5)
        self.a121_analysis_refresh_spin.setValue(1.0)
        self.a121_analysis_refresh_spin.setSuffix(" s")
        self.a121_analysis_refresh_spin.setMinimumWidth(220)
        self.a121_analysis_refresh_spin.setToolTip(
            "How often the A121 sliding-window HR/RR analyzer refreshes. "
            "Set 5.0 s to update rates every 5 seconds."
        )
        self.a121_analysis_refresh_spin.valueChanged.connect(self._set_a121_analysis_refresh_interval)
        form.addRow("A121 analyzer refresh", self.a121_analysis_refresh_spin)

        self.view_combo = QtWidgets.QComboBox()
        self.view_combo.addItems(["Network input (chest)", "Rate FFT", "Raw signal"])
        self.view_combo.currentTextChanged.connect(self._configure_live_plots)
        form.addRow("View", self.view_combo)

        self.a121_use_gating_check = QtWidgets.QCheckBox("use Acconeer presence-distance selection")
        self.a121_use_gating_check.setChecked(True)
        self.a121_use_gating_check.toggled.connect(self._configure_gating_ui)
        form.addRow("A121 target selection", self.a121_use_gating_check)

        self.a121_show_gate_check = QtWidgets.QCheckBox("show selected range on graph")
        self.a121_show_gate_check.setChecked(False)
        form.addRow("A121 gate display", self.a121_show_gate_check)

        # Off by default and kept out of the side panel (View menu): the simple peak/trough rule
        # mislabels holds, which is what the phase network is for.
        self.a121_auto_breath_check = QtWidgets.QCheckBox("auto classify inhale/exhale", self)
        self.a121_auto_breath_check.hide()
        self.a121_auto_breath_check.setChecked(self._menu_checked("a121_breath_shading_action"))
        self.a121_auto_breath_check.setToolTip(
            "Automatically mark inhale/exhale phases on A121 respiration plots and save a "
            "*_breath_annotations.csv sidecar for CSV recordings."
        )

        self.a121_auto_gate_check = QtWidgets.QCheckBox("Acconeer app-state reacquisition")
        self.a121_auto_gate_check.setChecked(True)
        self.a121_auto_gate_check.setEnabled(False)
        form.addRow("A121 reacquire", self.a121_auto_gate_check)

        self.a121_gate_spin = QtWidgets.QDoubleSpinBox()
        self.a121_gate_spin.setRange(0.02, 1.00)
        self.a121_gate_spin.setDecimals(2)
        self.a121_gate_spin.setSingleStep(0.01)
        self.a121_gate_spin.setValue(0.05)
        self.a121_gate_spin.setSuffix(" m")
        self.a121_gate_spin.setMinimumWidth(220)
        self.a121_gate_spin.valueChanged.connect(lambda _value: self._invalidate_a121_analysis(reset_tracker=True))
        form.addRow("Offline/fallback gate", self.a121_gate_spin)

        self.a121_start_spin = QtWidgets.QDoubleSpinBox()
        self.a121_start_spin.setRange(0.03, 10.0)
        self.a121_start_spin.setDecimals(2)
        self.a121_start_spin.setSingleStep(0.05)
        self.a121_start_spin.setValue(0.20)
        self.a121_start_spin.setSuffix(" m")
        self.a121_start_spin.setMinimumWidth(220)
        form.addRow("A121 start", self.a121_start_spin)

        self.a121_end_spin = QtWidgets.QDoubleSpinBox()
        self.a121_end_spin.setRange(0.05, 10.0)
        self.a121_end_spin.setDecimals(2)
        self.a121_end_spin.setSingleStep(0.05)
        self.a121_end_spin.setValue(1.00)
        self.a121_end_spin.setSuffix(" m")
        self.a121_end_spin.setMinimumWidth(220)
        form.addRow("A121 end", self.a121_end_spin)

        self.a121_profile_combo = QtWidgets.QComboBox()
        self.a121_profile_combo.addItems(["1", "2", "3", "4", "5"])
        self.a121_profile_combo.setCurrentText("3")
        form.addRow("A121 profile", self.a121_profile_combo)

        self.a121_hwaas_spin = QtWidgets.QSpinBox()
        self.a121_hwaas_spin.setRange(1, 511)
        self.a121_hwaas_spin.setValue(32)
        self.a121_hwaas_spin.setMinimumWidth(220)
        form.addRow("A121 HWAAS", self.a121_hwaas_spin)

        self.a121_sweeps_spin = QtWidgets.QSpinBox()
        self.a121_sweeps_spin.setRange(1, 128)
        self.a121_sweeps_spin.setValue(16)
        self.a121_sweeps_spin.setMinimumWidth(220)
        form.addRow("A121 sweeps", self.a121_sweeps_spin)

        self.a121_frame_rate_spin = QtWidgets.QDoubleSpinBox()
        self.a121_frame_rate_spin.setRange(5.0, 100.0)
        self.a121_frame_rate_spin.setDecimals(1)
        self.a121_frame_rate_spin.setSingleStep(5.0)
        self.a121_frame_rate_spin.setValue(20.0)
        self.a121_frame_rate_spin.setSuffix(" Hz")
        self.a121_frame_rate_spin.setMinimumWidth(220)
        form.addRow("A121 fps", self.a121_frame_rate_spin)

        self.a121_signal_test_btn = QtWidgets.QPushButton("Open max-signal test")
        self.a121_signal_test_btn.clicked.connect(self._show_a121_signal_test_window)
        form.addRow("A121 signal test", self.a121_signal_test_btn)
        side_layout.addLayout(form)

        self.start_btn = QtWidgets.QPushButton("Start recording")
        self.start_btn.setIcon(self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_MediaPlay))
        self.start_btn.clicked.connect(self._start_recording)
        self.stop_btn = QtWidgets.QPushButton("Stop")
        self.stop_btn.setIcon(self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_MediaStop))
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._stop_recording)
        side_layout.addWidget(self.start_btn)
        side_layout.addWidget(self.stop_btn)

        self.status_label = QtWidgets.QLabel("Idle")
        self.status_label.setWordWrap(True)
        side_layout.addWidget(self.status_label)

        self.stats_box = QtWidgets.QTextEdit()
        self.stats_box.setReadOnly(True)
        self.stats_box.setMinimumHeight(160)
        self.stats_box.setText("Live stats will appear here.")
        side_layout.addWidget(self.stats_box)
        side_layout.addStretch(1)

        hint = QtWidgets.QLabel("Graph controls:\n• drag to pan\n• mouse wheel to zoom\n• right-click for plot menu")
        hint.setStyleSheet("color: #9ca3af;")
        side_layout.addWidget(hint)

        self.tabs = QtWidgets.QTabWidget()
        self.live_tab = QtWidgets.QWidget()
        live_layout = QtWidgets.QVBoxLayout(self.live_tab)
        self.live_graph = pg.GraphicsLayoutWidget()
        self.live_plot_a = self.live_graph.addPlot(row=0, col=0)
        self.live_plot_b = self.live_graph.addPlot(row=1, col=0)
        self.live_plot_c = self.live_graph.addPlot(row=2, col=0)
        # Chest motion gets the most height; the range profile and the velocity strip less.
        for row, stretch in ((0, 3), (1, 5), (2, 2)):
            self.live_graph.ci.layout.setRowStretchFactor(row, stretch)
        live_layout.addWidget(self.live_graph)
        self.tabs.addTab(self.live_tab, "Live")

        self.history_tab = QtWidgets.QWidget()
        hist_layout = QtWidgets.QHBoxLayout(self.history_tab)
        left_hist = QtWidgets.QVBoxLayout()
        self.recording_table = QtWidgets.QTableWidget(0, 5)
        self.recording_table.setHorizontalHeaderLabels(["Source", "Sensor", "Started/File", "Samples", "Path/ID"])
        self.recording_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.recording_table.horizontalHeader().setStretchLastSection(True)
        self.recording_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.recording_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.recording_table.doubleClicked.connect(self._open_selected_recording)
        # The path is in each row's tooltip; hiding the column leaves room for the label.
        self.recording_table.setColumnHidden(4, True)
        left_hist.addWidget(self.recording_table)
        btn_row = QtWidgets.QHBoxLayout()
        self.open_btn = QtWidgets.QPushButton("Open")
        self.open_btn.clicked.connect(self._open_selected_recording)
        self.refresh_recordings_btn = QtWidgets.QPushButton("Refresh")
        self.refresh_recordings_btn.clicked.connect(self._refresh_recordings)
        self.open_file_btn = QtWidgets.QPushButton("Open CSV…")
        self.open_file_btn.clicked.connect(self._open_csv_dialog)
        btn_row.addWidget(self.open_btn)
        btn_row.addWidget(self.refresh_recordings_btn)
        btn_row.addWidget(self.open_file_btn)
        left_hist.addLayout(btn_row)
        hist_layout.addLayout(left_hist, 2)

        right_hist = QtWidgets.QVBoxLayout()
        self.history_graph = pg.GraphicsLayoutWidget()
        self.history_plot_a = self.history_graph.addPlot(row=0, col=0)
        self.history_plot_b = self.history_graph.addPlot(row=1, col=0)
        self.history_plot_c = self.history_graph.addPlot(row=2, col=0)
        right_hist.addWidget(self.history_graph, 4)
        self.history_stats = QtWidgets.QTextEdit()
        self.history_stats.setReadOnly(True)
        self.history_stats.setMaximumHeight(150)
        right_hist.addWidget(self.history_stats)
        hist_layout.addLayout(right_hist, 3)
        self.tabs.addTab(self.history_tab, "Recordings")

        # A short window scrolls the controls instead of squeezing every row until its text is cut.
        side_scroll = QtWidgets.QScrollArea()
        side_scroll.setObjectName("sidePanelScroll")
        side_scroll.setWidget(side)
        side_scroll.setWidgetResizable(True)
        side_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        side_scroll.setFixedWidth(540)
        root_layout.addWidget(side_scroll)
        root_layout.addWidget(self.tabs, 1)
        self.setCentralWidget(root)
        self._configure_live_plots()
        self._configure_gating_ui()

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("File")
        open_csv = QtGui.QAction("Open CSV…", self)
        open_csv.triggered.connect(self._open_csv_dialog)
        file_menu.addAction(open_csv)
        file_menu.addSeparator()
        exit_action = QtGui.QAction("Exit", self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        capture_menu = self.menuBar().addMenu("Capture")
        start_action = QtGui.QAction("Start", self)
        start_action.triggered.connect(self._start_recording)
        capture_menu.addAction(start_action)
        stop_action = QtGui.QAction("Stop", self)
        stop_action.triggered.connect(self._stop_recording)
        capture_menu.addAction(stop_action)

        view_menu = self.menuBar().addMenu("View")
        refresh_ports = QtGui.QAction("Refresh ports", self)
        refresh_ports.triggered.connect(self._refresh_ports)
        view_menu.addAction(refresh_ports)
        refresh_recordings = QtGui.QAction("Refresh recordings", self)
        refresh_recordings.triggered.connect(self._refresh_recordings)
        view_menu.addAction(refresh_recordings)
        view_menu.addSeparator()
        # Tucked away on purpose: the default A121 view is the phase network's input.
        self.a121_classic_vitals_action = QtGui.QAction("A121: classic breathing + heart bands", self)
        self.a121_classic_vitals_action.setCheckable(True)
        self.a121_classic_vitals_action.toggled.connect(self._configure_live_plots)
        view_menu.addAction(self.a121_classic_vitals_action)
        self.a121_velocity_action = QtGui.QAction("A121: show chest velocity", self)
        self.a121_velocity_action.setCheckable(True)
        self.a121_velocity_action.setChecked(True)
        self.a121_velocity_action.toggled.connect(self._configure_live_plots)
        view_menu.addAction(self.a121_velocity_action)
        self.a121_breath_shading_action = QtGui.QAction("A121: inhale/exhale shading (simple detector)", self)
        self.a121_breath_shading_action.setCheckable(True)
        self.a121_breath_shading_action.toggled.connect(self._a121_breath_shading_toggled)
        view_menu.addAction(self.a121_breath_shading_action)
        self.a121_network_phases_action = QtGui.QAction("A121: breathing phases from the network (live)", self)
        self.a121_network_phases_action.setCheckable(True)
        self.a121_network_phases_action.setChecked(True)
        self.a121_network_phases_action.toggled.connect(self._configure_live_plots)
        view_menu.addAction(self.a121_network_phases_action)

    def _show_a121_signal_test_window(self) -> None:
        if self.a121_signal_window is None:
            self.a121_signal_window = A121SignalTestWindow(self)
        self.a121_signal_window.show()
        self.a121_signal_window.raise_()
        self.a121_signal_window.activateWindow()

    def _sensor_changed(self, text: str) -> None:
        label = text.lower()
        if "a121" in label:
            self.active_sensor = "a121"
        elif "iphone" in label:
            self.active_sensor = "iphone_imu"
        elif "imu" in label:
            self.active_sensor = "imu"
        else:
            self.active_sensor = "radar"
        if hasattr(self, "baud_spin") and self.baud_follows_sensor:
            automatic_baud = DEFAULT_RADAR_BAUD if self.active_sensor == "radar" else DEFAULT_IMU_BAUD
            self.baud_spin.setValue(automatic_baud)
        if hasattr(self, "port_combo"):
            self._refresh_ports()
        self._configure_live_plots()

    def _reset_a121_rate_display(self) -> None:
        self.a121_resp_display_hz = 0.0
        self.a121_fast_resp_hz = 0.0  # breathing faster than the respiration band, from the chest trace itself
        self.a121_resp_pending_hz = 0.0
        self.a121_resp_pending_count = 0
        self.a121_resp_missed_count = 0

    def _update_a121_resp_display(self, analysis: Any) -> float:
        measured_hz = float(getattr(analysis, "resp_hz", 0.0) or 0.0)
        confidence = float(getattr(analysis, "resp_confidence", 0.0) or 0.0)
        quality = float(getattr(analysis, "signal_quality", 0.0) or 0.0)
        present = bool(getattr(analysis, "present", False))
        valid = bool(
            present
            and A121_RESP_BAND_HZ[0] * 0.90 <= measured_hz <= A121_RESP_BAND_HZ[1] * 1.05
            and confidence >= RESP_RATE_CONFIDENCE_MIN
            and quality >= 0.25
        )
        if not present:
            self._reset_a121_rate_display()
            return 0.0
        if not valid:
            self.a121_resp_missed_count += 1
            if self.a121_resp_missed_count > 40:
                self.a121_resp_display_hz = 0.0
                self.a121_resp_pending_count = 0
            return self.a121_resp_display_hz

        self.a121_resp_missed_count = 0
        if self.a121_resp_display_hz <= 0:
            if abs(measured_hz - self.a121_resp_pending_hz) <= 0.06:
                self.a121_resp_pending_count += 1
            else:
                self.a121_resp_pending_hz = measured_hz
                self.a121_resp_pending_count = 1
            if self.a121_resp_pending_count >= 2 or confidence >= 8.0:
                self.a121_resp_display_hz = measured_hz
                self.a121_resp_pending_count = 0
            return self.a121_resp_display_hz

        if abs(measured_hz - self.a121_resp_display_hz) <= 0.10:
            alpha = 0.20 if confidence >= 8.0 else 0.10
            self.a121_resp_display_hz = (1.0 - alpha) * self.a121_resp_display_hz + alpha * measured_hz
            self.a121_resp_pending_count = 0
            return self.a121_resp_display_hz

        if abs(measured_hz - self.a121_resp_pending_hz) <= 0.06:
            self.a121_resp_pending_count += 1
        else:
            self.a121_resp_pending_hz = measured_hz
            self.a121_resp_pending_count = 1
        if self.a121_resp_pending_count >= 4:
            self.a121_resp_display_hz = measured_hz
            self.a121_resp_pending_count = 0
        return self.a121_resp_display_hz

    def _invalidate_a121_analysis(self, *, reset_tracker: bool = False) -> None:
        self.cached_a121_analysis = None
        self.a121_analysis_request_id += 1
        if reset_tracker:
            self.a121_heart_tracker.reset()
            self.a121_live_trace.reset()
            self._reset_a121_rate_display()
            self.last_a121_tracker_update_monotonic = 0.0

    def _a121_heart_analysis_window_s(self) -> float:
        if hasattr(self, "a121_hr_window_spin"):
            return max(10.0, float(self.a121_hr_window_spin.value()))
        return 30.0

    def _set_a121_analysis_refresh_interval(self, interval_s: float) -> None:
        self.a121_analysis_interval_s = max(float(interval_s), 0.20)
        self.last_a121_analysis_monotonic = 0.0

    def _a121_analysis_refresh_interval_s(self) -> float:
        return max(float(self.a121_analysis_interval_s), 0.20)

    def _configure_gating_ui(self) -> None:
        enabled = self.a121_use_gating_check.isChecked()
        # Acconeer's reference app decides when to reacquire and which compact range segment to
        # analyze. The spinbox is only a fallback for CSV/history or if the private reference
        # state machine is unavailable.
        self.a121_gate_spin.setEnabled(not enabled)
        self.a121_auto_gate_check.setEnabled(False)
        self.a121_auto_gate_check.setChecked(enabled)
        self.a121_show_gate_check.setEnabled(True)
        self._invalidate_a121_analysis(reset_tracker=True)

    def _configure_plot(self, plot: pg.PlotItem, title: str, left: str, bottom: str = "Time [s]") -> None:
        plot.clear()
        plot.setTitle(title)
        plot.setLabel("left", left)
        plot.setLabel("bottom", bottom)
        plot.showGrid(x=True, y=True, alpha=0.25)
        plot.setMouseEnabled(x=True, y=True)
        plot.setDownsampling(auto=True, mode="peak")
        plot.setClipToView(True)
        plot.vb.setDefaultPadding(0.04)
        if plot.legend is None:
            plot.addLegend(offset=(10, 10))

    def _clear_plot_items(self, plot: pg.PlotWidget, items: list[Any]) -> None:
        for item in list(items):
            try:
                plot.removeItem(item)
            except Exception:
                pass
        items.clear()

    def _breath_phase_spans(
        self,
        times_s: np.ndarray,
        resp_signal: np.ndarray,
        resp_bpm: float,
    ) -> list[tuple[float, float, str]]:
        if len(times_s) < 20 or len(resp_signal) != len(times_s):
            return []
        duration_s = float(times_s[-1] - times_s[0]) if len(times_s) else 0.0
        if duration_s <= 4.0:
            return []
        fs = (len(times_s) - 1) / max(duration_s, 1e-9)
        bpm = float(resp_bpm) if np.isfinite(resp_bpm) and resp_bpm > 0 else 12.0
        period_s = float(np.clip(60.0 / max(bpm, 1e-9), 0.5, 12.0))  # 0.5 s: fast breathing up to 120/min
        norm = (resp_signal - float(np.median(resp_signal))) / (float(np.std(resp_signal)) + 1e-12)
        min_distance = max(1, int(round(fs * period_s * 0.45)))
        peaks, _ = find_peaks(norm, distance=min_distance, prominence=0.30)
        troughs, _ = find_peaks(-norm, distance=min_distance, prominence=0.30)
        if len(peaks) < 1 or len(troughs) < 1:
            peaks, _ = find_peaks(norm, distance=min_distance, prominence=0.15)
            troughs, _ = find_peaks(-norm, distance=min_distance, prominence=0.15)
        spans: list[tuple[float, float, str]] = []
        for peak_idx in peaks:
            next_troughs = troughs[troughs > peak_idx]
            if len(next_troughs) == 0:
                continue
            trough_idx = int(next_troughs[0])
            next_peaks = peaks[peaks > trough_idx]
            if len(next_peaks) == 0:
                continue
            next_peak_idx = int(next_peaks[0])
            inhale_s = float(times_s[trough_idx] - times_s[peak_idx])
            exhale_s = float(times_s[next_peak_idx] - times_s[trough_idx])
            if 0.15 * period_s <= inhale_s <= 0.85 * period_s:
                spans.append((float(times_s[peak_idx]), float(times_s[trough_idx]), "inhale"))
            if 0.15 * period_s <= exhale_s <= 0.95 * period_s:
                spans.append((float(times_s[trough_idx]), float(times_s[next_peak_idx]), "exhale"))
        return spans

    def _add_breath_phase_spans(self, plot: pg.PlotWidget, items: list[Any], spans: list[tuple[float, float, str]]) -> None:
        self._clear_plot_items(plot, items)
        for start_s, end_s, phase in spans[-40:]:
            if not np.isfinite(start_s) or not np.isfinite(end_s) or end_s <= start_s:
                continue
            color = QtGui.QColor(*BREATH_PHASE_RGBA.get(phase, BREATH_PHASE_RGBA["exhale"]))
            item = pg.LinearRegionItem(values=(start_s, end_s), brush=color, pen=None, movable=False)
            for edge in item.lines:
                edge.setPen(pg.mkPen(None))
            item.setZValue(-10)
            plot.addItem(item)
            items.append(item)

    def _load_breath_annotation_spans(self, csv_path: Path) -> list[tuple[float, float, str]]:
        candidates = [
            csv_path.with_name(f"{csv_path.stem}_auto_breath_annotations.csv"),
            default_breath_annotations_path(csv_path),
        ]
        annotation_path = next((path for path in candidates if path.exists()), None)
        if annotation_path is None:
            return []
        ann = pd.read_csv(annotation_path)
        if "Elapsed_s" not in ann.columns or "Event" not in ann.columns:
            return []
        ann["Elapsed_s"] = pd.to_numeric(ann["Elapsed_s"], errors="coerce")
        ann = ann.dropna(subset=["Elapsed_s"]).sort_values("Elapsed_s")
        spans: list[tuple[float, float, str]] = []
        starts: dict[str, float] = {}
        for _, row in ann.iterrows():
            event = str(row["Event"])
            elapsed_s = float(row["Elapsed_s"])
            if event == "inhale_start":
                starts["inhale"] = elapsed_s
            elif event == "inhale_end" and "inhale" in starts:
                start_s = starts.pop("inhale")
                if elapsed_s > start_s:
                    spans.append((start_s, elapsed_s, "inhale"))
            elif event == "exhale_start":
                starts["exhale"] = elapsed_s
            elif event == "exhale_end" and "exhale" in starts:
                start_s = starts.pop("exhale")
                if elapsed_s > start_s:
                    spans.append((start_s, elapsed_s, "exhale"))
        return spans

    def _menu_checked(self, name: str) -> bool:
        action = getattr(self, name, None)
        return bool(action is not None and action.isChecked())

    def _a121_breath_shading_toggled(self, checked: bool) -> None:
        if hasattr(self, "a121_auto_breath_check"):
            self.a121_auto_breath_check.setChecked(bool(checked))
        self._configure_live_plots()

    def _a121_network_phase_track(self) -> Any:
        """The live phase network when its View action is on, else None (also when the model cannot load)."""

        action = getattr(self, "a121_network_phases_action", None)
        if action is None or not action.isChecked() or self.a121_phase_track_error:
            return None
        if self.a121_phase_track is None:
            try:
                from .live_phases import LivePhaseNetwork, LivePhaseTrack

                self.a121_phase_track = LivePhaseTrack(LivePhaseNetwork())
            except Exception as exc:
                self.a121_phase_track_error = str(exc)
                print(f"Phase network unavailable: {exc}", file=sys.stderr)
                return None
        return self.a121_phase_track

    def _a121_classic_vitals(self) -> bool:
        action = getattr(self, "a121_classic_vitals_action", None)
        return bool(action is not None and action.isChecked())

    def _configure_live_plots(self, *_: Any) -> None:
        self._clear_plot_items(self.live_plot_b, self.a121_live_breath_items)
        self.live_plot_c.show()
        self.live_plot_c.setMaximumHeight(16777215)
        view_text = self.view_combo.currentText().lower() if hasattr(self, "view_combo") else ""
        raw_view = view_text.startswith("raw")
        fft_view = view_text.startswith("rate")
        if self.active_sensor == "radar":
            self._configure_plot(self.live_plot_a, "Live HB100 radar voltage", "Voltage [mV]")
            self._configure_plot(self.live_plot_b, "Live HB100 radar FFT", "Magnitude", "Frequency [Hz]")
            self._configure_plot(self.live_plot_c, "HB100 filtered vital bands", "Filtered voltage [mV]")
            self.live_curves = {
                "voltage": self.live_plot_a.plot(pen=pg.mkPen("#22d3ee", width=1.5), name="Voltage"),
                "fft": self.live_plot_b.plot(pen=pg.mkPen("#f472b6", width=1.5), name="FFT"),
                "resp": self.live_plot_c.plot(pen=pg.mkPen("#34d399", width=1.5), name="Resp band"),
                "heart": self.live_plot_c.plot(pen=pg.mkPen("#fb7185", width=1.2), name="Heart band"),
            }
        elif self.active_sensor == "a121":
            self._configure_plot(self.live_plot_a, "A121 range profile", "Amplitude", "Distance [m]")
            if raw_view:
                # Restore default time-domain axes (in case FFT view was previously active)
                self.live_plot_b.setAxisItems({"bottom": pg.AxisItem(orientation="bottom")})
                self.live_plot_c.setAxisItems({"bottom": pg.AxisItem(orientation="bottom")})
                self._configure_plot(self.live_plot_b, "A121 raw selected phase (IQ)", "Phase [rad]")
                self._configure_plot(self.live_plot_c, "A121 raw selected IQ", "I / Q")
                self.live_curves = {
                    "amplitude": self.live_plot_a.plot(pen=pg.mkPen("#22d3ee", width=1.5), name="Amplitude"),
                    "target": self.live_plot_a.plot(pen=None, symbol="o", symbolBrush="#facc15", symbolSize=10, name="Target"),
                    "gate": self.live_plot_a.plot(pen=pg.mkPen("#facc15", width=2), name="Gate"),
                    "raw_phase": self.live_plot_b.plot(pen=pg.mkPen("#f472b6", width=1.4), name="Raw phase"),
                    "raw_i": self.live_plot_c.plot(pen=pg.mkPen("#38bdf8", width=1.1), name="I"),
                    "raw_q": self.live_plot_c.plot(pen=pg.mkPen("#fb7185", width=1.1), name="Q"),
                }
            elif fft_view:
                # Install Hz/BPM dual-label x-axes for FFT plots
                self.live_plot_b.setAxisItems({"bottom": HzBpmAxisItem(orientation="bottom")})
                self.live_plot_c.setAxisItems({"bottom": HzBpmAxisItem(orientation="bottom")})
                self._configure_plot(self.live_plot_b, "Respiration rate spectrum (Welch FFT)", "Power", "Frequency [Hz] / BPM")
                self._configure_plot(self.live_plot_c, "Heart rate spectrum (Welch FFT)", "Power", "Frequency [Hz] / BPM")
                self.live_curves = {
                    "amplitude": self.live_plot_a.plot(pen=pg.mkPen("#22d3ee", width=1.5), name="Amplitude"),
                    "target": self.live_plot_a.plot(pen=None, symbol="o", symbolBrush="#facc15", symbolSize=10, name="Target"),
                    "gate": self.live_plot_a.plot(pen=pg.mkPen("#facc15", width=2), name="Gate"),
                    "resp_fft": self.live_plot_b.plot(pen=pg.mkPen("#34d399", width=1.5), name="Resp PSD"),
                    "resp_peak": self.live_plot_b.plot(pen=None, symbol="o", symbolBrush="#facc15", symbolSize=9, name="Resp peak"),
                    "heart_fft": self.live_plot_c.plot(pen=pg.mkPen("#fb7185", width=1.4), name="Heart PSD"),
                    "heart_peak": self.live_plot_c.plot(pen=None, symbol="o", symbolBrush="#facc15", symbolSize=9, name="Heart peak"),
                }
            else:
                # Restore default time-domain axes (in case FFT view was previously active)
                self.live_plot_b.setAxisItems({"bottom": pg.AxisItem(orientation="bottom")})
                self.live_plot_c.setAxisItems({"bottom": pg.AxisItem(orientation="bottom")})
                if self._a121_classic_vitals():
                    self._configure_plot(self.live_plot_b, "Respiration band 0.10-0.50 Hz (rate path, inhale up)", "Chest motion [mm]")
                    self._configure_plot(self.live_plot_c, "Heart band 0.70-2.00 Hz", "Chest motion [um]")
                else:
                    self._configure_plot(
                        self.live_plot_b,
                        "Chest motion - phase-network input (low-pass 2 Hz only, inhale up)",
                        "Chest motion [mm]",
                    )
                    self._configure_plot(self.live_plot_c, "Chest velocity - phase-network input", "Velocity [mm/s]")
                    # A small strip under the chest trace.
                    self.live_plot_c.setMaximumHeight(190)
                    if not self._menu_checked("a121_velocity_action"):
                        self.live_plot_c.hide()
                self.live_curves = {
                    "amplitude": self.live_plot_a.plot(pen=pg.mkPen("#22d3ee", width=1.5), name="Amplitude"),
                    "target": self.live_plot_a.plot(pen=None, symbol="o", symbolBrush="#facc15", symbolSize=10, name="Target"),
                    "gate": self.live_plot_a.plot(pen=pg.mkPen("#facc15", width=2), name="Gate"),
                    "resp": self.live_plot_b.plot(
                        pen=pg.mkPen("#34d399", width=1.6), name="Respiration" if self._a121_classic_vitals() else "Chest"
                    ),
                    "heart": self.live_plot_c.plot(
                        pen=pg.mkPen("#fb7185", width=1.3), name="Heart" if self._a121_classic_vitals() else "Velocity"
                    ),
                }
        else:
            source_name = "iPhone IMU" if self.active_sensor == "iphone_imu" else "IMU"
            self._configure_plot(self.live_plot_a, f"Live {source_name} accelerometer", "g")
            self._configure_plot(self.live_plot_b, f"Live {source_name} gyroscope", "deg/s")
            self._configure_plot(self.live_plot_c, f"{source_name} filtered vital bands", "Filtered accel magnitude [g]")
            self.live_curves = {
                "ax": self.live_plot_a.plot(pen="#38bdf8", name="ax"),
                "ay": self.live_plot_a.plot(pen="#34d399", name="ay"),
                "az": self.live_plot_a.plot(pen="#fbbf24", name="az"),
                "gx": self.live_plot_b.plot(pen="#fb7185", name="gx"),
                "gy": self.live_plot_b.plot(pen="#a78bfa", name="gy"),
                "gz": self.live_plot_b.plot(pen="#f97316", name="gz"),
                "resp": self.live_plot_c.plot(pen=pg.mkPen("#34d399", width=1.4), name="Resp band"),
                "heart": self.live_plot_c.plot(pen=pg.mkPen("#fb7185", width=1.2), name="Heart band"),
            }

    def _refresh_ports(self) -> None:
        current = self.port_combo.currentText()
        self.port_combo.clear()
        if self.active_sensor == "iphone_imu":
            self.port_combo.setEditable(True)
            self.port_combo.addItem("Auto BLE")
            self.port_combo.addItem("RespiPhoneIMU")
        else:
            self.port_combo.setEditable(False)
            ports = list_serial_ports()
            self.port_combo.addItem("Auto")
            self.port_combo.addItems(ports)
        if current:
            idx = self.port_combo.findText(current)
            if idx >= 0:
                self.port_combo.setCurrentIndex(idx)
            elif self.active_sensor == "iphone_imu":
                self.port_combo.setEditText(current)

    def _apply_startup_defaults(self) -> None:
        if self.default_sensor in {"iphone_imu", "iphone-imu", "iphone"}:
            self.sensor_combo.setCurrentText("iPhone IMU (BLE)")
        elif self.default_sensor == "imu":
            self.sensor_combo.setCurrentText("IMU")
        elif self.default_sensor == "a121":
            self.sensor_combo.setCurrentText("A121 Radar")
        else:
            self.sensor_combo.setCurrentText("HB100 Radar")
        self.baud_spin.setValue(self.default_baud)
        if self.default_port:
            idx = self.port_combo.findText(self.default_port)
            if idx < 0:
                self.port_combo.addItem(self.default_port)
                idx = self.port_combo.findText(self.default_port)
            self.port_combo.setCurrentIndex(idx)

    def _start_recording(self) -> None:
        if self.capture is not None:
            return
        sensor = self.active_sensor
        port = self.port_combo.currentText()
        port_name = None if port in {"Auto", "Auto BLE"} else port
        output_dir = RAW_RADAR_DIR if sensor == "radar" else RAW_A121_DIR if sensor == "a121" else RAW_IMU_DIR
        output_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = None
        self.csv_file = None
        self.csv_writer = None
        storage = self.storage_combo.currentText()
        if "CSV" in storage:
            stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            if sensor == "radar":
                name = f"radar_raw_{stamp}.csv"
            elif sensor == "a121":
                name = f"a121_sparse_iq_{stamp}.csv"
            else:
                name = f"respiratory_6axis_raw_{stamp}.csv"
            self.csv_path = output_dir / name

        if sensor == "radar":
            self.capture = RadarCapture(baud=self.baud_spin.value(), output_dir=output_dir)
        elif sensor == "a121":
            self.capture = A121Capture(
                output_dir=output_dir,
                config=A121Config(
                    start_m=float(self.a121_start_spin.value()),
                    end_m=float(self.a121_end_spin.value()),
                    profile=int(self.a121_profile_combo.currentText()),
                    hwaas=int(self.a121_hwaas_spin.value()),
                    sweeps_per_frame=int(self.a121_sweeps_spin.value()),
                    frame_rate_hz=float(self.a121_frame_rate_spin.value()),
                ),
            )
        elif sensor == "imu":
            self.capture = BreathCapture(baud=self.baud_spin.value(), output_dir=output_dir)
        else:
            self.capture = IPhoneIMUBluetoothCapture(output_dir=output_dir)
        if not self.capture.connect(port_name):
            self.capture = None
            target = "Bluetooth device" if sensor == "iphone_imu" else "serial port"
            QtWidgets.QMessageBox.warning(self, "Connection failed", f"Could not connect to {sensor} {target}.")
            return

        if self.csv_path is not None:
            self.csv_file = self.csv_path.open("w", newline="", encoding="utf-8")
            self.csv_writer = csv.writer(self.csv_file)
            columns = (
                RADAR_COLUMNS
                if sensor == "radar"
                else A121_CAPTURE_COLUMNS
                if sensor == "a121"
                else LSM6DS3_CAPTURE_COLUMNS
                if sensor == "imu"
                else IMU_COLUMNS
            )
            self.csv_writer.writerow(columns)
        self.session_id = self.store.create_session(sensor, self.csv_path) if "SQLite" in storage else None
        self.persisted_index = 0
        self.last_persist_monotonic = 0.0
        self.last_a121_analysis_monotonic = 0.0
        self.cached_a121_analysis = None
        self.a121_gate_center_m = None
        self.a121_heart_tracker.reset()
        self.a121_live_trace.reset()
        self._reset_a121_rate_display()
        self.last_a121_tracker_update_monotonic = 0.0
        self.a121_analysis_request_id += 1
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.sensor_combo.setEnabled(False)
        self.status_label.setText(f"Recording {sensor}…")
        self.tabs.setCurrentWidget(self.live_tab)
        self.timer.start()

    def _stop_recording(self) -> None:
        if self.capture is None:
            return
        self.a121_analysis_request_id += 1
        self.timer.stop()
        self.capture.stop()
        if self.a121_analysis_thread is not None and self.a121_analysis_thread.isRunning():
            self.a121_analysis_thread.wait()
        self._persist_new_samples()
        rows = (
            self.capture.snapshot_data_storage()
            if isinstance(self.capture, (A121Capture, IPhoneIMUBluetoothCapture))
            else list(self.capture.data_storage)
        )
        if self.active_sensor == "radar":
            stats = _radar_stats(pd.DataFrame(rows, columns=RADAR_COLUMNS))
        elif self.active_sensor == "a121":
            columns = A121_CAPTURE_COLUMNS if rows and len(rows[0]) >= len(A121_CAPTURE_COLUMNS) else A121_COLUMNS
            stats = _a121_stats(pd.DataFrame(rows, columns=columns))
        else:
            stats = _imu_stats(pd.DataFrame(rows, columns=IMU_COLUMNS))
        if self.session_id is not None:
            self.store.finish_session(self.session_id, len(rows), stats)
        self._close_csv()
        auto_breath_path: Path | None = None
        auto_breath_error: str | None = None
        if self.active_sensor == "a121" and self.csv_path is not None and self.a121_auto_breath_check.isChecked():
            try:
                result = generate_a121_breath_annotations(self.csv_path, overwrite=True)
                auto_breath_path = result.annotations_path
            except Exception as exc:
                auto_breath_error = str(exc)
        self.capture = None
        self.session_id = None
        self.timer.stop()
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.sensor_combo.setEnabled(True)
        saved_to = []
        if self.csv_path:
            saved_to.append(str(self.csv_path))
        if auto_breath_path is not None:
            saved_to.append(str(auto_breath_path))
        if self.storage_combo.currentText() != "CSV only":
            saved_to.append(str(self.store.path))
        status = "Stopped. Saved to:\n" + "\n".join(saved_to)
        if auto_breath_error:
            status += f"\nAuto breath annotation failed: {auto_breath_error}"
        self.status_label.setText(status)
        self._refresh_recordings()

    def _close_csv(self) -> None:
        if self.csv_file is not None:
            self.csv_file.flush()
            self.csv_file.close()
        self.csv_file = None
        self.csv_writer = None

    def _persist_new_samples(self) -> None:
        if self.capture is None:
            return
        if isinstance(self.capture, BreathCapture):
            store_rows = self.capture.snapshot_data_since(self.persisted_index)
            csv_rows = self.capture.snapshot_capture_since(self.persisted_index)
        elif isinstance(self.capture, (A121Capture, IPhoneIMUBluetoothCapture)):
            store_rows = self.capture.snapshot_data_since(self.persisted_index)
            csv_rows = store_rows
        else:
            store_rows = self.capture.data_storage[self.persisted_index :]
            csv_rows = store_rows
        if not store_rows:
            return
        store_rows_copy = [list(row) for row in store_rows]
        csv_rows_copy = [list(row) for row in csv_rows]
        if self.csv_writer is not None:
            self.csv_writer.writerows(csv_rows_copy)
            if self.csv_file is not None:
                self.csv_file.flush()
        if self.session_id is not None:
            self.store.append_samples(self.active_sensor, self.session_id, store_rows_copy)
        self.persisted_index += len(store_rows_copy)

    def _tick(self) -> None:
        if self.capture is None:
            return
        now = time.monotonic()
        if now - self.last_persist_monotonic >= self.persist_interval_s:
            self._persist_new_samples()
            self.last_persist_monotonic = now
        if self.active_sensor == "a121" and isinstance(self.capture, A121Capture):
            live_rows = self.capture.snapshot_live_buffer()
            storage_count = self.capture.data_count()
            if not live_rows and storage_count == 0:
                self.stats_box.setText("Waiting for samples…")
                return
            self._update_live_a121(storage_count, live_rows)
            return

        rows = (
            self.capture.snapshot_data_storage()
            if isinstance(self.capture, IPhoneIMUBluetoothCapture)
            else self.capture.data_storage
        )
        if not rows:
            self.stats_box.setText("Waiting for samples…")
            return
        if self.active_sensor == "radar":
            self._update_live_radar(rows)
        else:
            self._update_live_imu(rows)

    def _time_window_df(self, df: pd.DataFrame, time_col: str) -> pd.DataFrame:
        if df.empty:
            return df
        seconds = self.window_spin.value()
        max_ms = float(df[time_col].iloc[-1])
        return df[df[time_col] >= max_ms - seconds * 1000.0]

    def _set_time_plot_range(self, plot: pg.PlotItem, times_s: np.ndarray, values: np.ndarray, *, min_y_span: float = 1e-3) -> None:
        if len(times_s):
            plot.setXRange(float(times_s[0]), max(float(times_s[-1]), float(times_s[0]) + 0.5), padding=0.0)
        finite = np.asarray(values, dtype=float)
        finite = finite[np.isfinite(finite)]
        if len(finite) == 0:
            return
        
        # Trim the first and last 5% of samples (min 1, max 50) to ignore boundary transients of bandpass filters
        trim = int(np.clip(len(finite) // 20, 1, 50)) if len(finite) > 20 else 0
        scale_data = finite[trim:-trim] if trim > 0 else finite
        if len(scale_data) == 0:
            scale_data = finite

        low = float(np.min(scale_data))
        high = float(np.max(scale_data))
        center = (low + high) * 0.5
        span = max(high - low, min_y_span)
        plot.setYRange(center - span * 0.65, center + span * 0.65, padding=0.0)

    def _band_spectrum(self, values: np.ndarray, fs: float, band_hz: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
        x = clean_signal(np.asarray(values, dtype=float))
        if len(x) < 16 or fs <= 0:
            return np.asarray([], dtype=float), np.asarray([], dtype=float)
        duration_s = len(x) / fs
        low = max(float(band_hz[0]), 1.0 / max(duration_s, 1e-9))
        high = min(float(band_hz[1]), fs * 0.46)
        if low >= high:
            return np.asarray([], dtype=float), np.asarray([], dtype=float)
        nperseg = min(len(x), max(64, int(round(fs * min(24.0, duration_s)))))
        freqs, power = welch(x, fs=fs, nperseg=nperseg, scaling="spectrum")
        valid = (freqs >= low) & (freqs <= high)
        return freqs[valid], power[valid]

    def _a121_array_from_row(self, row: list[Any], column_index: int) -> np.ndarray:
        return parse_json_array(row[column_index])

    def _a121_reference_selection(self) -> dict[str, Any]:
        if self.capture is None or not hasattr(self.capture, "snapshot_acconeer_selection"):
            return {}
        try:
            selection = self.capture.snapshot_acconeer_selection()
            return selection if isinstance(selection, dict) else {}
        except Exception:
            return {}

    @staticmethod
    def _a121_effective_gate_half_width(
        selection: dict[str, Any],
        target_distance_m: float | None,
        fallback_m: float,
    ) -> float:
        half_width = float(fallback_m)
        range_m = selection.get("range_m")
        if target_distance_m is not None and range_m is not None:
            try:
                lo, hi = float(range_m[0]), float(range_m[1])
                target = float(target_distance_m)
                half_width = max(abs(target - lo), abs(hi - target), 0.0025)
            except Exception:
                pass
        return half_width

    def _a121_plot_latest_profile(
        self,
        live_rows: list[list[Any]],
        analysis: Any | None,
        target_distance_m: float | None,
        gate_half_width_m: float,
    ) -> tuple[np.ndarray, np.ndarray, float, int]:
        if live_rows:
            latest_distances = self._a121_array_from_row(live_rows[-1], 6)
            latest_amplitude = self._a121_array_from_row(live_rows[-1], 7)
        else:
            latest_distances = analysis.distances_m if analysis is not None else np.asarray([], dtype=float)
            latest_amplitude = analysis.latest_amplitude if analysis is not None else np.asarray([], dtype=float)
        if len(latest_distances) != len(latest_amplitude) or len(latest_amplitude) == 0:
            if analysis is not None:
                latest_distances = analysis.distances_m
                latest_amplitude = analysis.latest_amplitude
        selected_idx = 0
        target_m = float(target_distance_m) if target_distance_m is not None and np.isfinite(target_distance_m) else 0.0
        if len(latest_distances) == len(latest_amplitude) and len(latest_amplitude):
            if target_m <= 0:
                search = latest_distances >= 0.28
                if not np.any(search):
                    search = np.ones_like(latest_distances, dtype=bool)
                selected_idx = int(np.argmax(np.where(search, latest_amplitude, -1e18)))
                target_m = float(latest_distances[selected_idx])
            else:
                selected_idx = int(np.argmin(np.abs(latest_distances - target_m)))
            target_amp = float(latest_amplitude[selected_idx])
            self.live_curves["amplitude"].setData(latest_distances, latest_amplitude)
            show_gate = self.a121_show_gate_check.isChecked() and target_m > 0
            self.live_curves["target"].setVisible(show_gate)
            self.live_curves["gate"].setVisible(show_gate)
            if show_gate:
                gate_half_width = max(0.0, float(gate_half_width_m))
                self.live_curves["target"].setData([target_m], [target_amp])
                self.live_curves["gate"].setData(
                    [target_m - gate_half_width, target_m - gate_half_width, target_m + gate_half_width, target_m + gate_half_width],
                    [0, target_amp, target_amp, 0],
                )
            else:
                self.live_curves["target"].setData([], [])
                self.live_curves["gate"].setData([], [])
            self.live_plot_a.setXRange(float(latest_distances[0]), float(latest_distances[-1]), padding=0.0)
            self.live_plot_a.setYRange(0.0, max(float(np.max(latest_amplitude)) * 1.12, target_amp * 1.25, 1.0), padding=0.0)
        return latest_distances, latest_amplitude, target_m, selected_idx

    def _plot_a121_raw_direct(self, live_rows: list[list[Any]], selected_idx: int, window_s: float) -> bool:
        if not live_rows:
            return False
        latest_ms = float(live_rows[-1][0])
        recent_rows = [row for row in live_rows if float(row[0]) >= latest_ms - window_s * 1000.0]
        if len(recent_rows) < 2:
            return False
        times = np.asarray([float(row[0]) for row in recent_rows], dtype=float)
        diffs = np.diff(times)
        if np.count_nonzero(diffs <= 0) > len(diffs) * 0.05:
            fs = max((len(times) - 1) / max((times[-1] - times[0]) / 1000.0, 1e-9), 1.0)
            plot_times = np.arange(len(times), dtype=float) / fs
        else:
            plot_times = (times - times[0]) / 1000.0
        real_values: list[float] = []
        imag_values: list[float] = []
        for row in recent_rows:
            real = self._a121_array_from_row(row, 9)
            imag = self._a121_array_from_row(row, 10)
            if len(real) <= selected_idx or len(imag) <= selected_idx:
                return False
            real_values.append(float(real[selected_idx]))
            imag_values.append(float(imag[selected_idx]))
        raw_i = np.asarray(real_values, dtype=float)
        raw_q = np.asarray(imag_values, dtype=float)
        raw_phase = np.unwrap(np.angle(raw_i + 1j * raw_q))
        raw_phase = raw_phase - float(np.median(raw_phase))
        self.live_curves["raw_phase"].setData(plot_times, raw_phase)
        self.live_curves["raw_i"].setData(plot_times, raw_i)
        self.live_curves["raw_q"].setData(plot_times, raw_q)
        self._set_time_plot_range(self.live_plot_b, plot_times, raw_phase, min_y_span=0.05)
        self._set_time_plot_range(self.live_plot_c, plot_times, np.concatenate([raw_i, raw_q]), min_y_span=1.0)
        return True

    def _update_live_radar(self, rows: list[list[float]]) -> None:
        df = pd.DataFrame(rows[-20000:], columns=RADAR_COLUMNS)
        view = self._time_window_df(df, "Timestamp_ms")
        t = (view["Timestamp_ms"].to_numpy(dtype=float) - float(view["Timestamp_ms"].iloc[0])) / 1000.0
        voltage = view["Voltage_mV"].to_numpy(dtype=float)
        self.live_curves["voltage"].setData(t, voltage)
        stats = _radar_stats(df)
        if len(voltage) > 32:
            fft_source = voltage[-4096:] if len(voltage) > 4096 else voltage
            fft_source = (fft_source - np.mean(fft_source)) * np.hanning(len(fft_source))
            spectrum = np.abs(np.fft.rfft(fft_source)) / max(len(fft_source), 1)
            freqs = np.fft.rfftfreq(len(fft_source), d=1.0 / max(stats["sample_rate_hz"], 1e-9))
            self.live_curves["fft"].setData(freqs, spectrum)
        if len(voltage) > 48:
            self.live_curves["resp"].setData(t, bandpass_filter(voltage, stats["sample_rate_hz"], RESP_BAND_HZ)[-len(t):])
            self.live_curves["heart"].setData(t, bandpass_filter(voltage, stats["sample_rate_hz"], HEART_BAND_HZ)[-len(t):])
        self.stats_box.setText(
            f"Samples: {len(rows)}\n"
            f"Fs: {stats['sample_rate_hz']:.1f} Hz\n"
            f"Resp: {stats['resp_bpm']:.1f} BPM\n"
            f"Peak: {stats['peak_hz']:.2f} Hz\n"
            f"Doppler speed: {stats['speed_mps']:.3f} m/s"
        )

    def _update_live_a121(self, storage_count: int, live_rows: list[list[Any]]) -> None:
        now = time.monotonic()
        window_s = float(self.window_spin.value())
        heart_analysis_window_s = self._a121_heart_analysis_window_s()
        if live_rows and self.a121_signal_window is not None:
            latest = live_rows[-1]
            self.a121_signal_window.update_sample(float(latest[0]), float(latest[2]), float(latest[3]))
        fallback_gate_half_width = float(self.a121_gate_spin.value())
        previous_gate_center = self.a121_gate_center_m
        user_gate_enabled = self.a121_use_gating_check.isChecked()
        selection = self._a121_reference_selection() if user_gate_enabled else {}
        app_state = str(selection.get("app_state", ""))
        # Prefer Acconeer's compact breathing range when available. During distance determination,
        # use its presence distance as a provisional center; do not gate on INTRA/NO_PRESENCE states.
        reference_target_m = selection.get("target_distance_m")
        if reference_target_m is None and app_state == "DETERMINE_DISTANCE_ESTIMATE":
            reference_target_m = selection.get("presence_distance_m")
        if reference_target_m is not None:
            reference_target_m = float(reference_target_m)
            if not np.isfinite(reference_target_m) or reference_target_m <= 0:
                reference_target_m = None
        analysis_target_m = float(reference_target_m) if reference_target_m is not None else None
        gate_half_width = self._a121_effective_gate_half_width(selection, analysis_target_m, fallback_gate_half_width)

        # Target acquisition/reacquisition is now Acconeer's reference app state machine:
        # NO_PRESENCE/INTRA_PRESENCE clear the selection, DETERMINE_DISTANCE_ESTIMATE smooths
        # presence distance, and ESTIMATE_BREATHING_RATE exposes the compact distance segment.
        self.a121_gate_center_m = analysis_target_m
        gate_changed = previous_gate_center != self.a121_gate_center_m
        if gate_changed:
            self._invalidate_a121_analysis(reset_tracker=True)

        # The live trace is append-only and stateful, so historical samples do not change shape
        # as new data arrives. It uses Acconeer's selected center when available, even if the
        # range overlay is hidden.
        trace_rows = live_rows
        if live_rows and self.a121_live_trace.last_frame is None:
            # After a lock/reacquisition reset, do not replay the entire rolling UART buffer:
            # old targets from minutes ago can otherwise win the initial selection and make the
            # freshly reset trace look flat until another reset.  Seed from the recent analysis
            # horizon instead.
            latest_ms_for_trace = float(live_rows[-1][0])
            trace_seed_s = max(heart_analysis_window_s, A121_RATE_WINDOW_S, window_s)
            cutoff_trace_ms = latest_ms_for_trace - trace_seed_s * 1000.0
            trace_rows = [row for row in live_rows if float(row[0]) >= cutoff_trace_ms]
        live_result = self.a121_live_trace.process_rows(
            trace_rows,
            target_distance_m=analysis_target_m,
            use_gating=analysis_target_m is not None,
            gate_half_width_m=gate_half_width,
        )
        phase_track = self._a121_network_phase_track()
        if phase_track is not None:
            phase_track.update(self.a121_live_trace, live_result)
        # The live trace moves to a range that breathes clearly better than Acconeer's (a121_range): the rates and the
        # profile marker follow it.  a121_gate_center_m stays Acconeer's, so the move does not reset the trace.
        if live_result is not None and live_result.gate_source == "breathing-score":
            analysis_target_m = live_result.target_distance_m
        range_text = ""
        if live_result is not None:
            why = {"breathing-score": "breathing score", "acconeer-target": "Acconeer target", "strongest-bin": "strongest echo"}
            frozen = ", kept: no breathing now" if live_result.range_frozen else ""
            range_text = f"Chest range: {live_result.target_distance_m:.3f} m ({why.get(live_result.gate_source, live_result.gate_source)}{frozen})\n"

        analysis_use_gating = analysis_target_m is not None
        should_analyze = (
            self.cached_a121_analysis is None
            or now - self.last_a121_analysis_monotonic >= self.a121_analysis_interval_s
            or gate_changed
        )
        if should_analyze and (self.a121_analysis_thread is None or self.a121_analysis_thread.isFinished()):
            latest_ms = float(live_rows[-1][0]) if live_rows else 0.0
            analysis_s = max(heart_analysis_window_s, A121_RATE_WINDOW_S)
            cutoff_analysis_ms = latest_ms - analysis_s * 1000.0
            heart_prior_hz = self.a121_heart_tracker.current_hz
            heart_prior_std_hz = self.a121_heart_tracker.current_std_hz if heart_prior_hz is not None else None
            self.a121_analysis_request_id += 1
            request_id = self.a121_analysis_request_id
            self.a121_analysis_thread = A121AnalysisThread(
                request_id=request_id,
                rows=list(live_rows),
                cutoff_ms=cutoff_analysis_ms,
                gate_half_width=gate_half_width,
                target_distance_m=analysis_target_m,
                heart_prior_hz=heart_prior_hz,
                heart_prior_std_hz=heart_prior_std_hz,
                use_gating=analysis_use_gating,
                auto_gate=self.a121_auto_gate_check.isChecked(),
                heart_window_s=heart_analysis_window_s,
            )
            self.a121_analysis_thread.analysis_completed.connect(self._on_a121_analysis_completed)
            self.a121_analysis_thread.start()
            self.last_a121_analysis_monotonic = now

        analysis = self.cached_a121_analysis
        view_text = self.view_combo.currentText().lower()
        raw_view = view_text.startswith("raw")
        fft_view = view_text.startswith("rate")
        profile_target = (
            analysis_target_m
            or selection.get("presence_distance_m")
            or (live_result.target_distance_m if live_result is not None else None)
            or (analysis.target_distance_m if analysis is not None else None)
        )
        _, _, _direct_target_m, direct_selected_idx = self._a121_plot_latest_profile(live_rows, analysis, profile_target, gate_half_width)

        trace_times = live_result.times_s if live_result is not None else np.asarray([], dtype=float)
        # The respiration band (0.10-0.50 Hz) ends at 30 breaths/min; clearly faster breathing is read from the chest trace.
        self.a121_fast_resp_hz = (
            fast_breathing_hz(live_result.chest_mm, live_result.sample_rate_hz)
            if live_result is not None and live_result.sample_rate_hz > 0 and len(live_result.chest_mm)
            else 0.0
        )
        trace_mask = trace_times >= (trace_times[-1] - window_s) if len(trace_times) else np.asarray([], dtype=bool)
        trace_plot_times = trace_times[trace_mask]

        if raw_view and live_result is not None and len(trace_plot_times):
            plot_phase = live_result.raw_phase[trace_mask]
            plot_i = live_result.raw_i[trace_mask]
            plot_q = live_result.raw_q[trace_mask]
            self.live_curves["raw_phase"].setData(trace_plot_times, plot_phase)
            self.live_curves["raw_i"].setData(trace_plot_times, plot_i)
            self.live_curves["raw_q"].setData(trace_plot_times, plot_q)
            self._set_time_plot_range(self.live_plot_b, trace_plot_times, plot_phase, min_y_span=0.05)
            self._set_time_plot_range(self.live_plot_c, trace_plot_times, np.concatenate([plot_i, plot_q]), min_y_span=1.0)
        elif raw_view:
            self._plot_a121_raw_direct(live_rows, direct_selected_idx, window_s)
        elif fft_view:
            if analysis is not None:
                spectrum_fs = float(getattr(analysis, "sample_rate_hz", 0.0) or 0.0)
            elif live_result is not None:
                spectrum_fs = float(live_result.sample_rate_hz)
            else:
                spectrum_fs = 0.0
            if analysis is not None and len(analysis.times_s):
                resp_source = analysis.resp_signal
                heart_source = analysis.heart_signal
                if len(heart_source) and spectrum_fs > 0:
                    heart_samples = int(round(spectrum_fs * heart_analysis_window_s))
                    if heart_samples > 0:
                        heart_source = heart_source[-min(len(heart_source), heart_samples) :]
            elif live_result is not None and len(trace_times):
                spectrum_window_s = max(heart_analysis_window_s, A121_RATE_WINDOW_S, window_s)
                spectrum_mask = trace_times >= (trace_times[-1] - spectrum_window_s)
                resp_source = live_result.resp_signal[spectrum_mask]
                heart_source = live_result.heart_signal[spectrum_mask]
            else:
                resp_source = np.asarray([], dtype=float)
                heart_source = np.asarray([], dtype=float)
            resp_freqs, resp_power = self._band_spectrum(resp_source, spectrum_fs, A121_RESP_BAND_HZ)
            heart_freqs, heart_power = self._band_spectrum(heart_source, spectrum_fs, HEART_BAND_HZ)
            self.live_curves["resp_fft"].setData(resp_freqs, resp_power)
            self.live_curves["heart_fft"].setData(heart_freqs, heart_power)
            resp_peak_hz = self.a121_resp_display_hz or float(getattr(analysis, "resp_hz", 0.0) or 0.0)
            heart_peak_hz = (self.a121_heart_tracker.current_hz or 0.0) or float(getattr(analysis, "heart_hz", 0.0) or 0.0)
            if len(resp_freqs) and resp_peak_hz > 0:
                idx = int(np.argmin(np.abs(resp_freqs - resp_peak_hz)))
                self.live_curves["resp_peak"].setData([resp_freqs[idx]], [resp_power[idx]])
            else:
                self.live_curves["resp_peak"].setData([], [])
            if len(heart_freqs) and heart_peak_hz > 0:
                idx = int(np.argmin(np.abs(heart_freqs - heart_peak_hz)))
                self.live_curves["heart_peak"].setData([heart_freqs[idx]], [heart_power[idx]])
            else:
                self.live_curves["heart_peak"].setData([], [])
            self.live_plot_b.setXRange(A121_RESP_BAND_HZ[0], A121_RESP_BAND_HZ[1], padding=0.0)
            self.live_plot_c.setXRange(HEART_BAND_HZ[0], HEART_BAND_HZ[1], padding=0.0)
            self.live_plot_b.setYRange(0.0, max(float(np.max(resp_power)) * 1.15 if len(resp_power) else 1.0, 1e-12), padding=0.0)
            self.live_plot_c.setYRange(0.0, max(float(np.max(heart_power)) * 1.15 if len(heart_power) else 1.0, 1e-12), padding=0.0)
        elif not fft_view and live_result is not None and len(trace_plot_times):
            classic = self._a121_classic_vitals()
            if classic:
                # Band-passed phase in physical units: breathing in mm (inhale up), heart in um.
                plot_resp = A121_CHEST_SIGN * PHASE_TO_MM * live_result.resp_signal[trace_mask]
                if self.a121_fast_resp_hz > 0:  # the 0.50 Hz band would smooth fast breaths away
                    plot_resp = bandpass_filter(live_result.chest_mm, live_result.sample_rate_hz, FAST_DISPLAY_BAND_HZ)[trace_mask]
                plot_heart = A121_CHEST_SIGN * PHASE_TO_MM * 1000.0 * live_result.heart_signal[trace_mask]
            else:
                # Same light filtering as the phase network's input: holds stay flat, breath
                # corners stay sharp, ~0.1 s lag instead of the band-pass's ~1.2-1.5 s.
                plot_resp = live_result.chest_mm[trace_mask]
                plot_heart = np.diff(plot_resp, prepend=plot_resp[0]) * max(live_result.sample_rate_hz, 1e-9)
            self.live_curves["resp"].setData(trace_plot_times, plot_resp)
            self.live_curves["heart"].setData(trace_plot_times, plot_heart)
            if phase_track is not None and not classic:
                self._add_breath_phase_spans(self.live_plot_b, self.a121_live_breath_items, phase_track.spans(float(trace_plot_times[0])))
            elif self.a121_auto_breath_check.isChecked():
                resp_bpm_for_phases = (self.a121_fast_resp_hz or self.a121_resp_display_hz) * 60.0
                if resp_bpm_for_phases <= 0 and analysis is not None:
                    resp_bpm_for_phases = float(getattr(analysis, "resp_bpm", 0.0) or 0.0)
                self._add_breath_phase_spans(
                    self.live_plot_b,
                    self.a121_live_breath_items,
                    # The span finder expects the raw-phase sign (inhale down); the chest trace has inhale up.
                    self._breath_phase_spans(trace_plot_times, -plot_resp, resp_bpm_for_phases),
                )
            else:
                self._clear_plot_items(self.live_plot_b, self.a121_live_breath_items)
            self._set_time_plot_range(self.live_plot_b, trace_plot_times, plot_resp, min_y_span=0.20 if classic else 1.0)
            self._set_time_plot_range(self.live_plot_c, trace_plot_times, plot_heart, min_y_span=10.0 if classic else 1.0)

        if analysis is None:
            target_text = f"{profile_target:.3f} m" if profile_target is not None and np.isfinite(profile_target) else "acquiring"
            state_text = app_state or "reference unavailable"
            self.stats_box.setText(
                f"Frames: {storage_count}\n"
                f"A121 reference state: {state_text}\n"
                f"Selected target: {target_text}\n"
                f"{range_text}"
                f"Analyzer: HR window {heart_analysis_window_s:.0f} s, refresh every {self._a121_analysis_refresh_interval_s():.1f} s\n"
                f"Rates: acquiring analysis window…"
            )
            return

        displayed_resp_hz = self.a121_fast_resp_hz or self.a121_resp_display_hz
        tracked_heart_hz = self.a121_heart_tracker.current_hz or 0.0
        presence = "YES" if analysis.present else "no"
        gate_mode = (
            f"Acconeer {app_state}"
            if user_gate_enabled and app_state
            else "fallback auto" if self.a121_gate_center_m is None else "fallback gated"
        )
        resp_text = f"{displayed_resp_hz * 60.0:.1f} BPM ({displayed_resp_hz:.2f} Hz)" if displayed_resp_hz > 0 else "acquiring"
        if self.a121_fast_resp_hz > 0:
            resp_text += " - fast breathing"
        echo_text = (
            f"Echo (network input): {float(live_result.echo_db[-1]):.1f} dB\n"
            if live_result is not None and len(live_result.echo_db)
            else ""
        )
        tracked_text = f"{tracked_heart_hz * 60.0:.1f} BPM ({tracked_heart_hz:.2f} Hz)" if tracked_heart_hz > 0 else "acquiring"
        phase_track = self.a121_phase_track if self._a121_network_phase_track() is not None else None
        if phase_track is not None:
            current = phase_track.current()
            phase_name = phase_track.network.class_names[current] if current >= 0 else "warming up"
            echo_text += f"Phase (network): {phase_track.status or phase_name}\n"
        self.stats_box.setText(
            f"Frames: {storage_count}\n"
            f"Fs: {analysis.sample_rate_hz:.1f} Hz\n"
            f"Presence: {presence} ({analysis.presence_score:.0f}/100)\n"
            f"Target: {gate_mode} center {analysis.target_distance_m:.3f} m  range {analysis.gate_min_m:.2f}-{analysis.gate_max_m:.2f} m\n"
            f"Latest peak: {analysis.peak_distance_m:.3f} m  amp {analysis.peak_amplitude:.1f}\n"
            f"Range bins: {analysis.candidate_bins}  SQI: {analysis.signal_quality:.2f}\n"
            f"{range_text}"
            f"{echo_text}"
            f"Respiration: {resp_text}  conf {analysis.resp_confidence:.1f}\n"
            f"Heart: {tracked_text}  candidate conf {analysis.heart_confidence:.1f}\n"
            f"Analyzer: HR window {heart_analysis_window_s:.0f} s, refresh every {self._a121_analysis_refresh_interval_s():.1f} s\n"
            f"Resp rate: Acconeer BreathingProcessor; heart: experimental candidate"
        )

    def _on_a121_analysis_completed(self, request_id: int, analysis: Any) -> None:
        if request_id != self.a121_analysis_request_id or self.capture is None or self.active_sensor != "a121":
            return
        self.cached_a121_analysis = analysis
        now = time.monotonic()
        self._update_a121_resp_display(analysis)
        if analysis.present:
            tracker_dt = now - self.last_a121_tracker_update_monotonic if self.last_a121_tracker_update_monotonic else 0.25
            self.a121_heart_tracker.update(
                analysis.heart_hz,
                tracker_dt,
                confidence=analysis.heart_confidence,
                quality=analysis.signal_quality,
            )
            self.last_a121_tracker_update_monotonic = now
        else:
            self.a121_heart_tracker.reset()

    def _update_live_imu(self, rows: list[list[float]]) -> None:
        df = pd.DataFrame(rows[-20000:], columns=IMU_COLUMNS)
        view = self._time_window_df(df, "Time_ms")
        t = (view["Time_ms"].to_numpy(dtype=float) - float(view["Time_ms"].iloc[0])) / 1000.0
        for col in ["ax", "ay", "az", "gx", "gy", "gz"]:
            self.live_curves[col].setData(t, view[col].to_numpy(dtype=float))
        stats = _imu_stats(df)
        accel_mag = np.linalg.norm(view[["ax", "ay", "az"]].to_numpy(dtype=float), axis=1)
        if len(accel_mag) > 48:
            self.live_curves["resp"].setData(t, bandpass_filter(accel_mag, stats["sample_rate_hz"], RESP_BAND_HZ))
            self.live_curves["heart"].setData(t, bandpass_filter(accel_mag, stats["sample_rate_hz"], HEART_BAND_HZ))
        self.stats_box.setText(
            f"Samples: {len(rows)}\n"
            f"Fs: {stats['sample_rate_hz']:.1f} Hz\n"
            f"Resp: {stats['resp_bpm']:.1f} BPM\n"
            f"Heart band: {stats['heart_bpm']:.1f} BPM\n"
            f"Accel RMS: {stats['accel_rms_g']:.3f} g\n"
            f"Gyro RMS: {stats['gyro_rms_dps']:.2f} deg/s"
        )

    def _refresh_recordings(self) -> None:
        records: list[dict[str, Any]] = []
        listed: set[Path] = set()
        demo_file = PROJECT_ROOT / "configs" / "demo_recordings.json"
        if demo_file.exists():
            try:
                demo = json.loads(demo_file.read_text(encoding="utf-8")).get("recordings", [])
            except (OSError, ValueError):
                demo = []
            for entry in demo:
                path = PROJECT_ROOT / str(entry.get("path", ""))
                if path.is_file():
                    listed.add(path.resolve())
                    label = str(entry.get("label") or path.name)
                    records.append({"source": "Demo", "sensor": "a121", "label": label, "samples": "", "path": str(path), "data": path})
        # Newer A121 sessions (phase-network recordings and guided experiments), newest first.
        session_paths = [*RAW_A121_DIR.parent.glob("nn/a121_iphone/*/run_*_a121.csv"), *RAW_A121_DIR.glob("guided/*/*.csv")]
        for path in sorted(session_paths, key=lambda p: p.stat().st_mtime, reverse=True):
            if path.resolve() in listed or "analysis" in path.name:
                continue
            stamp = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d")
            records.append({"source": "CSV", "sensor": "a121", "label": f"{stamp}  {path.parent.name}/{path.name}", "samples": "", "path": str(path), "data": path})
        a121_paths = sorted({*RAW_A121_DIR.glob("a121_sparse_iq_*.csv"), *RAW_A121_DIR.glob("a121_test_*.csv")}, reverse=True)
        for path in a121_paths:
            records.append({"source": "CSV", "sensor": "a121", "label": path.name, "samples": "", "path": str(path), "data": path})
        for path in sorted(RAW_RADAR_DIR.glob("radar_raw_*.csv"), reverse=True):
            records.append({"source": "CSV", "sensor": "radar", "label": path.name, "samples": "", "path": str(path), "data": path})
        for path in sorted(RAW_IMU_DIR.glob("respiratory_6axis_raw_*.csv"), reverse=True):
            records.append({"source": "CSV", "sensor": "imu", "label": path.name, "samples": "", "path": str(path), "data": path})
        for session in self.store.list_sessions():
            records.append(
                {
                    "source": "SQLite",
                    "sensor": session["sensor"],
                    "label": session["started_at"],
                    "samples": str(session["sample_count"] or ""),
                    "path": f"session #{session['id']}",
                    "data": session,
                }
            )

        self.recording_table.setRowCount(len(records))
        for row, record in enumerate(records):
            first_item = QtWidgets.QTableWidgetItem(record["source"])
            first_item.setData(QtCore.Qt.ItemDataRole.UserRole, record)
            self.recording_table.setItem(row, 0, first_item)
            self.recording_table.setItem(row, 1, QtWidgets.QTableWidgetItem(record["sensor"]))
            label_item = QtWidgets.QTableWidgetItem(record["label"])
            label_item.setToolTip(record["path"])
            self.recording_table.setItem(row, 2, label_item)
            self.recording_table.setItem(row, 3, QtWidgets.QTableWidgetItem(record["samples"]))
            self.recording_table.setItem(row, 4, QtWidgets.QTableWidgetItem(record["path"]))

    def _selected_record(self) -> dict[str, Any] | None:
        rows = self.recording_table.selectionModel().selectedRows()
        if not rows:
            return None
        item = self.recording_table.item(rows[0].row(), 0)
        return item.data(QtCore.Qt.ItemDataRole.UserRole) if item else None

    def _open_selected_recording(self) -> None:
        record = self._selected_record()
        if record is None:
            return
        try:
            if isinstance(record["data"], Path):
                self._open_csv(record["data"], title=record["label"] if record["source"] == "Demo" else None)
            else:
                session = record["data"]
                df = self.store.load_session(int(session["id"]), session["sensor"])
                self._plot_history_df(session["sensor"], df, f"SQLite session #{session['id']}")
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Open failed", str(exc))

    def _open_csv_dialog(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open recording CSV", str(DATA_DIR), "CSV files (*.csv)")
        if path:
            try:
                self._open_csv(Path(path))
            except Exception as exc:
                QtWidgets.QMessageBox.critical(self, "Open failed", str(exc))

    def _open_csv(self, path: Path, title: str | None = None) -> None:
        df = pd.read_csv(path)
        sensor = _detect_sensor(df)
        self._plot_history_df(sensor, df, title or path.name, csv_path=path)

    def _plot_history_df(self, sensor: str, df: pd.DataFrame, title: str, csv_path: Path | None = None) -> None:
        if df.empty:
            raise ValueError("Recording has no samples.")
        self.history_plot_a.clear()
        self.history_plot_b.clear()
        self.history_plot_c.clear()
        self.a121_history_breath_items.clear()
        self._configure_plot(self.history_plot_a, title, "", "Time [s]")
        if sensor == "radar":
            df = df.sort_values("Timestamp_ms")
            t = (df["Timestamp_ms"].to_numpy(dtype=float) - float(df["Timestamp_ms"].iloc[0])) / 1000.0
            voltage = df["Voltage_mV"].to_numpy(dtype=float)
            self.history_plot_a.setLabel("left", "Voltage [mV]")
            self.history_plot_a.plot(t, voltage, pen=pg.mkPen("#22d3ee", width=1.2), name="Voltage")
            stats = _radar_stats(df)
            self._configure_plot(self.history_plot_b, "FFT", "Magnitude", "Frequency [Hz]")
            if len(voltage) > 32:
                source = (voltage - np.mean(voltage)) * np.hanning(len(voltage))
                spectrum = np.abs(np.fft.rfft(source)) / max(len(source), 1)
                freqs = np.fft.rfftfreq(len(source), d=1.0 / max(stats["sample_rate_hz"], 1e-9))
                self.history_plot_b.plot(freqs, spectrum, pen=pg.mkPen("#f472b6", width=1.2), name="FFT")
            self._configure_plot(self.history_plot_c, "Filtered vital bands", "Filtered voltage [mV]", "Time [s]")
            if len(voltage) > 48:
                self.history_plot_c.plot(t, bandpass_filter(voltage, stats["sample_rate_hz"], RESP_BAND_HZ), pen=pg.mkPen("#34d399", width=1.2), name="Resp band")
                self.history_plot_c.plot(t, bandpass_filter(voltage, stats["sample_rate_hz"], HEART_BAND_HZ), pen=pg.mkPen("#fb7185", width=1.1), name="Heart band")
            self.history_stats.setText(
                f"{title}\nSamples: {len(df)}\nFs: {stats['sample_rate_hz']:.1f} Hz\n"
                f"Resp: {stats['resp_bpm']:.1f} BPM\nPeak: {stats['peak_hz']:.2f} Hz\n"
                f"Doppler speed: {stats['speed_mps']:.3f} m/s"
            )
        elif sensor == "a121":
            df = df.sort_values("Timestamp_ms")
            analysis = analyze_a121_vitals(
                df,
                auto_gate=self.a121_auto_gate_check.isChecked(),
                gate_half_width_m=float(self.a121_gate_spin.value()),
                max_frames=2400,
            )
            self.history_plot_a.setLabel("left", "Amplitude")
            self.history_plot_a.setLabel("bottom", "Distance [m]")
            if len(analysis.distances_m) == len(analysis.latest_amplitude) and len(analysis.latest_amplitude):
                self.history_plot_a.plot(analysis.distances_m, analysis.latest_amplitude, pen=pg.mkPen("#22d3ee", width=1.2), name="Latest amplitude")
                target_amp = float(analysis.latest_amplitude[min(analysis.selected_index, len(analysis.latest_amplitude) - 1)])
                self.history_plot_a.plot([analysis.target_distance_m], [target_amp], pen=None, symbol="o", symbolBrush="#facc15", symbolSize=10, name="Target")
                self.history_plot_a.plot([analysis.gate_min_m, analysis.gate_min_m, analysis.gate_max_m, analysis.gate_max_m], [0, target_amp, target_amp, 0], pen=pg.mkPen("#facc15", width=2), name="Gate")
            chest = None
            if not self._a121_classic_vitals():
                try:
                    # Exactly the recording the phase network would get (whole run, zero-phase 2 Hz).
                    chest = a121_chest_signal(df)
                except Exception:
                    chest = None
            if chest is not None:
                self._configure_plot(self.history_plot_b, "Chest motion - phase-network input (low-pass 2 Hz, inhale up)", "Chest motion [mm]", "Time [s]")
                self._configure_plot(self.history_plot_c, "Chest velocity - phase-network input", "Velocity [mm/s]", "Time [s]")
                trace_t, trace_resp = chest.time_s, chest.chest
                self.history_plot_b.plot(trace_t, trace_resp, pen=pg.mkPen("#e2e8f0", width=1.4), name="Chest")
                self.history_plot_c.plot(trace_t, chest.velocity(), pen=pg.mkPen("#38bdf8", width=1.1), name="Velocity")
                span_signal = -trace_resp
                rate_hz = local_rate_hz(trace_resp, chest.fs)
            else:
                trace_t = analysis.times_s
                trace_resp = A121_CHEST_SIGN * PHASE_TO_MM * analysis.resp_signal
                chest_mm = A121_CHEST_SIGN * PHASE_TO_MM * analysis.raw_phase
                rate_hz = local_rate_hz(chest_mm, analysis.sample_rate_hz) if len(chest_mm) == len(trace_t) else np.zeros(len(trace_t))
                band = RESP_BAND_HZ
                if np.any(rate_hz >= FAST_BREATHING_HZ):  # the 0.50 Hz band would smooth the fast breaths away
                    band = FAST_DISPLAY_BAND_HZ
                    trace_resp = bandpass_filter(chest_mm, analysis.sample_rate_hz, band)
                note = " - fast breathing found" if band == FAST_DISPLAY_BAND_HZ else ""
                self._configure_plot(self.history_plot_b, f"A121 respiration band {band[0]:.2f}-{band[1]:.2f} Hz (inhale up){note}", "Chest motion [mm]", "Time [s]")
                self._configure_plot(self.history_plot_c, "A121 heart band 0.70-2.00 Hz", "Chest motion [um]", "Time [s]")
                self.history_plot_b.plot(trace_t, trace_resp, pen=pg.mkPen("#34d399", width=1.3), name="Respiration")
                self.history_plot_c.plot(trace_t, A121_CHEST_SIGN * PHASE_TO_MM * 1000.0 * analysis.heart_signal, pen=pg.mkPen("#fb7185", width=1.2), name="Heart")
                span_signal = -trace_resp
            fast = rate_hz >= FAST_BREATHING_HZ
            fast_text = (
                f"\nFast breathing: {np.sum(fast) / max(len(fast), 1) * (trace_t[-1] - trace_t[0]):.0f} s, up to {np.max(rate_hz) * 60.0:.0f} BPM"
                if len(trace_t) > 1 and np.any(fast)
                else ""
            )
            breath_spans: list[tuple[float, float, str]] = []
            if self.a121_auto_breath_check.isChecked():
                breath_spans = self._load_breath_annotation_spans(csv_path) if csv_path is not None else []
                if not breath_spans:
                    # A recording that is mostly fast breathing is split at its own pace; otherwise at the usual rate.
                    mostly_fast = len(fast) and np.mean(fast) > 0.5
                    breath_spans = self._breath_phase_spans(trace_t, span_signal, float(np.median(rate_hz[fast])) * 60.0 if mostly_fast else float(analysis.resp_bpm))
                self._add_breath_phase_spans(self.history_plot_b, self.a121_history_breath_items, breath_spans)
            presence = "YES" if analysis.present else "no"
            breath_text = f"\nBreath phases: {len(breath_spans)} spans" if breath_spans else ""
            self.history_stats.setText(
                f"{title}\nFrames: {len(df)}\nFs: {analysis.sample_rate_hz:.1f} Hz\n"
                f"Presence: {presence} ({analysis.presence_score:.0f}/100)\n"
                f"Auto target: {analysis.target_distance_m:.3f} m  gate {analysis.gate_min_m:.2f}-{analysis.gate_max_m:.2f} m\n"
                f"Latest peak: {analysis.peak_distance_m:.3f} m  amp {analysis.peak_amplitude:.1f}\n"
                f"Respiration: {analysis.resp_bpm:.1f} BPM{fast_text}\nHeart: {analysis.heart_bpm:.1f} BPM"
                f"{breath_text}"
            )
        else:
            df = df.sort_values("Time_ms")
            t = (df["Time_ms"].to_numpy(dtype=float) - float(df["Time_ms"].iloc[0])) / 1000.0
            self.history_plot_a.setLabel("left", "Acceleration [g]")
            self.history_plot_a.plot(t, df["ax"].to_numpy(dtype=float), pen="#38bdf8", name="ax")
            self.history_plot_a.plot(t, df["ay"].to_numpy(dtype=float), pen="#34d399", name="ay")
            self.history_plot_a.plot(t, df["az"].to_numpy(dtype=float), pen="#fbbf24", name="az")
            self._configure_plot(self.history_plot_b, "Gyroscope", "deg/s", "Time [s]")
            self.history_plot_b.plot(t, df["gx"].to_numpy(dtype=float), pen="#fb7185", name="gx")
            self.history_plot_b.plot(t, df["gy"].to_numpy(dtype=float), pen="#a78bfa", name="gy")
            self.history_plot_b.plot(t, df["gz"].to_numpy(dtype=float), pen="#f97316", name="gz")
            stats = _imu_stats(df)
            accel_mag = np.linalg.norm(df[["ax", "ay", "az"]].to_numpy(dtype=float), axis=1)
            self._configure_plot(self.history_plot_c, "Filtered vital bands", "Filtered accel magnitude [g]", "Time [s]")
            if len(accel_mag) > 48:
                self.history_plot_c.plot(t, bandpass_filter(accel_mag, stats["sample_rate_hz"], RESP_BAND_HZ), pen=pg.mkPen("#34d399", width=1.2), name="Resp band")
                self.history_plot_c.plot(t, bandpass_filter(accel_mag, stats["sample_rate_hz"], HEART_BAND_HZ), pen=pg.mkPen("#fb7185", width=1.1), name="Heart band")
            self.history_stats.setText(
                f"{title}\nSamples: {len(df)}\nFs: {stats['sample_rate_hz']:.1f} Hz\n"
                f"Resp: {stats['resp_bpm']:.1f} BPM\nHeart band: {stats['heart_bpm']:.1f} BPM\n"
                f"Accel RMS: {stats['accel_rms_g']:.3f} g\nGyro RMS: {stats['gyro_rms_dps']:.2f} deg/s"
            )
        self.history_plot_a.enableAutoRange()
        self.history_plot_b.enableAutoRange()
        self.history_plot_c.enableAutoRange()
        self.tabs.setCurrentWidget(self.history_tab)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802 - Qt override name
        if self.capture is not None:
            reply = QtWidgets.QMessageBox.question(
                self,
                "Recording active",
                "Stop recording and exit?",
                QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
            )
            if reply != QtWidgets.QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self._stop_recording()
        event.accept()


def launch_app(
    default_sensor: str = "radar",
    default_port: str | None = None,
    default_baud: int | None = None,
    open_path: Path | None = None,
) -> int:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    app.setApplicationName("RespiNet Sensor Studio")
    window = MainWindow(default_sensor=default_sensor, default_port=default_port, default_baud=default_baud)
    window.show()
    if open_path is not None:
        window.tabs.setCurrentWidget(window.history_tab)
        window._open_csv(Path(open_path))
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(launch_app())
