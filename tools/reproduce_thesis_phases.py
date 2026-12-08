#!/usr/bin/env python
"""Rescore thesis variants A, C and D using the saved checkpoints and original local inputs."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PHASE_RUNS = Path("runs/breath_phase")
INPUTS = [
    Path("data/raw"),
    Path("data/processed"),
    Path("data/external"),
    Path("configs"),
    PHASE_RUNS / "target_v1/runs_a121",
    PHASE_RUNS / "target_v1/runs_external",
    PHASE_RUNS / "target_v1/external_runs.csv",
    PHASE_RUNS / "target_v1/external_person_splits.json",
]
JOBS = {
    "crossval": [
        ("crossval_all.py", "--summary-only", "--parts", "c,d"),
    ],
    "live": [
        ("replay_live_phases.py",),
        ("replay_phase_filter.py",),
        ("crossval_app_input.py", "--input", "dataset"),
        ("crossval_app_input.py", "--input", "app"),
        ("crossval_bootstrap.py",),
    ],
    "conventions": [
        ("phase_convention_shift.py", "--lag-max", "2", "--base-guard",
         "--out", "runs/breath_phase/convention_guard_v1"),
    ],
    "external": [
        ("phase_target_tcn.py", "compare"),
        ("breath_external_live.py",),
    ],
    "offline": [("phase_context_offline.py", "eval")],
    "pauses": [
        ("pause_detector_vitalsense.py",),
        ("pause_detector_vitalsense.py", "--app-input"),
    ],
    "night": [
        ("breath_phases_at_night.py", "--variant", "D", "--out", "runs/night_phases_D.csv"),
    ],
}


def prepare_workspace(source: Path, workspace: Path) -> None:
    for folder in ("src", "tools"):
        shutil.copytree(
            source / folder, workspace / folder,
            ignore=shutil.ignore_patterns("__pycache__", "docx_generator", "*.pyc"),
        )

    for relative in INPUTS:
        original = source / relative
        if not original.exists():
            raise FileNotFoundError(f"Original input missing: {relative}. Check --source.")
        link = workspace / relative
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(original, target_is_directory=original.is_dir())

    index_path = ROOT / "runs/checkpoint-index.json"
    if not index_path.is_file():
        raise FileNotFoundError("Restore the local A/C/D checkpoint library under runs/ (checkpoint-index.json).")
    entries = json.loads(index_path.read_text(encoding="utf-8"))["checkpoints"]
    for entry in entries:
        relative = Path(entry["path"])
        if relative.is_absolute() or ".." in relative.parts or relative.name != "model.pt":
            raise ValueError(f"Unexpected checkpoint path: {relative}")
        relative = Path("runs") / relative
        path = ROOT / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Missing or changed checkpoint: {relative}")
        link = workspace / relative
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(path)
        metrics = path.with_name("metrics.json")
        if metrics.is_file():
            link.with_name(metrics.name).symlink_to(metrics)


def copy_results(workspace: Path, output: Path) -> None:
    for path in (workspace / "runs").rglob("*"):
        if path.is_file() and not path.is_symlink() and path.suffix in {".json", ".md", ".csv"}:
            relative = path.relative_to(workspace / "runs")
            destination = output / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT.with_name("respi-net"),
                        help="checkout containing the original recordings and cached inputs")
    parser.add_argument("--part", action="append", choices=JOBS,
                        help="part to run; repeat for several (default: all)")
    parser.add_argument("--output", type=Path, help="directory for generated reports and logs")
    parser.add_argument("--folds", help="comma-separated fold subset for the crossval part")
    parser.add_argument("--seeds", help="comma-separated seed subset for the crossval part")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    source = args.source.resolve()
    if source == ROOT or not (source / "tools/crossval_all.py").is_file():
        parser.error("--source must point to a checkout with the original recordings and cached inputs")
    if args.threads < 1:
        parser.error("--threads must be at least one")
    output = (args.output or ROOT / "runs/reproduction" / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    if output.is_relative_to(source):
        parser.error("--output must be outside the --source checkout")
    parts = list(dict.fromkeys(args.part or JOBS))
    if "conventions" in parts:
        cache = source / "data/processed/breath_phases/external_prepared_convention_v1.npz"
        if not cache.is_file():
            parser.error("The original convention experiment cache is missing; select other parts with --part.")
    if (args.folds or args.seeds) and "crossval" not in parts:
        parser.error("--folds and --seeds require the crossval part")

    with tempfile.TemporaryDirectory(prefix="respi-net-reproduce-") as directory:
        workspace = Path(directory)
        try:
            prepare_workspace(source, workspace)
            output.mkdir(parents=True, exist_ok=False)
        except (OSError, ValueError) as exc:
            parser.exit(1, f"{exc}\n")
        env = os.environ.copy()
        env.pop("CONTEXT_OUT", None)
        env.update({
            "PYTHONPATH": os.pathsep.join(map(str, (workspace / "src", workspace / "tools"))),
            "OMP_NUM_THREADS": str(args.threads),
            "MKL_NUM_THREADS": str(args.threads),
            "OPENBLAS_NUM_THREADS": str(args.threads),
            "CONTEXT_THREADS": str(args.threads),
            "MPLCONFIGDIR": str(workspace / "matplotlib"),
        })
        for part in parts:
            for index, (script, *options) in enumerate(JOBS[part], 1):
                if part == "crossval":
                    options.extend(["--threads", str(args.threads)])
                    for flag, value in (("--folds", args.folds), ("--seeds", args.seeds)):
                        if value:
                            options.extend([flag, value])
                log = output / f"{part}-{index:02d}.log"
                print(f"{part}: {script} ({log.name})", flush=True)
                with log.open("w", encoding="utf-8") as handle:
                    result = subprocess.run(
                        [sys.executable, "-u", str(workspace / "tools" / script), *options],
                        cwd=workspace, env=env, stdout=handle, stderr=subprocess.STDOUT,
                    )
                copy_results(workspace, output)
                if result.returncode:
                    print(f"{script} failed; see {log}", file=sys.stderr)
                    return result.returncode
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
