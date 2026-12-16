"""Prepare segmented features using the Phase 1 protocol in an isolated runtime."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

from . import paths


def config():
    with (paths.ROOT / "configs/config.yaml").open(encoding="utf-8") as file:
        cfg = yaml.safe_load(file)
    # The author-compatible runner fixes these splits and batches. Refuse a silent
    # change to the study if the YAML and runner would score different windows.
    if (
        cfg["sample"]
        != {
            "start": "2010-01-01",
            "train_end": "2016-12-31",
            "validation_end": "2018-12-31",
            "test_end": "2020-12-31",
        }
        or cfg["sequence_length"] != 63
        or cfg["cpd_lookbacks"] != [10, 21, 63, 126, 252]
    ):
        raise ValueError("The fixed Phase 1 dates, sequence length or CPD windows changed.")
    study = cfg["seed_study"]
    if (
        study["seeds"] != list(range(101, 6061, 101))
        or cfg["seed"] in study["seeds"]
        or study["daily_seeds"] != study["seeds"][:3]
        or study["cost_bps"] != [0, 1]
    ):
        raise ValueError("Expected 60 distinct paired seeds, separate from the search.")
    return cfg


def execute(script, *arguments):
    env = os.environ.copy()
    env.pop("PAPER67_PANEL24_ENV_READY", None)
    env["PYTHONPATH"] = os.pathsep.join([str(paths.RUNTIME), str(paths.ROOT / "src")])
    subprocess.run(
        [sys.executable, "-u", str(paths.RUNTIME / script), *map(str, arguments)],
        cwd=paths.RUNTIME,
        env=env,
        check=True,
    )


def build_base(panel=paths.RAW_PANEL):
    from .data import prepare_snapshot

    prepare_snapshot(panel)
    source = Path(__file__).parent / "author_code"
    shutil.copytree(
        source, paths.RUNTIME, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__")
    )
    execute("run_wrds_panel24.py", "prepare")


def build_cpd(workers=None):
    count = config()["gp_workers"] if workers is None else workers
    execute("run_wrds_panel24_cpd_safe.py", "--workers", count)
