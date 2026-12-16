"""Select the Phase 1 universe and hand the local WRDS panel to feature preparation."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from . import paths
from .features import config
from .wrds_pull import FIELDS, KEY, query_database

REQUIRED = [*KEY, "Settlement"]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def universe():
    cfg = config()
    markets = pd.read_csv(paths.ROOT / cfg["universe_file"])
    if (
        markets.code.tolist() != cfg["universe_codes"]
        or markets.code.nunique() != 24
        or markets.isna().any().any()
    ):
        raise ValueError("Universe list must match all 24 configured codes exactly.")
    return markets


def select_panel(chunks):
    """Accept a wider WRDS export, preserve lexical levels and reject conflicting keys."""
    codes = set(universe().code.astype(str))
    dates = config()["wrds"]
    selected = []
    for chunk in chunks:
        chunk = chunk.rename(columns={name.lower(): name for name in FIELDS})
        if not set(REQUIRED).issubset(chunk.columns) or chunk.columns.has_duplicates:
            raise ValueError(f"Expected unambiguous WRDS columns {REQUIRED}.")
        block = chunk[[c for c in FIELDS if c in chunk]].fillna("").astype(str)
        block = block.loc[block.CalcSeriesCode.isin(codes)]
        pd.to_datetime(block.Date_, format="%Y-%m-%d", errors="raise")
        selected.append(block[block.Date_.between(dates["from"], dates["through"])])
    if not selected:
        raise ValueError("WRDS returned no observations.")
    panel = pd.concat(selected).drop_duplicates().sort_values(KEY)
    if panel.duplicated(KEY).any():
        raise ValueError("Conflicting observations at a repeated market/date key.")
    if set(panel.CalcSeriesCode) != codes:
        raise ValueError("Missing one or more of the 24 selected markets.")
    if not np.isfinite(pd.to_numeric(panel.Settlement, errors="raise")).all():
        raise ValueError("Missing or nonfinite settlement.")
    return panel


def read_export(source):
    with pd.read_csv(source, dtype=str, keep_default_na=False, chunksize=80000) as chunks:
        return select_panel(chunks)


def acquire(output=paths.RAW_PANEL, export=None, schema=None, metadata_table=None):
    """Publish a fully validated local CSV. A rerun may reuse identical bytes."""
    if export is not None:
        panel = read_export(export)
    else:
        import psycopg

        with psycopg.connect(
            host=os.getenv("PGHOST", "wrds-pgdata.wharton.upenn.edu"),
            port=os.getenv("PGPORT", "9737"),
            dbname=os.getenv("PGDATABASE", "wrds"),
            sslmode="require",
            connect_timeout=20,
        ) as conn:
            panel = select_panel(query_database(conn, schema, metadata_table))

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "panel.csv"
        panel.to_csv(stage, index=False, lineterminator="\n")
        digest = sha(stage)
        cfg = config()["wrds"]
        if (
            export
            and sha(export) == cfg["historical_export_sha256"]
            and digest != cfg["historical_panel_sha256"]
        ):
            raise ValueError("The original WRDS export failed the Phase 1 panel hash check.")
        if output.exists():
            if sha(output) != digest:
                raise FileExistsError(f"Different local data already at {output}. Use a new path.")
        else:
            stage.rename(output)
    print(f"WRDS panel: {len(panel)} rows, 24 markets. SHA-256 {digest}", flush=True)


def prepare_snapshot(panel):
    """Validate even pre-existing step 01 output before staging a private runtime."""
    if not panel.is_file():
        raise FileNotFoundError(f"Missing {panel}. Run scripts/01_get_data.py first.")
    frame = read_export(panel)
    snapshot = paths.SNAPSHOT
    snapshot.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=snapshot) as tmp:
        source = Path(tmp) / "source_daily.csv"
        frame.to_csv(source, index=False, lineterminator="\n")
        previous = paths.RUNS / "preparation/preparation_config.json"
        if previous.exists() and json.loads(previous.read_text())["raw_sha256"] != sha(source):
            raise ValueError("WRDS vintage changed. Start a clean working tree for a new study.")
        source.replace(snapshot / source.name)
    info = {"assets": universe().to_dict("records")}
    (snapshot / "universe24.json").write_text(json.dumps(info, indent=2) + "\n")


def add_source_options(parser):
    parser.add_argument("--export", type=Path, help="Authorized WRDS CSV or single-CSV ZIP.")
    parser.add_argument("--schema", help="Schema of the WRDS daily view.")
    parser.add_argument("--metadata-table", help="Optional static WRDS schema.table.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_source_options(parser)
    parser.add_argument("--output", type=Path, default=paths.RAW_PANEL)
    args = parser.parse_args()
    acquire(**vars(args))
