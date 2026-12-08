"""Pull selected futures data through the user's authorized WRDS PostgreSQL account."""
import argparse
import os
from pathlib import Path
import sys
import tempfile
import pandas as pd
import psycopg
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from project.wrds_pull import query_database, FIELDS, KEY

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schema")
    parser.add_argument("--metadata-table")
    parser.add_argument("--output", type=Path, default=Path("data/raw/wrds_panel.csv"))
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new output path for a fresh pull.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with psycopg.connect(host=os.getenv("PGHOST","wrds-pgdata.wharton.upenn.edu"),
                         port=os.getenv("PGPORT","9737"),dbname=os.getenv("PGDATABASE","wrds"),
                         sslmode="require",connect_timeout=20) as conn:
        panels=list(query_database(conn,args.schema,args.metadata_table))
    if not panels:
        raise ValueError("The query returned zero rows.")
    frame=pd.concat(panels)[FIELDS].drop_duplicates().sort_values(KEY)
    if frame.duplicated(KEY).any() or frame.Settlement.isna().any() or frame.CalcSeriesCode.nunique()!=24:
        raise ValueError("Incomplete or inconsistent selected panel.")
    with tempfile.NamedTemporaryFile(dir=args.output.parent,delete=False,suffix=".csv") as temp:
        stage=Path(temp.name)
    try:
        frame.to_csv(stage,index=False)
        stage.replace(args.output)
    finally:
        stage.unlink(missing_ok=True)
