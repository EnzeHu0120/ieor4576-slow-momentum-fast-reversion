"""Acquire the fixed WRDS universe or rebuild its snapshot from a web export."""

import pandas as pd


from .features import config

FIELDS = "CalcSeriesCode Date_ Open_ High Low Volume Settlement OpenInterest LicFlag ClsCode DSMnem CalcSeriesName ISOCurrCode ISOCurrDesc RollMethodCode RollMethodDesc PositionFwdCode PositionFwdDesc CalcMthCode trdmonths".split()
KEY = ["CalcSeriesCode", "Date_"]


def query_database(connection, schema=None, meta_table=None):
    """Locate granted columns, quote catalog identifiers and bind the dates and codes."""
    from psycopg import sql

    settings = config()
    cfg = settings["wrds"]
    with connection.cursor() as cur:
        cur.execute(
            "SELECT table_schema,table_name,column_name FROM information_schema.columns "
            "WHERE lower(table_name)=%s OR lower(table_schema||'.'||table_name)=%s",
            (cfg["relation"], (meta_table or "").lower()),
        )
        catalog = {}
        for s, table, col in cur.fetchall():
            catalog.setdefault((s, table), {})[col.lower()] = col
    choices = [
        k for k in catalog if k[1].lower() == cfg["relation"] and (schema is None or k[0] == schema)
    ]
    if len(choices) != 1:
        raise ValueError(
            f"Expected one accessible {cfg['relation']} view. Candidates {choices}. Specify --schema."
        )
    primary = choices[0]
    columns = catalog[primary]
    metadata = tuple(meta_table.split(".")) if meta_table else None
    extras = catalog.get(metadata, {})

    def field(alias, col):
        return sql.Identifier(alias, col)

    if metadata and ("calcseriescode" not in extras or "calcseriescode" not in columns):
        raise ValueError("Expected a metadata table joined on CalcSeriesCode.")
    terms = []
    names = []
    for name in FIELDS:
        key = name.lower()
        if key in columns:
            terms.append(field("d", columns[key]))
        elif key in extras:
            terms.append(field("m", extras[key]))
        elif name in KEY or name == "Settlement":
            raise ValueError(f"Missing required WRDS column {name}.")
        else:
            continue
        names.append(name)
    source = sql.SQL("{} AS d").format(sql.Identifier(*primary))
    if metadata:
        source += sql.SQL(" JOIN {} AS m ON {}={}").format(
            sql.Identifier(*metadata),
            field("d", columns["calcseriescode"]),
            field("m", extras["calcseriescode"]),
        )
    statement = sql.SQL(
        "SELECT DISTINCT {} FROM {} WHERE {} = ANY(%s) AND {} BETWEEN %s AND %s"
    ).format(
        sql.SQL(",").join(terms),
        source,
        field("d", columns["calcseriescode"]),
        field("d", columns["date_"]),
    )
    with connection.cursor(name="group67_wrds_pull") as cur:
        cur.execute(
            statement,
            (settings["universe_codes"], cfg["from"], cfg["through"]),
        )
        while rows := cur.fetchmany(25000):
            yield pd.DataFrame(rows, columns=names, dtype=object)
