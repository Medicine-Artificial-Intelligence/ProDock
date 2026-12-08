"""Run the five EGFR inspection queries and compare every answer with the raw-file reference."""

import argparse
from contextlib import closing
import gzip
import json
from pathlib import Path
import sqlite3
import time

from application_queries import sql_query

DATA = Path(__file__).resolve().parent / "data"


def load_projection(db):
    with gzip.open(DATA / "application.json.gz") as stream:
        tables = json.load(stream)
    for name, table in tables.items():
        columns = table["columns"]
        if not all(key.isidentifier() for key in [name, *columns]):
            raise ValueError("Invalid projection schema")
        db.execute(f"CREATE TABLE {name} ({', '.join(columns)})")
        db.executemany(f"INSERT INTO {name} VALUES ({', '.join('?' for _ in columns)})", table["rows"])
    db.execute("CREATE INDEX events_by_pose ON interactions(pose_db_id)")
    db.execute("CREATE INDEX rows_by_pose ON poses(pose_id)")
    db.execute("CREATE INDEX scores_by_pose ON pose_scores(pose_db_id)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, help="Full EGFR application SQLite database")
    parser.add_argument("--answers", type=Path, help="Write all answer keys as JSON")
    args = parser.parse_args()
    uri = args.database.resolve().as_uri() + "?mode=ro" if args.database else ":memory:"
    with gzip.open(DATA / "query-oracle.json.gz") as stream:
        oracle = json.load(stream)
    answers = {}
    with closing(sqlite3.connect(uri, uri=bool(args.database))) as db:
        if not args.database:
            load_projection(db)
        for name, expected in oracle.items():
            start = time.perf_counter()
            answers[name] = sql_query(db, name)
            if answers[name] != expected:
                raise ValueError(f"{name} differs from the independent reference")
            keys = answers[name]
            summary = {k: len(v) for k, v in keys.items()} if isinstance(keys, dict) else len(keys)
            print(name, summary, f"{time.perf_counter() - start:.3f} s", flush=True)
    if args.answers:
        args.answers.write_text(json.dumps(answers, indent=2) + "\n")


if __name__ == "__main__":
    main()
