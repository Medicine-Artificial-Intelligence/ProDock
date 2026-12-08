"""Rebuild a fresh EGFR store and audit its molecules, scores and retained contact events."""

import argparse
import json
from pathlib import Path
from store_benchmark import build_database, query_benchmark

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path, help="egfr/application.sqlite from the large archive")
    parser.add_argument("--out", type=Path, required=True, help="Fresh directory")
    parser.add_argument("--compounds", type=int, choices=[100, 250, 500, 1000], default=100)
    parser.add_argument("--all-ranks", action="store_true")
    parser.add_argument("--events", action="store_true")
    args = parser.parse_args()
    ids = json.loads((HERE / "data/storage-order.json").read_text())[: args.compounds]
    args.out.mkdir(parents=True, exist_ok=False)
    dest = args.out / "poses.sqlite"
    top10 = not args.all_ranks
    metrics = build_database(
        args.database,
        dest,
        ids,
        full_events=args.events,
        run_config={"maximum_retained_rank": 10 if top10 else None},
        top10=top10,
    )
    if args.events:
        metrics["queries"] = query_benchmark(args.database, dest, ids, top10=top10)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(
        "poses",
        metrics["valid_poses"],
        "events",
        metrics["events"],
        "closed GiB",
        dest.stat().st_size / 2**30,
        "insert seconds",
        metrics["public_insert_seconds"],
    )


if __name__ == "__main__":
    main()
