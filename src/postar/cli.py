from __future__ import annotations

import argparse
import sys

from .io import dump_json, load_archive, load_candidates, load_json
from .selector import POSTARSelector


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="postar")
    subparsers = parser.add_subparsers(dest="command", required=True)
    recommend = subparsers.add_parser("recommend")
    recommend.add_argument("--task", required=True, choices=["classification", "forecasting", "anomaly_detection", "anomaly"])
    recommend.add_argument("--profile", required=True)
    recommend.add_argument("--candidates", required=True)
    recommend.add_argument("--archive")
    recommend.add_argument("--frontier-size", type=int, default=8)
    recommend.add_argument("--max-rounds", type=int, default=3)
    recommend.add_argument("--output")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "recommend":
        selector = POSTARSelector(frontier_size=args.frontier_size, max_rounds=args.max_rounds)
        result = selector.recommend(
            task_type=args.task,
            profile=load_json(args.profile),
            candidates=load_candidates(args.candidates),
            archive_records=load_archive(args.archive),
        )
        text = dump_json(result.to_dict(), args.output)
        if args.output is None:
            sys.stdout.write(text + "\n")
