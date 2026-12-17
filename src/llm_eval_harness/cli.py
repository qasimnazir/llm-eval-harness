"""Command line entry point: `llm-eval validate <dataset.jsonl>`."""

from __future__ import annotations

import argparse
import sys

from .dataset import DatasetError, load_dataset


def _validate(args: argparse.Namespace) -> int:
    try:
        ds = load_dataset(args.path)
    except DatasetError as exc:
        print(exc, file=sys.stderr)
        return 1
    except FileNotFoundError:
        print(f"{args.path}: file not found", file=sys.stderr)
        return 1
    print(f"{ds.name}: {len(ds)} cases, fingerprint {ds.fingerprint}")
    for tag, n in ds.tag_counts().items():
        print(f"  {tag}: {n}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="llm-eval")
    sub = parser.add_subparsers(dest="command", required=True)
    p_val = sub.add_parser("validate", help="check a golden dataset file")
    p_val.add_argument("path")
    p_val.set_defaults(func=_validate)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
