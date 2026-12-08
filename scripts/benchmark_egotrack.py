#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

from egotrack.benchmark import write_benchmark


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/benchmark"))
    args = parser.parse_args()
    print(write_benchmark(args.runs, args.output))


if __name__ == "__main__":
    main()
