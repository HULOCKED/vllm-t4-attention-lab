"""Summarize aten::mm shapes from a PyTorch profiler Chrome trace."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path, help=".json.gz Chrome trace")
    args = parser.parse_args()

    with gzip.open(args.trace, "rt", encoding="utf-8") as f:
        trace = json.load(f)

    stats = defaultdict(lambda: {"count": 0, "trace_us": 0.0})

    for event in trace.get("traceEvents", []):
        if event.get("name") != "aten::mm":
            continue

        dims = tuple(
            tuple(dim)
            for dim in event.get("args", {}).get("Input Dims", [])
        )
        stats[dims]["count"] += 1
        stats[dims]["trace_us"] += float(event.get("dur", 0.0))

    print("aten::mm shape summary")
    print("shape | count | trace_ms | trace_avg_us")
    print("--- | ---: | ---: | ---:")

    for dims, item in sorted(
        stats.items(),
        key=lambda pair: pair[1]["trace_us"],
        reverse=True,
    ):
        avg_us = item["trace_us"] / item["count"]
        print(
            f"{dims} | {item['count']} | "
            f"{item['trace_us'] / 1000.0:.3f} | {avg_us:.3f}"
        )

    print()
    print("Note: trace_ms is host-side event duration. It is not CUDA total.")


if __name__ == "__main__":
    main()
