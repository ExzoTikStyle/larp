#!/usr/bin/env python3
"""Report local LARP_ZONE_TRACE frame and zone timings using only Python 3.9+."""

import argparse
import heapq
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

NS_PER_MS = 1_000_000


def percentile(values, percent, count=None):
    """Nearest rank, with absent zone samples implicitly zero."""
    count = len(values) if count is None else count
    rank = (percent * count + 99) // 100
    index = rank - 1 - (count - len(values))
    return sorted(values)[index] if index >= 0 else 0


@dataclass
class Atom:
    self_ns: int = 0
    total_ns: int = 0
    calls: int = 0
    max_ns: int = 0

    def add(self, row):
        self.self_ns += row["self_ns"]
        self.total_ns += row["total_ns"]
        self.calls += row["calls"]
        self.max_ns = max(self.max_ns, row["max_ns"])


def is_finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def atoms(record, thread_names=None):
    """Group same-name sites, preserving separate thread IDs and queue rows."""
    rows = defaultdict(Atom)
    for kind, lane in (("cpu", "thread"), ("gpu", "queue")):
        items = record.get(kind, [])
        if type(items) is not list:
            raise ValueError(f"expected list for {kind}")
        for row in items:
            if type(row) is not dict:
                raise ValueError(f"expected dict row in {kind}")
            name = row["name"]
            owner_name = row[lane]
            if type(name) is not str or type(owner_name) is not str:
                raise ValueError("expected string zone and lane names")
            if kind == "cpu":
                tid = row["tid"]
                if type(tid) is not int or tid <= 0:
                    raise ValueError(f"invalid tid for {name!r}")
                if thread_names is not None:
                    thread_names[tid] = owner_name
                owner = tid
            else:
                owner = owner_name
            has_file = "file" in row
            has_line = "line" in row
            if has_file != has_line:
                raise ValueError(f"incomplete source location for {name!r}")
            if has_file:
                if type(row["file"]) is not str or not row["file"]:
                    raise ValueError(f"invalid file for {name!r}")
                if type(row["line"]) is not int or row["line"] <= 0:
                    raise ValueError(f"invalid line for {name!r}")
            for key in ("self_ns", "total_ns", "calls", "max_ns"):
                if type(row[key]) is not int or row[key] < 0:
                    raise ValueError(f"invalid {key} for {name!r}")
            rows[kind, owner, name].add(row)
            if kind == "cpu":
                rows[kind, None, name].add(row)
    return rows


class Trace:
    def __init__(self, path, hitches=0):
        self.times = []
        self.samples = defaultdict(list)
        self.worst = []
        self.summary = None
        self.thread_names = {}
        self.totals = defaultdict(Atom)
        self.seen = 0
        self.frames = 0
        with Path(path).open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                try:
                    record = json.loads(line)
                    if type(record) is not dict:
                        raise ValueError("expected JSON object")
                    if self.summary is not None:
                        raise ValueError("data after final summary")
                    if record["kind"] == "summary":
                        self.summary = record
                        self.frames = record["frames"]
                        if type(self.frames) is not int or self.frames < self.seen:
                            raise ValueError("invalid summary frame count")
                        for key in (
                            "dropped_frames",
                            "late_deltas",
                            "dynamic_overflow",
                            "static_overflow",
                            "rejected_gpu_spans",
                        ):
                            if key in record and (type(record[key]) is not int or record[key] < 0):
                                raise ValueError(f"invalid {key}")
                        if "plots" in record:
                            plots = record["plots"]
                            if type(plots) is not dict:
                                raise ValueError("invalid summary plots")
                            for name, stats in plots.items():
                                if type(name) is not str or type(stats) is not dict:
                                    raise ValueError(f"invalid summary plot {name!r}")
                                for stat in ("min", "avg", "max"):
                                    if not is_finite_number(stats[stat]) or (
                                        name == "frame ms" and stats[stat] < 0
                                    ):
                                        raise ValueError(f"invalid summary plot {name!r}.{stat}")
                        # Includes late deltas and frames missed by the file writer.
                        self.totals = atoms(record, self.thread_names)
                    elif record["kind"] == "frame":
                        self._frame(record, number, hitches)
                    else:
                        raise ValueError("unknown record kind")
                except (ValueError, KeyError, TypeError, AttributeError, OverflowError) as error:
                    raise ValueError(f"{path}:{number}: {error}") from error
        if not self.frames:
            raise ValueError(f"{path}: no presented frames")

    def _frame(self, record, number, hitches):
        frame_number = record["frame"]
        if type(frame_number) is not int or frame_number < 1:
            raise ValueError("invalid frame number")
        plots = record["plots"]
        if type(plots) is not dict:
            raise ValueError("invalid plots")
        for name, value in plots.items():
            if type(name) is not str or not is_finite_number(value):
                raise ValueError(f"invalid plot {name!r}")
        ms = plots.get("frame ms")
        if ms is not None and ms < 0:
            raise ValueError("invalid frame ms")
        parsed_atoms = atoms(record, self.thread_names)
        self.seen += 1
        self.frames = self.seen
        for key, row in parsed_atoms.items():
            self.totals[key].add(vars(row))
            self.samples[key].append(row.self_ns)
        if ms is None:  # The first present has no previous present to time.
            return
        self.times.append(ms)
        if hitches:
            heapq.heappush(self.worst, (ms, number, record))
            if len(self.worst) > hitches:
                heapq.heappop(self.worst)

    def mean(self, key):
        return self.totals.get(key, Atom()).self_ns / NS_PER_MS / self.frames


def label(key, thread_names=None):
    kind, owner, name = key
    if kind == "cpu" and type(owner) is int:
        thread = (thread_names or {}).get(owner, f"tid-{owner}")
        lane = f" [{thread!r} #{owner}]"
    elif owner is not None:
        lane = f" [{owner!r}]"
    else:
        lane = ""
    return f"{kind.upper()}{lane} {name!r}"


def sort_key(trace, key):
    kind, owner, name = key
    if kind == "cpu" and owner is not None:
        owner_key = (trace.thread_names.get(owner, ""), owner)
    elif owner is not None:
        owner_key = owner
    else:
        owner_key = ""
    return (-trace.mean(key), name, owner_key)


def overview(trace):
    counts = trace.summary or {}
    print(f"frames={trace.frames} recorded={trace.seen} "
          f"dropped_frames={counts.get('dropped_frames', 'unknown')} "
          f"late_deltas={counts.get('late_deltas', 'unknown')}")
    if trace.summary is None:
        print("No final summary. Means cover recorded frames only.")
    else:
        extras = [
            f"{key}={counts[key]}"
            for key in ("dynamic_overflow", "static_overflow", "rejected_gpu_spans")
            if counts.get(key)
        ]
        if extras:
            print(" ".join(extras))
    if trace.times:
        ranks = " ".join(f"P{p}={percentile(trace.times, p):.3f}" for p in (50, 95, 99))
        print(f"frame ms (n={len(trace.times)}) {ranks} max={max(trace.times):.3f}")
    else:
        print("frame ms unavailable")


def report(trace, top):
    overview(trace)
    for title, kind, lanes in (("CPU", "cpu", False), ("CPU by thread", "cpu", True),
                               ("GPU by queue", "gpu", True)):
        print(f"\n{title}")
        print(" self ms/f  total ms/f    calls/f     max ms  P95 self ms  zone")
        keys = [key for key in trace.totals if key[0] == kind and (key[1] is not None) == lanes]
        for key in sorted(keys, key=lambda k: sort_key(trace, k))[:top]:
            row = trace.totals[key]
            p95 = percentile(trace.samples[key], 95, trace.seen) / NS_PER_MS
            print(f"{trace.mean(key):10.4f} {row.total_ns / NS_PER_MS / trace.frames:11.4f} "
                  f"{row.calls / trace.frames:10.2f} {row.max_ns / NS_PER_MS:10.4f} "
                  f"{p95:12.4f}  {label(key, trace.thread_names)}")

    for ms, _, frame in sorted(trace.worst, reverse=True):
        print(f"\nFrame {frame['frame']}  {ms:.3f} ms")
        print("plots", json.dumps(frame["plots"], ensure_ascii=False, sort_keys=True))
        print("   self ms   total ms    calls     max ms  zone")
        for kind, lane in (("cpu", "thread"), ("gpu", "queue")):
            for row in sorted(
                frame.get(kind, []),
                key=lambda r: (-r["self_ns"], r["name"], r[lane], r["tid"] if kind == "cpu" else 0),
            ):
                owner = row["tid"] if kind == "cpu" else row["queue"]
                names = {row["tid"]: row["thread"]} if kind == "cpu" else None
                source = f" {row['file']}:{row['line']}" if "file" in row else ""
                print(f"{row['self_ns'] / NS_PER_MS:10.4f} {row['total_ns'] / NS_PER_MS:10.4f} "
                      f"{row['calls']:8d} {row['max_ns'] / NS_PER_MS:10.4f}  "
                      f"{label((kind, owner, row['name']), names)}{source}")


def compare(base, candidate):
    for name, trace in (("Base", base), ("Candidate", candidate)):
        print(name)
        overview(trace)
    print("\nSelf ms/frame (candidate minus base)")
    print("      base  candidate      delta  zone")
    keys = {
        key for key in base.totals.keys() | candidate.totals.keys()
        if key[0] == "gpu" or key[1] is None
    }
    deltas = {key: candidate.mean(key) - base.mean(key) for key in keys}
    for key in sorted(keys, key=lambda k: (-abs(deltas[k]), label(k))):
        print(f"{base.mean(key):10.4f} {candidate.mean(key):10.4f} "
              f"{deltas[key]:+10.4f}  {label(key)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", nargs="?", type=Path)
    parser.add_argument("--compare", nargs=2, metavar=("BASE", "CANDIDATE"), type=Path)
    parser.add_argument("--hitches", type=int, default=0, help="detail the N slowest frames")
    parser.add_argument("--top", type=int, default=20, help="rows per section (default 20)")
    args = parser.parse_args(argv)
    if bool(args.trace) == bool(args.compare):
        parser.error("give a trace or --compare BASE CANDIDATE")
    if args.hitches < 0 or args.top < 1 or (args.compare and args.hitches):
        parser.error("use positive --top and nonnegative --hitches with a single trace")
    try:
        if args.compare:
            compare(*(Trace(path) for path in args.compare))
        else:
            report(Trace(args.trace, args.hitches), args.top)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    # Redirected Windows output may use a legacy code page.
    sys.stdout.reconfigure(errors="backslashreplace")
    main()
