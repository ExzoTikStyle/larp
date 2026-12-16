"""Synthetic zone trace fixtures, independently timed in milliseconds."""

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import zone_trace as z


def cpu(ms, thread="main", name="work", tid=1, **extra):
    row = dict(tid=tid, thread=thread, name=name, calls=1, self_ns=ms * 1_000_000,
               total_ns=ms * 2_000_000, max_ns=ms * 2_000_000)
    row.update(extra)
    return row


def gpu(ms, queue="main", name="work"):
    return dict(queue=queue, name=name, calls=1, self_ns=ms * 1_000_000,
                total_ns=ms * 2_000_000, max_ns=ms * 2_000_000)


def frame(number, ms, rows=()):
    return dict(kind="frame", frame=number, cpu=list(rows), gpu=[gpu(2)],
                plots={"frame ms": ms, "draws": 7} if ms is not None else {})


class ZoneTraceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def data(self, *rows, name="run"):
        path = self.root / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return str(path)

    def cli(self, *args):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            z.main(args)
        return buf.getvalue()

    def test_sparse_nearest_rank_and_unmeasured_first_present(self):
        self.assertEqual(z.percentile([5], 95, 20), 0)
        self.assertEqual(z.percentile([5], 99, 20), 5)
        path = self.data(frame(1, None), frame(2, 20), frame(3, 10))
        text = self.cli(path)
        self.assertIn("P50=10.000 P95=20.000 P99=20.000 max=20.000", text)
        self.assertIn("No final summary", text)

    def test_same_name_sites_threads_and_queues(self):
        path = self.data(
            frame(1, 10, [cpu(1), cpu(2), cpu(3, "worker", tid=2), cpu(4, "worker", tid=3)]),
            frame(2, 20),
        )
        trace = z.Trace(path)
        key = ("cpu", None, "work")
        self.assertEqual(trace.mean(key), 5)
        self.assertEqual(trace.totals[key], z.Atom(10_000_000, 20_000_000, 4, 8_000_000))
        self.assertEqual(trace.mean(("cpu", 1, "work")), 1.5)
        self.assertEqual(trace.mean(("cpu", 2, "work")), 1.5)
        self.assertEqual(trace.mean(("cpu", 3, "work")), 2)
        self.assertEqual(trace.mean(("gpu", "main", "work")), 2)
        self.assertEqual(trace.samples[key], [10_000_000])
        report = self.cli(path, "--hitches", "1")
        self.assertIn("CPU ['worker' #2] 'work'", report)
        self.assertIn("CPU ['worker' #3] 'work'", report)

    def test_summary_recovers_late_and_dropped_totals(self):
        path = self.data(frame(1, 10, [cpu(1)]),
                         dict(kind="summary", frames=2, dropped_frames=1, late_deltas=3,
                              rejected_gpu_spans=4, cpu=[cpu(6)], gpu=[gpu(4)]))
        trace = z.Trace(path)
        self.assertEqual(trace.mean(("cpu", None, "work")), 3)
        self.assertEqual(trace.samples["cpu", None, "work"], [1_000_000])
        text = self.cli(path)
        self.assertIn("dropped_frames=1 late_deltas=3", text)
        self.assertIn("rejected_gpu_spans=4", text)

    def test_renamed_worker_retains_historical_p95_with_summary(self):
        summary_row = dict(
            tid=2,
            thread="title: records lists",
            name="record",
            calls=2,
            self_ns=12_000_000,
            total_ns=24_000_000,
            max_ns=20_000_000,
        )
        path = self.data(
            frame(1, 20, [cpu(10, "thread-7", "record", tid=2)]),
            frame(2, 10, [cpu(2, "title: records lists", "record", tid=2)]),
            dict(
                kind="summary",
                frames=2,
                dropped_frames=0,
                late_deltas=0,
                cpu=[summary_row],
                gpu=[gpu(4)],
            ),
        )
        trace = z.Trace(path)
        self.assertEqual(trace.samples[("cpu", 2, "record")], [10_000_000, 2_000_000])
        report = self.cli(path)
        self.assertRegex(
            report,
            r"6\.0000\s+12\.0000\s+1\.00\s+20\.0000\s+10\.0000\s+CPU \['title: records lists' #2\] 'record'",
        )

    def test_hitches_tiebreak_ignores_gpu_null_tid(self):
        g1 = gpu(3, queue="graphics", name="pass")
        g1["tid"] = None
        g2 = gpu(3, queue="graphics", name="pass")
        path = self.data(
            dict(kind="frame", frame=1, cpu=[], gpu=[g1, g2], plots={"frame ms": 25.0}),
        )
        report = self.cli(path, "--hitches", "1")
        detail = report.split("\nFrame ")[1]
        self.assertTrue(detail.startswith("1  25.000 ms"))
        self.assertEqual(detail.count("GPU ['graphics'] 'pass'"), 2)

    def test_hitch_includes_all_atoms_and_plots_despite_top_limit(self):
        path = self.data(
            frame(1, 11),
            frame(2, 30, [cpu(5, file="src/submit.rs", line=42), cpu(1, name="small")]),
            frame(3, 10),
        )
        detail = self.cli(path, "--top", "1", "--hitches", "1").split("\nFrame ")[1:]
        self.assertEqual(len(detail), 1)
        self.assertTrue(detail[0].startswith("2  30.000 ms"))
        for item in ('"draws": 7', "'small'", "GPU ['main']", "CPU ['main' #1] 'work' src/submit.rs:42"):
            self.assertIn(item, detail[0])

    def test_compare_handles_missing_atoms_different_counts_and_tid_changes(self):
        base = self.data(frame(1, 1, [cpu(1, "worker", "work", tid=1), cpu(2, "worker", "work", tid=2), cpu(1, name="removed")]))
        candidate = self.data(
            frame(1, 2, [cpu(1, "worker", "work", tid=7), cpu(1, "worker", "work", tid=8), cpu(1, name="new")]),
            frame(2, 3),
            name="other",
        )
        text = self.cli("--compare", base, candidate)
        self.assertIn("-2.0000  CPU 'work'", text)
        self.assertIn("-1.0000  CPU 'removed'", text)
        self.assertIn("+0.5000  CPU 'new'", text)
        self.assertNotIn("#", text)

    def test_redirected_output_handles_unicode_names_on_legacy_code_pages(self):
        path = self.data(frame(1, 10, [cpu(1, name="λ")]))
        result = subprocess.run(
            [sys.executable, "-X", "utf8=0", z.__file__, path], capture_output=True,
            env={**os.environ, "PYTHONIOENCODING": "ascii"}, check=True)
        self.assertIn(b"\\u03bb", result.stdout)

    def test_invalid_frame_and_source_location_validation(self):
        bad_rows = (
            {"kind": "bad"},
            frame(2, float("nan")),
            frame(2, -1),
            frame(2, True),
            frame(2, False),
            frame(0, 2),
            frame(-1, 2),
            frame(True, 2),
            frame(2, 2, [{}]),
            frame(2, 2, [cpu(1, file="src/a.rs")]),
            frame(2, 2, [cpu(1, line=12)]),
            frame(2, 2, [cpu(1, file="", line=12)]),
            frame(2, 2, [cpu(1, file="src/a.rs", line=0)]),
            frame(2, 2, [cpu(1, file="src/a.rs", line=True)]),
            frame(2, 2, [cpu(1, tid=0)]),
            frame(2, 2, [cpu(1, tid=-1)]),
            frame(2, 2, [cpu(1, tid=True)]),
            frame(2, 2, [{**cpu(1), "calls": True}]),
            dict(kind="frame", frame=2, cpu="bad", gpu=[], plots={}),
            dict(kind="frame", frame=2, cpu=[], gpu="bad", plots={}),
            dict(kind="frame", frame=2, cpu=[], gpu=[], plots=[]),
            dict(kind="frame", frame=2, cpu=[], gpu=[], plots={"draws": True}),
            dict(kind="summary", frames=1, rejected_gpu_spans=True, cpu=[], gpu=[]),
            dict(kind="summary", frames=1, rejected_gpu_spans=-1, cpu=[], gpu=[]),
            dict(kind="summary", frames=True, cpu=[], gpu=[]),
            dict(kind="summary", frames=1, cpu=[], gpu=[], plots=[]),
            dict(kind="summary", frames=1, cpu=[], gpu=[], plots={"draws": {"min": 0, "avg": float("nan"), "max": 1}}),
            dict(kind="summary", frames=1, cpu=[], gpu=[], plots={"frame ms": {"min": -0.5, "avg": 1.0, "max": 2.0}}),
            dict(kind="summary", frames=1, cpu=[], gpu=[], plots={"frame ms": {"min": 0.0, "avg": -1.0, "max": 2.0}}),
            dict(kind="frame", frame=2, cpu=[{k: v for k, v in cpu(1).items() if k != "tid"}], gpu=[], plots={}),
            dict(kind="frame", frame=2, cpu=[], gpu=[{**gpu(1), "self_ns": False}], plots={}),
            123,
        )
        for bad in bad_rows:
            path = self.data(frame(1, 1), bad)
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "run:2:"):
                    z.Trace(path, hitches=1)
        with self.assertRaisesRegex(ValueError, "no presented frames"):
            z.Trace(self.data())

    def test_incomplete_source_location_never_raises_keyerror_under_hitches_cli(self):
        path = self.data(frame(1, 10, [cpu(1, file="src/a.rs")]))
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                self.cli(path, "--hitches", "1")
        self.assertNotEqual(ctx.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
