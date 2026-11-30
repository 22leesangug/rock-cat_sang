import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.report_output import report_directory


class ReportRegressionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dest = self.root / "eval-best"

    def test_competing_writer_and_retry(self):
        with report_directory(self.dest) as first:
            (first / "marker").write_text("complete")
            with self.assertRaisesRegex(RuntimeError, "Another evaluation"):
                with report_directory(self.dest):
                    self.fail("competing writer acquired lock")
        with self.assertRaises(ValueError):
            with report_directory(self.dest):
                raise ValueError("interrupted before publication")
        self.assertEqual((self.dest / "marker").read_text(), "complete")

    def test_hard_exit_between_renames(self):
        with report_directory(self.dest) as staging:
            (staging / "marker").write_text("old")
        code = """
import os, sys
from pathlib import Path
from scripts.report_output import report_directory
dest = Path(sys.argv[1])
with report_directory(dest):
    dest.rename(dest.with_name(".eval-best.old"))
    os._exit(78)
"""
        base = Path(__file__).resolve().parents[1]
        child = subprocess.run([sys.executable, "-c", code, str(self.dest)], cwd=base)
        self.assertEqual(child.returncode, 78)
        with report_directory(self.dest) as staging:
            self.assertEqual((self.dest / "marker").read_text(), "old")
            (staging / "marker").write_text("new")
        self.assertEqual((self.dest / "marker").read_text(), "new")

    def compare(self, *args):
        script = Path(__file__).resolve().parents[1] / "compare_csv.py"
        return subprocess.run([sys.executable, str(script), str(self.root / "a.csv"),
                               str(self.root / "b.csv"), *args], capture_output=True, text=True)

    def test_csv_extreme_range_and_invalid_tolerances(self):
        (self.root / "a.csv").write_text("time,value\n-1e308,0\n0,1\n1e308,0\n")
        (self.root / "b.csv").write_text("time,value\n0,0\n0.5,1\n1,0\n")
        result = self.compare()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["max_error"], 0)
        for flag in ["--max-error-tol", "--mae-tol"]:
            for value in ["inf", "nan", "-1"]:
                with self.subTest(flag=flag, value=value):
                    result = self.compare(flag, value)
                    self.assertEqual(result.returncode, 2)
                    self.assertIn("error", json.loads(result.stderr))
