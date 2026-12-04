import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from scripts import aggregate, plot_training


class ReportInputTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.val = self.root / "val_log.csv"
        self.train = self.root / "train_log.csv"

    def test_invalid_validation_values(self):
        header = ",".join(plot_training.VAL_COLUMNS)
        for token in ["broken", "nan", "inf"]:
            with self.subTest(token=token):
                self.val.write_text(f"{header}\n10,.2,.1,.5\n20,{token},.1,.6\n")
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    self.assertEqual(plot_training.main(["--run-dir", str(self.root)]), 2)
                self.assertIn("val_log.csv:3: max_error", err.getvalue())
                self.assertFalse((self.root / "training_curves.png").exists())

    def test_plot_points_and_moving_average(self):
        header = ",".join(plot_training.TRAIN_COLUMNS) + "\n"
        rows = ["10,L1,.9,.7,0\n", "20,L1,.7,.5,1\n", "30,L1,.5,.3,1\n"]
        for count, expected, steps in [(1, [.7], [10]), (2, [.6], [20]), (3, [.6,.4], [20,30])]:
            with self.subTest(count=count):
                self.train.write_text(header + "".join(rows[:count]))
                with patch.object(plt, "close"):
                    self.assertEqual(plot_training.main(["--run-dir", str(self.root), "--window", "2"]), 0)
                    axes = plt.gcf().axes
                    line = axes[1].lines[0]
                    self.assertEqual(line.get_xdata().tolist(), steps)
                    for got, wanted in zip(line.get_ydata(), expected):
                        self.assertAlmostEqual(got, wanted)
                    if count <= 2:
                        self.assertEqual(line.get_marker(), "o")
                        self.assertEqual(axes[2].lines[0].get_marker(), "o")
                plt.close("all")
                self.assertGreater((self.root / "training_curves.png").stat().st_size, 1000)

    def test_partial_tail_and_interior(self):
        header = ",".join(plot_training.TRAIN_COLUMNS) + "\n"
        self.train.write_text(header + "10,L1,.9,.7,0\n20,L1,.7")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            data = plot_training.read_csv(self.train, plot_training.TRAIN_COLUMNS)
        self.assertEqual(data["timesteps"].tolist(), [10])
        self.assertIn("train_log.csv:3", err.getvalue())
        with self.train.open("a") as f:
            f.write("\n30,L1,.5,.3,1")
        with self.assertRaisesRegex(ValueError, "train_log.csv:3: missing final_max_error"):
            plot_training.read_csv(self.train, plot_training.TRAIN_COLUMNS)

    def test_invalid_summary_rate(self):
        folder = self.root / "eval-best"
        folder.mkdir()
        for value in [1.4, -.1, "0.5", True, float("nan")]:
            with self.subTest(value=value):
                (folder / "summary.json").write_text(json.dumps(
                    {"levels": {"L1": {"ppo": {"pass_rate_official": value}}}}))
                with self.assertRaisesRegex(SystemExit, r"L1\.ppo\.pass_rate_official"):
                    aggregate.main([str(self.root), "--allow-mismatch"])
