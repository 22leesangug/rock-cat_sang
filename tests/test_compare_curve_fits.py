import unittest

from scripts.compare_curve_fits import compare_fits, rank_fits


class FitRankingTest(unittest.TestCase):
    def test_concentrated_error_and_pass_priority(self):
        # All three pairs are possible for nonnegative absolute error (MAE <= max).
        rows = [
            dict(segments=3, max_error=.08, mae=.001, error=.825, passed=False),
            dict(segments=4, max_error=.054, mae=.018, error=.99, passed=False),
            dict(segments=6, max_error=.05, mae=.02, error=1., passed=True),
        ]
        rank_fits(rows, .05)
        self.assertEqual([r["rank"] for r in rows], [3, 2, 1])
        self.assertAlmostEqual(rows[0]["excess"], .6)

    def test_perfect_fits_prefer_fewer_segments(self):
        rows = compare_fits([0, 1], [1, 1])
        self.assertEqual([r["rank"] for r in rows], [1, 2, 3, 4])
        self.assertTrue(all(r["passed"] and r["adjusted_cost"] == 0 for r in rows))
