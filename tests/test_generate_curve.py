import unittest

import numpy as np

from scripts.generate_curve import _segment_widths, generate_curve


class CurveTest(unittest.TestCase):
    def test_resolution_preserves_values_and_extrema(self):
        for seed in range(100):
            x, y = generate_curve(seed, 101)
            self.assertEqual((x[0], x[-1], y.max()), (0, 1, 1))
            self.assertTrue(np.all(y >= 0))
            for points in (201, 301):
                xx, yy = generate_curve(seed, points)
                stride = (points - 1) // 100
                np.testing.assert_allclose(xx[::stride], x)
                np.testing.assert_allclose(yy[::stride], y)

    def test_seed_reproduces_default_sampling(self):
        for seed in range(10):
            x, y = generate_curve(seed)
            xx, yy = generate_curve(seed)
            np.testing.assert_array_equal(xx, x)
            np.testing.assert_array_equal(yy, y)

    def test_unsupported_grid(self):
        with self.assertRaises(ValueError):
            generate_curve(0, 100)

    def test_legacy_widths_keep_common_samples(self):
        for seed in range(100):
            x, y = generate_curve(seed, 101, width_mode="balanced")
            xx, yy = generate_curve(seed, 301, width_mode="balanced")
            np.testing.assert_allclose(xx[::3], x)
            np.testing.assert_allclose(yy[::3], y)
            self.assertTrue(np.all(np.isfinite(y)) and np.all(y >= 0))
            self.assertEqual(y.max(), 1)

    def test_unknown_width_mode(self):
        with self.assertRaises(ValueError):
            generate_curve(0, width_mode="unknown")

    def test_width_budget(self):
        rng = np.random.default_rng(7)
        for count in range(3, 7):
            for _ in range(100):
                widths = _segment_widths(rng, count, "varied")
                self.assertEqual(len(widths), count)
                self.assertEqual(sum(widths), 100)
                self.assertTrue(np.all(widths >= 6) and np.all(widths % 2 == 0))
