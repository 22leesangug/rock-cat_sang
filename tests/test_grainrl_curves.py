import json

import numpy as np
import pytest

from compare_csv import main as compare_main
from grainrl.curves import compare_curves, normalize, read_csv_curve, smooth


def test_spec_boundary_case():
    r = compare_curves([0, 1], [1, 1], [0, 0.4, 0.8, 1], [1, 0.95, 1, 1])
    assert r["max_error"] == pytest.approx(0.05)
    assert r["peak_progress"] == pytest.approx(0.4)
    assert r["mae"] == pytest.approx(0.02)
    assert r["passed"] is True


def test_crossing_curves_area_is_exact():
    r = compare_curves([0, 1], [0.0, 1.0], [0, 1], [1.0, 0.0])
    assert r["mae"] == pytest.approx(0.5)
    assert r["max_error"] == pytest.approx(1.0)


def test_same_curve_different_units_and_sampling():
    x = np.linspace(0, 3, 50)
    r = compare_curves(x, np.sin(x) + 1.5, np.linspace(0, 3000, 400), np.sin(np.linspace(0, 3, 400)) + 1.5)
    assert r["max_error"] < 1e-3 and r["passed"]


def test_height_is_normalised_by_own_maximum():
    r = compare_curves([0, 1], [2, 2], [0, 1], [500, 500])
    assert r["max_error"] == pytest.approx(0.0)


@pytest.mark.parametrize("t,v", [([0, 0], [1, 1]), ([0, 1], [1, -1]), ([0, 1], [0, 0]),
                                 ([0], [1]), ([0, 1], [1, float("nan")])])
def test_invalid_curves_rejected(t, v):
    with pytest.raises(ValueError):
        normalize(t, v)


def test_smooth_keeps_endpoints_and_height():
    x = np.linspace(0, 1, 200)
    y = np.where(x < 0.5, 1.0, 0.2)
    gx, gy = smooth(x, y, 0.02)
    assert gy.max() == pytest.approx(1.0) and gx[0] == 0 and gx[-1] == 1
    assert np.all(np.diff(gy) <= 1e-9)           # a falling step stays monotone


def test_csv_cli(tmp_path, capsys):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("time,value\n0,1\n1,1\n", encoding="utf-8")
    b.write_text("time,value\n0,1\n0.4,0.95\n0.8,1\n1,1\n", encoding="utf-8")
    assert compare_main([str(a), str(b)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is True and out["peak_progress"] == pytest.approx(0.4)


def test_csv_header_and_duplicate_time_rejected(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("t,v\n0,1\n1,1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_csv_curve(bad)
    dup = tmp_path / "dup.csv"
    dup.write_text("time,value\n0,1\n0,1\n1,1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_csv_curve(dup)
    assert compare_main([str(bad), str(dup)]) == 2
