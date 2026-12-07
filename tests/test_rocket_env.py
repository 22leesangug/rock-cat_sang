"""rocket_env 테스트: mock 환경 점검, 비정상 형상 음의 보상 종료, openMotor 1회 해석(설치 시만)."""
import sys
from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rocket_grain_env"))
sys.path.insert(0, str(ROOT))  # benchmark_openmotor_fixed 임포트용

from rocket_env import (  # noqa: E402
    RocketGrainEnv,
    SimulationError,
    SlotGrain,
    make_simulator,
    mock_simulate,
    openmotor_simulate,
    srm_simulate,
)
from rocket_env import geometry  # noqa: E402

REF_RIC = ROOT / "vendor" / "openMotor" / "test" / "data" / "regression" / "simple" / "motor.ric"
OPENMOTOR_SRC = ROOT / "vendor" / "openMotor"


def _openmotor_available() -> bool:
    if not (OPENMOTOR_SRC / "motorlib" / "motor.py").is_file():
        return False
    sys.path.insert(0, str(OPENMOTOR_SRC))
    try:
        from motorlib.motor import Motor  # noqa: F401
    except Exception:
        return False
    return True


def test_mock_env_passes_env_checker():
    check_env(RocketGrainEnv(simulate=mock_simulate), skip_render_check=True)


def test_invalid_shape_terminates_with_negative_reward():
    target = (np.linspace(0.0, 1.0, 50), np.full(50, 1000.0))
    # 시작 형상: N·2f = 0.0280 < 0.9·2π·Ri ≈ 0.02827 (유효, 겹침 한계 바로 아래)
    start = SlotGrain(N=7, Ri=0.005, w=0.010, f=0.002)
    assert start.is_valid()
    env = RocketGrainEnv(simulate=mock_simulate, max_steps=5)
    env.reset(seed=0, options={"target": target, "initial_grain": start})
    # f를 한 칸 키우면(→0.00215) 슬롯끼리 겹쳐 비정상 형상
    _, reward, terminated, _, info = env.step(np.array([1, 1, 1, 2]))
    assert info["invalid"] is True
    assert terminated is True
    assert reward < 0


def test_R0_matches_reference_motor_grain_diameter():
    pytest.importorskip("yaml")
    if not REF_RIC.is_file():
        pytest.skip("vendor/openMotor 기준 .ric 없음")
    from benchmark_openmotor_fixed import load_upstream_fixture

    data = load_upstream_fixture(REF_RIC)
    diameter = data["grains"][0]["properties"]["diameter"]
    assert geometry.R0 == pytest.approx(diameter / 2)


requires_openmotor = pytest.mark.skipif(
    not _openmotor_available(),
    reason="openMotor 미설치/미빌드 (vendor/openMotor, Cython 확장 필요)",
)


@requires_openmotor
def test_openmotor_single_run_succeeds():
    t, F = openmotor_simulate(SlotGrain(N=6, Ri=0.015, w=0.015, f=0.004))
    assert len(t) > 1
    assert np.all(np.isfinite(t)) and np.all(np.isfinite(F))


def _srm_available() -> bool:
    if not _openmotor_available():
        return False
    try:
        import srm_sim  # noqa: F401
    except Exception:
        return False
    return True


requires_srm = pytest.mark.skipif(not _srm_available(), reason="srm_sim 또는 openMotor 미설치")
SAMPLE = SlotGrain(N=6, Ri=0.012, w=0.010, f=0.003)


@requires_srm
def test_srm_backend_matches_direct_openmotor():
    """같은 Finocyl 입력이면 srm_sim 경유 결과가 motorlib 직접 호출과 같아야 한다."""
    t_direct, f_direct = openmotor_simulate(SAMPLE, {"mapDim": 250})
    t_srm, f_srm = srm_simulate(SAMPLE, map_dim=250)
    assert np.allclose(t_direct, t_srm) and np.allclose(f_direct, f_srm)


@requires_srm
def test_paper_slot_grain_is_close_to_finocyl_approximation():
    """논문 단면(끝이 반원)과 Finocyl 근사(끝이 직각)는 총역적이 5% 이내로 가깝다."""
    t_fin, f_fin = srm_simulate(SAMPLE, map_dim=250)
    t_slot, f_slot = srm_simulate(SAMPLE, map_dim=250, grain_model="slot")
    impulse_fin, impulse_slot = np.trapz(f_fin, t_fin), np.trapz(f_slot, t_slot)
    assert abs(impulse_slot - impulse_fin) / impulse_fin < 0.05


@requires_srm
def test_srm_rejects_out_of_range_map_dim():
    with pytest.raises(SimulationError):
        srm_simulate(SAMPLE, map_dim=100)


def test_make_simulator_rejects_unknown_names():
    assert make_simulator("mock") is mock_simulate
    with pytest.raises(ValueError):
        make_simulator("nope")
    with pytest.raises(ValueError):
        make_simulator("openmotor", grain_model="slot")
