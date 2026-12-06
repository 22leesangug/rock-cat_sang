"""시뮬레이터 인터페이스.

환경(env)은 아래 약속만 지키는 함수라면 무엇이든 받는다.

    simulate(grain: SlotGrain) -> (time: np.ndarray [s], thrust: np.ndarray [N])
    해석이 불가능하면 SimulationError를 던진다.

- mock_simulate : 호진의 openMotor 연동이 끝나기 전까지 쓰는 가짜 시뮬레이터.
                  물리적으로 정확하지 않다. 환경·학습 코드가 돌아가는지 확인하는 용도.
- openmotor_simulate : 논문 변수(N, Ri, w, f) → openMotor Finocyl 파라미터로 변환한 뒤
                  vendor/openMotor의 motorlib를 직접 호출한다.
- 월드 모델(대리모델)을 쓰게 되면 같은 시그니처의 함수로 만들어 끼우면 된다.
"""
import copy
import functools
import sys
import warnings
from pathlib import Path

import numpy as np

from .geometry import R0, SlotGrain


class SimulationError(Exception):
    """해석 실패 (발산, 비정상 형상, openMotor 내부 오류 등)."""


def mock_simulate(grain: SlotGrain, n_points: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Slot 단면 둘레를 대충 근사해 추력 곡선을 만드는 가짜 시뮬레이터."""
    if not grain.is_valid():
        raise SimulationError("; ".join(grain.violations()))

    burn_rate = 0.005      # 연소 속도 [m/s] — 임의 상수
    grain_length = 0.30    # 그레인 길이 [m] — 임의 상수
    k_thrust = 3.0e4       # 연소 면적 → 추력 환산 계수 — 임의 상수

    y_end = R0 - grain.Ri                  # 내부 원이 케이스에 닿으면 연소 종료
    y = np.linspace(0.0, y_end, n_points)  # 연소 거리

    circle = 2 * np.pi * (grain.Ri + y)
    slot_side = np.maximum(grain.Rp - (grain.Ri + y), 0.0)
    tail = np.where(y < grain.w, 1.0, np.clip(1 - (y - grain.w) / max(y_end - grain.w, 1e-9), 0, 1))
    slot_end = np.pi * (grain.f + y) * tail
    perimeter = circle + grain.N * (2 * slot_side + slot_end)

    thrust = k_thrust * perimeter * grain_length
    time = y / burn_rate
    if not np.all(np.isfinite(thrust)):
        raise SimulationError("추력 계산 발산")
    return time, thrust


_REPO_ROOT = Path(__file__).resolve().parents[2]
OPENMOTOR_ROOT = _REPO_ROOT / "vendor" / "openMotor"
REFERENCE_RIC = OPENMOTOR_ROOT / "test" / "data" / "regression" / "simple" / "motor.ric"


@functools.lru_cache(maxsize=1)
def _openmotor():
    """openMotor 엔진 임포트와 기준 .ric 로딩. 프로세스당 한 번만 실행하고 캐시한다."""
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))
    try:
        from benchmark_openmotor_fixed import get_engine, load_upstream_fixture

        motor_cls, _ = get_engine(OPENMOTOR_ROOT)
        base = load_upstream_fixture(REFERENCE_RIC)
    except Exception as exc:
        raise SimulationError(f"openMotor를 불러올 수 없음: {exc}") from exc
    return motor_cls, base


def slot_to_finocyl(grain: SlotGrain, length: float) -> dict:
    """SlotGrain → openMotor Finocyl 속성 (단위 m).

    openMotor의 핀은 끝이 직각인 사각형이라 논문의 둥근 슬롯 끝(필렛 반경 f)을 그대로
    표현할 수 없다. 핀 중심선 끝을 논문 슬롯의 최외곽(Rp + f = R0 - w)에 맞춰
    웹 두께 w를 보존한다: finLength = R0 - w - Ri.
    근사 오차: 사각 모서리가 반경 sqrt((R0-w)^2 + f^2)까지 나가므로 모서리에서 웹이
    약 f^2 / (2(R0-w)) 만큼 얇다 (현재 BOUNDS에서 최대 약 0.3 mm). 슬롯 단면적은
    슬롯 하나당 (2 - pi/2) f^2 ≈ 0.43 f^2 만큼 크다.
    """
    return {
        "numFins": int(grain.N),
        "coreDiameter": 2.0 * grain.Ri,
        "finLength": R0 - grain.w - grain.Ri,
        "finWidth": 2.0 * grain.f,
        "invertedFins": False,
        "diameter": 2.0 * R0,
        "length": length,
        "inhibitedEnds": "Neither",
    }


def openmotor_simulate(grain: SlotGrain, config_overrides: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """기준 모터의 첫 번째 그레인을 Finocyl(Slot)로 바꿔 openMotor로 해석한다.

    노즐·추진제·설정·두 번째 그레인은 기준 .ric 그대로다.
    config_overrides: 설정값 덮어쓰기 (예: {"mapDim": 375}) — 속도 실험용.
    """
    motor_cls, base = _openmotor()
    data = copy.deepcopy(base)
    ref_props = data["grains"][0]["properties"]
    data["grains"][0] = {"type": "Finocyl", "properties": slot_to_finocyl(grain, ref_props["length"])}
    if config_overrides:
        data["config"].update(config_overrides)

    try:
        motor = motor_cls(data)
        # openMotor는 범위를 벗어난 설정값을 조용히 무시하므로 실제 반영됐는지 확인한다.
        for key, value in (config_overrides or {}).items():
            if motor.config.getProperty(key) != value:
                raise SimulationError(f"설정 {key}={value}가 openMotor 허용 범위 밖이라 반영되지 않음")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # 노즐 fsolve의 RuntimeWarning 소음 억제
            result = motor.runSimulation()
    except SimulationError:
        raise
    except Exception as exc:
        raise SimulationError(f"openMotor 예외: {type(exc).__name__}: {exc}") from exc

    if not result.success:
        msgs = "; ".join(a.description for a in result.alerts)
        raise SimulationError(f"openMotor success=False: {msgs}")
    time = np.asarray(result.channels["time"].getData(), dtype=float)
    force = np.asarray(result.channels["force"].getData(), dtype=float)
    if len(time) < 2 or len(time) != len(force):
        raise SimulationError("openMotor 결과가 비어 있음")
    if not (np.all(np.isfinite(time)) and np.all(np.isfinite(force))):
        raise SimulationError("openMotor 결과에 NaN/inf 포함")
    return time, force
