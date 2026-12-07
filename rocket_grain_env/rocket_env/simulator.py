"""시뮬레이터 인터페이스.

환경(env)은 아래 약속만 지키는 함수라면 무엇이든 받는다.

    simulate(grain: SlotGrain) -> (time: np.ndarray [s], thrust: np.ndarray [N])
    해석이 불가능하면 SimulationError를 던진다.

- mock_simulate : 호진의 openMotor 연동이 끝나기 전까지 쓰는 가짜 시뮬레이터.
                  물리적으로 정확하지 않다. 환경·학습 코드가 돌아가는지 확인하는 용도.
- openmotor_simulate : 논문 변수(N, Ri, w, f) → openMotor Finocyl 파라미터로 변환한 뒤
                  vendor/openMotor의 motorlib를 직접 호출한다.
- srm_simulate : srm_sim(bocchi428/srm_sim) 경유. 입력 검증·시간 상한이 있고, 논문 단면을
                  그대로 그리는 커스텀 그레인(grain_model="slot")을 쓸 수 있다.
- make_simulator : 이름("mock" | "openmotor" | "srm")으로 위 함수를 고른다.
- 월드 모델(대리모델)을 쓰게 되면 같은 시그니처의 함수로 만들어 끼우면 된다.
"""
import copy
import functools
import os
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


# ---------------------------------------------------------------------------
# srm_sim 백엔드 (https://github.com/bocchi428/srm_sim)
#   입력 검증(범위 밖 값·모르는 키를 오류로 돌려줌), 시간 상한, 커스텀 그레인 등록을 제공한다.
#   설치: pip install "srm_sim @ git+https://github.com/bocchi428/srm_sim@92f71d0"
# ---------------------------------------------------------------------------
SLOT_GRAIN_NAME = "Paper Slot"
GRAIN_MODELS = ("finocyl", "slot")


@functools.lru_cache(maxsize=1)
def _srm():
    """srm_sim 임포트 + 논문 Slot 그레인 등록. 프로세스당 한 번 (병렬 학습의 워커마다 한 번)."""
    root = Path(os.environ.get("OPENMOTOR_ROOT", OPENMOTOR_ROOT)).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # openMotor를 pip로 설치하지 않았을 때의 버전 경고
            import srm_sim
        from motorlib.grain import FmmGrain
        from motorlib.properties import FloatProperty, IntProperty

        base = srm_sim.load_ric(REFERENCE_RIC)
    except Exception as exc:
        raise SimulationError(f"srm_sim/openMotor를 불러올 수 없음: {exc}") from exc

    class PaperSlotGrain(FmmGrain):
        """손지현 외(2014) Slot 그레인 단면: 내부 원 + 끝이 반원(반경 f)인 슬롯 N개.

        Finocyl 근사와 달리 슬롯 끝의 필렛을 그대로 그린다. 슬롯 끝 반원의 중심이
        Rp = R0 - w - f 이고 최외곽이 R0 - w 이므로 웹 두께가 정확히 w다.
        """
        geomName = SLOT_GRAIN_NAME

        def __init__(self):
            super().__init__()
            self.props["numSlots"] = IntProperty("Number of slots", "", 0, 64)
            self.props["innerRadius"] = FloatProperty("Inner circle radius Ri", "m", 0, 1)
            self.props["web"] = FloatProperty("Web thickness w", "m", 0, 1)
            self.props["fillet"] = FloatProperty("Fillet radius f", "m", 0, 1)

        def generateCoreMap(self):
            ri = self.normalize(self.props["innerRadius"].getValue())
            fillet = self.normalize(self.props["fillet"].getValue())
            rp = 1.0 - self.normalize(self.props["web"].getValue()) - fillet  # 정규화 좌표에서 R0 = 1
            n = self.props["numSlots"].getValue()
            self.coreMap[self.mapX**2 + self.mapY**2 < ri**2] = 0
            for i in range(n):
                theta = 2 * np.pi / n * i
                along = np.cos(theta) * self.mapX + np.sin(theta) * self.mapY
                across = -np.sin(theta) * self.mapX + np.cos(theta) * self.mapY
                body = (along > 0) & (along < rp) & (np.abs(across) < fillet)
                tip = (along - rp) ** 2 + across**2 < fillet**2
                self.coreMap[body | tip] = 0

    if SLOT_GRAIN_NAME not in srm_sim.describe_schema()["grains"]:
        srm_sim.register_grain_type(PaperSlotGrain)
    return srm_sim, base


def _first_grain(grain: SlotGrain, length: float, grain_model: str) -> dict:
    if grain_model == "finocyl":
        return {"type": "Finocyl", "properties": slot_to_finocyl(grain, length)}
    if grain_model == "slot":
        return {"type": SLOT_GRAIN_NAME, "properties": {
            "numSlots": int(grain.N), "innerRadius": grain.Ri, "web": grain.w, "fillet": grain.f,
            "diameter": 2.0 * R0, "length": length, "inhibitedEnds": "Neither"}}
    raise ValueError(f"grain_model은 {GRAIN_MODELS} 중 하나여야 함: {grain_model!r}")


def srm_simulate(
    grain: SlotGrain,
    map_dim: int | None = None,
    grain_model: str = "finocyl",
    max_time: float | None = 30.0,
) -> tuple[np.ndarray, np.ndarray]:
    """srm_sim으로 해석한다. 기준 모터의 첫 번째 그레인만 Slot 형상으로 바꾼다.

    map_dim     : FMM 격자 해상도 (250~2000, None이면 기준 모터 값 750). 낮을수록 빠르고 거칠다.
    grain_model : "finocyl" = openMotor Finocyl 근사(끝이 직각), "slot" = 논문 단면 그대로(끝이 반원).
    max_time    : 1회 해석 시간 상한 [s]. 넘으면 SimulationError.
    """
    srm, base = _srm()
    grains = copy.deepcopy(base["grains"])
    grains[0] = _first_grain(grain, grains[0]["properties"]["length"], grain_model)
    spec = {"grains": grains}
    if map_dim is not None:
        spec["config"] = {"mapDim": int(map_dim)}

    result = srm.simulate(spec, base=base, max_time=max_time)
    if not result.ok:
        raise SimulationError(f"srm_sim 실패: {result.failure_reason}")
    time = result.channels["time"]
    force = result.channels["force"]
    if len(time) < 2 or len(time) != len(force):
        raise SimulationError("srm_sim 결과가 비어 있음")
    return time, force


def make_simulator(name: str = "mock", map_dim: int | None = None, grain_model: str = "finocyl"):
    """이름으로 시뮬레이터를 고른다. 반환값은 pickle 가능해서 병렬 환경(SubprocVecEnv)에 넘길 수 있다.

    name: "mock" | "openmotor"(motorlib 직접 호출) | "srm"(srm_sim 경유)
    """
    if name == "mock":
        return mock_simulate
    if name == "openmotor":
        if grain_model != "finocyl":
            raise ValueError('grain_model="slot"은 sim="srm"에서만 지원')
        overrides = {"mapDim": int(map_dim)} if map_dim is not None else None
        return functools.partial(openmotor_simulate, config_overrides=overrides)
    if name == "srm":
        return functools.partial(srm_simulate, map_dim=map_dim, grain_model=grain_model)
    raise ValueError(f"알 수 없는 시뮬레이터: {name!r} (mock | openmotor | srm)")
