"""Slot 그레인 형상 변수 정의와 유효성 검사.

변수 정의는 손지현 외(2014), "Analytical Method를 이용한 고체 추진제 그레인의
Burn-back 연구", 한국추진공학회지 18(3)의 Slot 그레인을 따른다.

    N  : 슬롯 개수 (정수)
    Ri : 내부 원 반경 [m]
    w  : 웹 두께 [m]  (슬롯 끝에서 케이스까지 남는 추진제 두께)
    f  : 필렛 반경 [m] (슬롯 끝 둥근 부분 반경, 슬롯 폭 = 2f)
    R0 : 케이스 반경 [m] (고정 조건)
    Rp = R0 - w - f   (슬롯 끝 위치, 논문 정의)

TODO(팀 합의): 범위 값은 임시값이다. 실제 케이스 치수가 정해지면 BOUNDS와 R0를 바꾼다.
"""
from dataclasses import dataclass
import math

import numpy as np

# 기준 모터(vendor/openMotor/test/data/regression/simple/motor.ric)의 그레인 지름.
# 테스트(tests/test_rocket_env.py)가 .ric 값과 일치하는지 확인한다.
REF_GRAIN_DIAMETER = 0.08305816611633224  # [m]
R0 = REF_GRAIN_DIAMETER / 2               # 케이스 반경 [m] — 기준 모터에서 가져옴

# 연속 변수 범위 [m]
BOUNDS = {
    "Ri": (0.005, 0.020),
    "w": (0.005, 0.015),
    "f": (0.001, 0.004),
}
MIN_FIN_LENGTH = 0.002  # openMotor Finocyl 핀 길이(R0 - w - Ri) 하한 [m]
N_RANGE = (3, 10)  # 슬롯 개수 범위 (양 끝 포함)

CONT_KEYS = ("Ri", "w", "f")


@dataclass
class SlotGrain:
    N: int
    Ri: float
    w: float
    f: float

    @property
    def Rp(self) -> float:
        return R0 - self.w - self.f

    def as_dict(self) -> dict:
        return {"N": self.N, "Ri": self.Ri, "w": self.w, "f": self.f}

    def clipped(self) -> "SlotGrain":
        """각 변수를 허용 범위 안으로 자른다 (교수님 권고: 사전 범위 클리핑)."""
        return SlotGrain(
            N=int(np.clip(self.N, *N_RANGE)),
            **{k: float(np.clip(getattr(self, k), *BOUNDS[k])) for k in CONT_KEYS},
        )

    def violations(self) -> list[str]:
        """범위 안이더라도 기하학적으로 불가능한 조합을 찾는다. 빈 리스트 = 유효."""
        v = []
        if self.Rp <= self.Ri:
            v.append("슬롯 끝(Rp)이 내부 원(Ri)보다 안쪽 — 슬롯이 생기지 않음")
        if R0 - self.w - self.Ri < MIN_FIN_LENGTH:
            v.append(f"핀 길이 R0−w−Ri < {MIN_FIN_LENGTH}")
        if self.Rp >= R0:
            v.append("슬롯 끝이 케이스를 뚫음")
        # 슬롯 N개의 폭(2f)이 내부 원 둘레에 겹치지 않고 들어가야 함
        if self.N * 2 * self.f >= 0.9 * 2 * math.pi * self.Ri:
            v.append("슬롯끼리 겹침 (N·2f가 내부 원 둘레를 넘음)")
        return v

    def is_valid(self) -> bool:
        return not self.violations()

    def normalized(self) -> np.ndarray:
        """관측용: 모든 변수를 0~1로 정규화."""
        n = (self.N - N_RANGE[0]) / (N_RANGE[1] - N_RANGE[0])
        cont = [(getattr(self, k) - BOUNDS[k][0]) / (BOUNDS[k][1] - BOUNDS[k][0]) for k in CONT_KEYS]
        return np.array([n, *cont], dtype=np.float32)


def sample_valid_grain(rng: np.random.Generator, n_fixed: int | None = None, max_tries: int = 1000) -> SlotGrain:
    """유효한 형상을 무작위로 뽑는다 (reset 초기 형상, 목표 프로파일 생성용)."""
    for _ in range(max_tries):
        g = SlotGrain(
            N=n_fixed if n_fixed is not None else int(rng.integers(N_RANGE[0], N_RANGE[1] + 1)),
            **{k: float(rng.uniform(*BOUNDS[k])) for k in CONT_KEYS},
        )
        if g.is_valid():
            return g
    raise RuntimeError("유효한 형상을 찾지 못함 — BOUNDS를 확인할 것")
