"""고체 로켓 Slot 그레인 형상 탐색 Gymnasium 환경 (다중 스텝 탐색 구조).

한 에피소드 = 목표 추력 곡선 하나가 주어지고, 초기 형상에서 출발해
최대 max_steps번 형상 변수를 조금씩 고쳐 가며 목표에 맞추는 과정.

행동 (MultiDiscrete [3, 3, 3, 3]) — 변수마다 0=줄이기, 1=유지, 2=늘리기
    [N, Ri, w, f]   (N은 ±1개, 나머지는 범위의 step_frac만큼)

관측 (Box, float32)
    목표 추력 곡선 K점 | 현재 추력 곡선 K점 | 정규화된 형상 4개 | 현재 오차 | 남은 스텝 비율

담당 분리
    시뮬레이터 → simulate 인자로 주입 (simulator.py, 호진)
    보상       → reward_fn 인자로 주입 (상현). 기본값은 default_reward
    환경 구조  → 이 파일 (상욱)
"""
from typing import Callable

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .geometry import BOUNDS, CONT_KEYS, SlotGrain, sample_valid_grain
from .simulator import SimulationError, mock_simulate

Profile = tuple[np.ndarray, np.ndarray]  # (time [s], thrust [N])

MAX_SIM_RETRIES = 20  # reset()/_sample_target()에서 해석 재시도 상한 (초과 시 SimulationError)


def default_reward(prev_err: float, err: float, info: dict) -> float:
    """기본 보상: 오차 감소량. 상현이 교체할 자리."""
    if info.get("invalid"):
        return -1.0
    r = 10.0 * (prev_err - err)
    if info.get("success"):
        r += 1.0
    return r


class RocketGrainEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        simulate: Callable[[SlotGrain], Profile] = mock_simulate,
        reward_fn: Callable[[float, float, dict], float] = default_reward,
        target_profiles: list[Profile] | None = None,
        n_points: int = 32,
        max_steps: int = 20,
        step_frac: float = 0.05,
        success_tol: float = 0.03,
        fix_n: int | None = None,
        grid_margin: float = 1.5,
    ):
        super().__init__()
        self.simulate = simulate
        self.reward_fn = reward_fn
        self.target_profiles = target_profiles
        self.K = n_points
        self.max_steps = max_steps
        self.step_frac = step_frac
        self.success_tol = success_tol
        self.fix_n = fix_n            # 정수를 주면 N은 고정 (행동의 N 성분 무시)
        self.grid_margin = grid_margin

        self.action_space = spaces.MultiDiscrete([3, 3, 3, 3])
        obs_dim = 2 * self.K + 4 + 2
        self.observation_space = spaces.Box(low=-1.0, high=5.0, shape=(obs_dim,), dtype=np.float32)

        self.sim_calls = 0  # 계산 비용 비교 실험용 누적 해석 횟수

    # ------------------------------------------------------------------ 내부 함수
    def _run_sim(self, grain: SlotGrain) -> Profile | None:
        """시뮬레이터 호출. 어떤 이유로든 실패하면 None (환경이 죽지 않게)."""
        self.sim_calls += 1
        try:
            t, F = self.simulate(grain)
        except SimulationError:
            return None
        except Exception:  # openMotor 내부 예외까지 흡수
            return None
        if len(t) < 2 or not (np.all(np.isfinite(t)) and np.all(np.isfinite(F))):
            return None
        return np.asarray(t, dtype=float), np.asarray(F, dtype=float)

    def _on_grid(self, profile: Profile) -> np.ndarray:
        """추력 곡선을 이번 에피소드의 공통 시간 격자로 리샘플 (연소 종료 후는 0)."""
        t, F = profile
        return np.interp(self._grid, t, F, left=0.0, right=0.0)

    def _error(self, curve: np.ndarray) -> float:
        """목표 대비 RMS 오차 (목표 최대 추력으로 정규화)."""
        return float(np.sqrt(np.mean((curve - self._target_curve) ** 2)) / self._peak)

    def _obs(self) -> np.ndarray:
        remain = 1.0 - self._steps / self.max_steps
        obs = np.concatenate([
            self._target_curve / self._peak,
            np.clip(self._curve / self._peak, 0.0, 3.0),
            self._grain.normalized(),
            [min(self._err, 5.0), remain],
        ]).astype(np.float32)
        return obs

    def _apply_action(self, action) -> SlotGrain:
        d = np.asarray(action, dtype=int) - 1  # {0,1,2} → {-1,0,+1}
        g = self._grain
        n = g.N if self.fix_n is not None else g.N + int(d[0])
        cont = {}
        for i, k in enumerate(CONT_KEYS, start=1):
            lo, hi = BOUNDS[k]
            cont[k] = getattr(g, k) + d[i] * self.step_frac * (hi - lo)
        return SlotGrain(N=n, **cont).clipped()

    def _sample_target(self) -> Profile:
        if self.target_profiles:
            return self.target_profiles[int(self.np_random.integers(len(self.target_profiles)))]
        # 목표 목록이 없으면 무작위 유효 형상으로 만든 곡선 (도달 가능한 목표)
        for _ in range(MAX_SIM_RETRIES):
            prof = self._run_sim(sample_valid_grain(self.np_random, self.fix_n))
            if prof is not None:
                return prof
        raise SimulationError(f"목표 곡선 생성 실패: 해석이 {MAX_SIM_RETRIES}회 연속 실패")

    # ------------------------------------------------------------------ Gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}

        target = options.get("target") or self._sample_target()
        t_end = float(target[0][-1])
        self._grid = np.linspace(0.0, self.grid_margin * t_end, self.K)
        self._target_curve = self._on_grid(target)
        self._peak = float(max(self._target_curve.max(), 1e-9))

        # 초기 형상: 지정 가능 (평가용), 아니면 무작위 유효 형상
        self._grain = options.get("initial_grain") or sample_valid_grain(self.np_random, self.fix_n)
        prof = self._run_sim(self._grain)
        retries = 0
        while prof is None:  # 초기 형상이 해석 실패하면 다시 뽑기 (상한 있음)
            if retries >= MAX_SIM_RETRIES:
                raise SimulationError(f"초기 형상 해석이 {MAX_SIM_RETRIES}회 연속 실패")
            retries += 1
            self._grain = sample_valid_grain(self.np_random, self.fix_n)
            prof = self._run_sim(self._grain)

        self._curve = self._on_grid(prof)
        self._err = self._error(self._curve)
        self._best_err = self._err
        self._steps = 0
        return self._obs(), self._info()

    def step(self, action):
        self._steps += 1
        prev_err = self._err
        new_grain = self._apply_action(action)

        info = {"invalid": False, "success": False}
        violations = new_grain.violations()
        prof = None if violations else self._run_sim(new_grain)

        if prof is None:
            # 교수님 권고: 비정상 형상 → 시뮬레이터를 죽이지 않고 즉시 음의 보상 + 종료
            info.update(invalid=True, reason=violations or ["시뮬레이션 실패"])
            reward = float(self.reward_fn(prev_err, prev_err, info))
            return self._obs(), reward, True, False, {**self._info(), **info}

        self._grain = new_grain
        self._curve = self._on_grid(prof)
        self._err = self._error(self._curve)
        self._best_err = min(self._best_err, self._err)

        info["success"] = self._err < self.success_tol
        reward = float(self.reward_fn(prev_err, self._err, info))
        terminated = info["success"]
        truncated = self._steps >= self.max_steps
        return self._obs(), reward, terminated, truncated, {**self._info(), **info}

    def _info(self) -> dict:
        return {
            "grain": self._grain.as_dict(),
            "error": self._err,
            "best_error": self._best_err,
            "steps": self._steps,
            # sim_calls는 여기 넣지 않는다: 누적 카운터라 같은 seed에서도 값이 달라져
            # gymnasium의 step 결정성 검사(check_env)가 실패한다. env.sim_calls 속성으로 읽는다.
        }
