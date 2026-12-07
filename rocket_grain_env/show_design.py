"""학습된 정책이 만든 그레인 형상과 추력 곡선을 그림으로 저장한다.

실행 예:
    python show_design.py results/srm-slot-md250-20k            # 학습 때 설정을 summary.json에서 읽음
    python show_design.py results/srm-slot-md250-20k --episodes 6

에피소드마다 PNG 한 장: 단면 3개(목표 / 초기 / PPO 최종)와 추력 곡선 비교.
목표는 무작위 유효 형상을 해석해 만든다 (그래서 목표 형상도 함께 그릴 수 있다).
--ric 을 주면 최종 형상을 openMotor GUI에서 열 수 있는 .ric로도 저장한다
(GUI는 커스텀 그레인을 모르므로 Finocyl 근사로 저장된다).
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

from rocket_env import RocketGrainEnv, SlotGrain, make_simulator, sample_valid_grain  # noqa: E402
from rocket_env.geometry import R0  # noqa: E402

plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def cross_section(grain: SlotGrain, grain_model: str, n: int = 500) -> np.ndarray:
    """단면 이미지. 0 = 빈 공간(포트), 1 = 추진제, NaN = 케이스 밖. simulator.py의 정의와 같다."""
    x, y = np.meshgrid(np.linspace(-R0, R0, n), np.linspace(-R0, R0, n))
    img = np.ones_like(x)
    img[x**2 + y**2 < grain.Ri**2] = 0
    rp = R0 - grain.w - grain.f
    for i in range(grain.N):
        theta = 2 * np.pi / grain.N * i
        along = np.cos(theta) * x + np.sin(theta) * y
        across = -np.sin(theta) * x + np.cos(theta) * y
        if grain_model == "slot":   # 끝이 반원
            port = ((along > 0) & (along < rp) & (np.abs(across) < grain.f)) | (
                (along - rp) ** 2 + across**2 < grain.f**2)
        else:                       # Finocyl 근사: 끝이 직각, 중심선 끝이 R0 - w
            port = (along > 0) & (along < R0 - grain.w) & (np.abs(across) < grain.f)
        img[port] = 0
    img[x**2 + y**2 > R0**2] = np.nan
    return img


def draw_section(ax, grain: SlotGrain, grain_model: str, title: str) -> None:
    ax.imshow(cross_section(grain, grain_model), cmap="copper_r", vmin=-0.4, vmax=1.6,
              extent=[-R0 * 1000, R0 * 1000, -R0 * 1000, R0 * 1000], origin="lower")
    ax.add_patch(plt.Circle((0, 0), R0 * 1000, fill=False, color="black", lw=1.5))
    ax.set_title(f"{title}\nN={grain.N}  Ri={grain.Ri*1000:.1f}  w={grain.w*1000:.1f}  f={grain.f*1000:.1f} mm",
                 fontsize=9)
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_aspect("equal")


def run_episode(env: RocketGrainEnv, model, simulate, rng) -> dict:
    target_grain = sample_valid_grain(rng, env.fix_n)
    initial_grain = sample_valid_grain(rng, env.fix_n)
    target = simulate(target_grain)
    obs, info = env.reset(options={"target": target, "initial_grain": initial_grain})
    best = {"error": info["error"], "grain": initial_grain}
    initial_error, done = info["error"], False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        if not info["invalid"] and info["error"] < best["error"]:
            best = {"error": info["error"], "grain": SlotGrain(**info["grain"])}
    return {"target_grain": target_grain, "initial_grain": initial_grain, "final_grain": best["grain"],
            "initial_error": initial_error, "final_error": best["error"], "steps": info["steps"],
            "success": best["error"] < env.success_tol,
            "curves": {"목표": target, "초기": simulate(initial_grain), "PPO 최종": simulate(best["grain"])}}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path, help="train_ppo.py 결과 폴더 (model.zip, summary.json)")
    p.add_argument("--episodes", type=int, default=4)
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--ric", action="store_true", help="최종 형상을 .ric(Finocyl 근사)로도 저장")
    args = p.parse_args()

    cfg = json.loads((args.run_dir / "summary.json").read_text(encoding="utf-8"))["args"]
    simulate = make_simulator(cfg["sim"], cfg["map_dim"], cfg["grain_model"])
    env = RocketGrainEnv(simulate=simulate, fix_n=cfg["fix_n"], max_steps=cfg["max_steps"])
    model = PPO.load(args.run_dir / "model")
    rng = np.random.default_rng(args.seed)
    out = args.run_dir / "designs"
    out.mkdir(exist_ok=True)

    for i in range(args.episodes):
        ep = run_episode(env, model, simulate, rng)
        fig = plt.figure(figsize=(13, 3.6))
        grid = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 0.15, 2.2])
        for col, (key, title) in enumerate((("target_grain", "목표 형상"), ("initial_grain", "초기 형상"),
                                            ("final_grain", "PPO 최종 형상"))):
            draw_section(fig.add_subplot(grid[0, col]), ep[key], cfg["grain_model"], title)
        ax = fig.add_subplot(grid[0, 4])
        for (label, (t, f)), style in zip(ep["curves"].items(), ("k-", "C7--", "C3-")):
            ax.plot(t, f, style, label=label, lw=2 if label != "초기" else 1.3)
        ax.set_xlabel("시간 [s]"), ax.set_ylabel("추력 [N]")
        ax.set_title(f"오차 {ep['initial_error']:.1%} → {ep['final_error']:.1%}  "
                     f"({ep['steps']}스텝, {'성공' if ep['success'] else '미달'})", fontsize=10)
        ax.legend(), ax.grid(alpha=0.3)
        fig.tight_layout()
        path = out / f"episode{i}.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        print(f"[{i}] 오차 {ep['initial_error']:.3f} → {ep['final_error']:.3f} "
              f"{'성공' if ep['success'] else '미달'}  {path}")

        if args.ric:
            from rocket_env.simulator import _srm, slot_to_finocyl
            srm, base = _srm()
            grains = [dict(g) for g in base["grains"]]
            grains[0] = {"type": "Finocyl",
                         "properties": slot_to_finocyl(ep["final_grain"], grains[0]["properties"]["length"])}
            srm.save_ric(out / f"episode{i}_final.ric", {"grains": grains}, base=base)


if __name__ == "__main__":
    main()
