"""목표 추력 곡선(CSV)을 넣으면 그에 맞는 Slot 그레인 형상을 찾아 준다.

실행 예:
    python design_for_target.py results/srm-slot-md250-20k my_curve.csv
    python design_for_target.py results/srm-slot-md250-20k my_curve.csv --starts 12 --rounds 3

CSV 형식: 두 열 (시간 [s], 추력 [N]). 첫 줄이 글자면 머리글로 보고 건너뛴다.

방법: 무작위 초기 형상 --starts 개에서 학습된 정책을 돌린다. 한 에피소드(최대 20스텝)로
모자랄 수 있으므로, 찾은 최선 형상에서 다시 시작하기를 --rounds 번 반복한다.
모든 시도 중 오차가 가장 작은 형상을 고른다.

결과는 <CSV 이름>_design/ 폴더에 저장: design.json, design.png, design.ric(Finocyl 근사).

주의: 노즐·추진제·그레인 길이·케이스 지름은 기준 모터로 고정이다. 그 모터가 낼 수 없는
곡선(추력 크기나 연소 시간이 크게 다른 곡선)은 맞출 수 없고, 오차가 크게 남는다.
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
from show_design import draw_section  # noqa: E402


def load_curve(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        parts = line.replace(";", ",").replace("\t", ",").split(",")
        try:
            rows.append((float(parts[0]), float(parts[1])))
        except (ValueError, IndexError):
            continue  # 머리글·빈 줄
    if len(rows) < 3:
        raise SystemExit(f"{path}: 숫자 두 열(시간, 추력)이 3줄 이상 필요함")
    t, f = np.array(rows).T
    if np.any(np.diff(t) <= 0) or not np.all(np.isfinite(f)) or f.max() <= 0:
        raise SystemExit(f"{path}: 시간은 증가해야 하고 추력은 유한한 양수여야 함")
    return t, f


def run_from(env, model, target, start: SlotGrain) -> tuple[SlotGrain, float]:
    """start에서 한 에피소드를 돌려 (가장 좋았던 형상, 그 오차)를 돌려준다."""
    obs, info = env.reset(options={"target": target, "initial_grain": start})
    best_grain, best_err, done = start, info["error"], False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        if not info["invalid"] and info["error"] < best_err:
            best_grain, best_err = SlotGrain(**info["grain"]), info["error"]
    return best_grain, best_err


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path, help="train_ppo.py 결과 폴더 (model.zip, summary.json)")
    p.add_argument("curve", type=Path, help="목표 추력 곡선 CSV (시간 [s], 추력 [N])")
    p.add_argument("--starts", type=int, default=8, help="무작위 초기 형상 개수")
    p.add_argument("--rounds", type=int, default=3, help="최선 형상에서 다시 시작하는 횟수")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    cfg = json.loads((args.run_dir / "summary.json").read_text(encoding="utf-8"))["args"]
    simulate = make_simulator(cfg["sim"], cfg["map_dim"], cfg["grain_model"])
    env = RocketGrainEnv(simulate=simulate, fix_n=cfg["fix_n"], max_steps=cfg["max_steps"])
    model = PPO.load(args.run_dir / "model")
    target = load_curve(args.curve)
    rng = np.random.default_rng(args.seed)

    results = []
    for i in range(args.starts):
        grain = sample_valid_grain(rng, cfg["fix_n"])
        err = float("inf")
        for _ in range(args.rounds):
            new_grain, new_err = run_from(env, model, target, grain)
            if new_err >= err:      # 더 나아지지 않으면 이 출발점은 끝
                break
            grain, err = new_grain, new_err
        results.append((err, grain))
        print(f"  출발점 {i + 1}/{args.starts}: 오차 {err:.1%}  {grain.as_dict()}")
    err, grain = min(results, key=lambda r: r[0])

    out = args.curve.with_name(args.curve.stem + "_design")
    out.mkdir(exist_ok=True)
    t, f = simulate(grain)
    info = {"grain_m": grain.as_dict(), "error": err, "success": err < env.success_tol,
            "sim_calls": env.sim_calls, "model": str(args.run_dir), "settings": cfg,
            "all_starts": [{"error": e, **g.as_dict()} for e, g in sorted(results, key=lambda r: r[0])]}
    (out / "design.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1, 2]})
    draw_section(a, grain, cfg["grain_model"], "찾은 형상")
    b.plot(*target, "k-", lw=2, label="목표 (입력 CSV)")
    b.plot(t, f, "C3-", lw=2, label="찾은 형상의 해석 결과")
    b.set_xlabel("시간 [s]"), b.set_ylabel("추력 [N]"), b.legend(), b.grid(alpha=0.3)
    b.set_title(f"오차 {err:.1%} ({'기준 3% 이내' if info['success'] else '기준 3% 초과'})", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "design.png", dpi=130)

    if cfg["sim"] != "mock":
        from rocket_env.simulator import _srm, slot_to_finocyl
        srm, base = _srm()
        grains = [dict(g) for g in base["grains"]]
        grains[0] = {"type": "Finocyl", "properties": slot_to_finocyl(grain, grains[0]["properties"]["length"])}
        srm.save_ric(out / "design.ric", {"grains": grains}, base=base)

    print(f"[결과] N={grain.N}  Ri={grain.Ri * 1000:.2f} mm  w={grain.w * 1000:.2f} mm  f={grain.f * 1000:.2f} mm")
    print(f"[결과] 오차 {err:.1%} (해석 {env.sim_calls}회)  →  {out}")


if __name__ == "__main__":
    main()
