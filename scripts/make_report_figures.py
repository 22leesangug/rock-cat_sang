"""Presentation figures from the training logs under training_logs/ (no simulation, no model needed).

    python scripts/make_report_figures.py --logs training_logs --run fin4-shrink --out-dir viz_out

Writes
    fig1_criterion.png     what "matching a target" means: target, tolerance band, an early and a late design
    fig2_ablation.png      five training setups against the search baselines on the test targets
                           (fig2_methods.png instead when --run is not one of those five: that run against the baselines)
    fig3_test_ecdf.png     share of test targets under each error level, per method (one run)
    fig4_val_progress.png  every validation target's error over training, per level (one run)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grainrl.curves import MAE_TOL, MAX_ERROR_TOL  # noqa: E402
from grainrl.draw import _end_view  # noqa: E402
from grainrl.factory import build_space  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C = {"ppo": "#257de0", "evolution": "#f47230", "random_search": "#00b894", "random_edit": "#9a9a9a"}
NAME = {"ppo": "PPO (강화학습)", "evolution": "진화 탐색", "random_search": "무작위 탐색", "random_edit": "무작위 편집"}
RUNS = [("fin4", "① 기준: 편집마다 변수 1개, L1만 학습"),
        ("fin4-e80", "② 편집 횟수 40 → 80"),
        ("fin4-mix", "③ L1·L2·L3 섞어서 학습"),
        ("fin4-multi", "④ 편집마다 모든 변수 이동 (±15%)"),
        ("fin4-shrink", "⑤ ④ + 이동 폭을 15% → 3%로 축소")]
LEVEL_NOTE = {"L1": "L1: 실제 설계에서 나온 곡선", "L2": "L2: 두 곡선을 이어 붙인 곡선", "L3": "L3: 임의로 그린 곡선"}


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "text.color": INK,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    return plt


def style(ax, grid="both"):
    ax.grid(True, axis=grid, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9, length=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")


def run_dir(logs: Path, name: str) -> Path:
    dirs = sorted((logs / name).glob("ppo-*"))
    if not dirs:
        sys.exit(f"no run under {logs / name}")
    return dirs[-1]


def val_episodes(run: Path) -> list[dict]:
    return [json.loads(s) for s in (run / "val_episodes.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]


def fig_criterion(plt, run: Path, target_id: str, path: Path):
    eps = sorted((e for e in val_episodes(run) if e["target_id"] == target_id), key=lambda e: e["timesteps"])
    space = build_space(json.loads((run / "config.json").read_text(encoding="utf-8"))["config"])
    picks = [eps[0], eps[-1]]
    n_g = space.n_grains
    fig = plt.figure(figsize=(12.5, 6.4))
    gs = fig.add_gridspec(2, 2 + n_g, width_ratios=[1.5, 1.5] + [1.0] * n_g)
    for r, e in enumerate(picks):
        ax = fig.add_subplot(gs[r, 0:2])
        g = np.linspace(0.0, 1.0, len(e["target_y"]))
        y = np.asarray(e["target_y"])
        ax.fill_between(g, y - MAX_ERROR_TOL, y + MAX_ERROR_TOL, color="#d9d9d9", linewidth=0,
                        label=f"허용 범위 (목표 ±{MAX_ERROR_TOL})")
        ax.plot(g, y, color=INK, linewidth=1.6, linestyle="--", label="목표 추력 곡선")
        t, f = np.asarray(e["best_thrust"]["t"]), np.asarray(e["best_thrust"]["f"])
        ax.plot((t - t[0]) / (t[-1] - t[0]), f / f.max(), color=C["ppo"], linewidth=2.2, label="에이전트 설계의 시뮬레이션 곡선")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.15)
        style(ax)
        verdict = "통과" if e["final_passed"] else "미통과"
        ax.set_title(f"학습 {e['timesteps']:,} 스텝   최대 오차 {e['final_max_error']:.3f}, 평균 오차 {e['final_mae']:.3f}  →  {verdict}",
                     fontsize=11, loc="left")
        ax.set_ylabel("추력 / 최대 추력", fontsize=9)
        if r == 0:
            ax.legend(fontsize=8.5, frameon=False, loc="upper right")
        else:
            ax.set_xlabel("연소 진행도 (시간을 0~1로 정규화)", fontsize=9)
        for j, grain in enumerate(space.decode(np.array(e["best_params"]))):
            pr = grain["properties"]
            label = f"그레인 {j + 1}: {grain['type']}\n"
            label += (f"코어 {pr['coreDiameter'] * 1000:.1f} mm, " if grain["type"] in ("BATES", "Finocyl") else "")
            label += f"길이 {pr['length'] * 1000:.0f} mm"
            if grain["type"] == "Finocyl":
                label += f"\n핀 {int(pr['numFins'])}개 {pr['finLength'] * 1000:.1f} × {pr['finWidth'] * 1000:.1f} mm"
            _end_view(fig.add_subplot(gs[r, 2 + j]), grain, label)
    fig.suptitle(f"같은 목표 곡선({target_id})에 대한 학습 초기 설계와 학습 후 설계", fontsize=13, x=0.01, ha="left")
    fig.text(0.01, 0.01, f"통과 기준: 최대 오차 ≤ {MAX_ERROR_TOL} 그리고 평균 오차 ≤ {MAE_TOL} (학습용 지표, 블러 0.02 적용). "
             f"실행: {run.parent.name}", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_ablation(plt, logs: Path, path: Path):
    rows = []
    for name, label in RUNS:
        s = json.loads((run_dir(logs, name) / "eval-best" / "summary.json").read_text(encoding="utf-8"))
        rows.append((label, s["budget_evaluations"], s["levels"]))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
    ys = np.arange(len(rows))[::-1]
    for ax, lv in zip(axes, ("L1", "L2")):
        for y, (label, budget, levels) in zip(ys, rows):
            vals = {m: levels[lv][m]["mean_final_max_error"] for m in ("ppo", "evolution", "random_search")}
            ax.plot([min(vals.values()), max(vals.values())], [y, y], color="#cfcfcf", linewidth=1.5, zorder=1)
            for m in ("random_search", "evolution", "ppo"):
                ax.scatter(vals[m], y, s=110 if m == "ppo" else 70, color=C[m], edgecolor="white", linewidth=1.5,
                           zorder=3 if m == "ppo" else 2, label=NAME[m] if y == ys[0] else None)
            right = vals["ppo"] >= max(vals.values()) - 1e-12
            ax.annotate(f"{vals['ppo']:.3f}", (vals["ppo"], y), xytext=(9 if right else -9, 0), textcoords="offset points",
                        ha="left" if right else "right", va="center", fontsize=9.5, color=INK, fontweight="bold")
        ax.set_yticks(ys)
        ax.set_yticklabels([f"{label}" + ("  *" if budget != 41 else "") for label, budget, _ in rows], fontsize=10, color=INK)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_xlim(0, None)
        ax.margins(x=0.12)
        style(ax, "x")
        ax.set_title(LEVEL_NOTE[lv], fontsize=11, loc="left")
        ax.set_xlabel("시험 목표 64개의 평균 최대 오차 (낮을수록 좋음)", fontsize=9)
    axes[0].axvline(MAX_ERROR_TOL, color=INK2, linewidth=0.9, linestyle=":")
    axes[0].text(MAX_ERROR_TOL, len(rows) - 0.45, f" 통과 기준 {MAX_ERROR_TOL}", fontsize=8, color=INK2, va="top")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="upper right", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.995, 1.0))
    fig.suptitle("학습 설정 5가지와 탐색 방법의 비교 (같은 시뮬레이션 횟수)", fontsize=13, x=0.01, ha="left")
    fig.text(0.01, 0.01, "목표 하나당 시뮬레이션 41회 (* 는 81회). 숫자는 PPO 값. Finocyl 그레인 4개, 각 100만 스텝 학습, 시드 1개.",
             fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_methods(plt, run: Path, path: Path):
    """One run against the search baselines, one row per level (used when the run is not part of RUNS)."""
    s = json.loads((run / "eval-best" / "summary.json").read_text(encoding="utf-8"))
    levels = [lv for lv in ("L1", "L2", "L3") if lv in s["levels"]]
    fig, ax = plt.subplots(figsize=(11.0, 4.2))
    ys = np.arange(len(levels))[::-1]
    for y, lv in zip(ys, levels):
        vals = {m: s["levels"][lv][m]["mean_final_max_error"] for m in ("ppo", "evolution", "random_search")}
        ax.plot([min(vals.values()), max(vals.values())], [y, y], color="#cfcfcf", linewidth=1.5, zorder=1)
        for m in ("random_search", "evolution", "ppo"):
            ax.scatter(vals[m], y, s=120 if m == "ppo" else 75, color=C[m], edgecolor="white", linewidth=1.5,
                       zorder=3 if m == "ppo" else 2, label=NAME[m] if y == ys[0] else None)
        right = vals["ppo"] >= max(vals.values()) - 1e-12
        ax.annotate(f"{vals['ppo']:.3f}", (vals["ppo"], y), xytext=(10 if right else -10, 0), textcoords="offset points",
                    ha="left" if right else "right", va="center", fontsize=10, color=INK, fontweight="bold")
        others = "   ".join(f"{NAME[m]} {vals[m]:.3f}" for m in ("evolution", "random_search"))
        ax.annotate(others, (max(vals.values()), y), xytext=(12, 0), textcoords="offset points", ha="left", va="center",
                    fontsize=9, color=INK2)
    ax.set_yticks(ys)
    ax.set_yticklabels([LEVEL_NOTE[lv] for lv in levels], fontsize=10.5, color=INK)
    ax.set_ylim(-0.6, len(levels) - 0.4)
    ax.set_xlim(0, None)
    ax.set_xlim(0, 1.5 * max(s["levels"][lv][m]["mean_final_max_error"] for lv in levels
                             for m in ("ppo", "evolution", "random_search")))
    style(ax, "x")
    ax.axvline(MAX_ERROR_TOL, color=INK2, linewidth=0.9, linestyle=":")
    ax.text(MAX_ERROR_TOL, len(levels) - 0.45, f" 통과 기준 {MAX_ERROR_TOL}", fontsize=8.5, color=INK2, va="top")
    ax.set_xlabel("시험 목표 64개의 평균 최대 오차 (낮을수록 좋음)", fontsize=9)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="upper right", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.995, 1.0))
    fig.suptitle("강화학습과 탐색 방법의 비교 (같은 시뮬레이션 횟수)", fontsize=13, x=0.01, ha="left")
    fig.text(0.01, 0.01, f"목표 하나당 시뮬레이션 {s['budget_evaluations']}회, 학습용 지표(블러 {s['blur']}). 굵은 숫자는 PPO 값. "
             f"100만 스텝 학습, 시드 1개. 실행: {run.parent.name}", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_ecdf(plt, run: Path, path: Path):
    with (run / "eval-best" / "per_target.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4), sharey=True)
    for ax, lv in zip(axes, ("L1", "L2", "L3")):
        for m in ("random_edit", "random_search", "evolution", "ppo"):
            v = np.sort([float(r["final_max_error"]) for r in rows if r["level"] == lv and r["method"] == m])
            ax.step(np.concatenate([[0.0], v, [1.0]]), np.concatenate([[0.0], np.arange(1, len(v) + 1) / len(v), [1.0]]),
                    where="post", color=C[m], linewidth=2.4 if m == "ppo" else 1.6, label=NAME[m])
        ax.axvline(MAX_ERROR_TOL, color=INK2, linewidth=0.9, linestyle=":")
        top = max(float(r["final_max_error"]) for r in rows if r["level"] == lv and r["method"] != "random_edit")
        ax.set_xlim(0, min(1.0, np.ceil(top * 1.15 * 10) / 10))
        ax.set_ylim(0, 1.02)
        style(ax)
        ax.set_title(LEVEL_NOTE[lv], fontsize=11, loc="left")
        ax.set_xlabel("최대 오차", fontsize=9)
    axes[0].set_ylabel("이 오차 이하인 목표의 비율", fontsize=9)
    axes[2].text(MAX_ERROR_TOL, 0.45, f" 통과 기준 {MAX_ERROR_TOL}", fontsize=8.5, color=INK2, va="center")
    axes[2].legend(fontsize=9.5, frameon=False, loc="upper left")
    fig.suptitle("시험 목표별 최대 오차 분포: 곡선이 왼쪽 위에 있을수록 좋음", fontsize=13, x=0.01, ha="left")
    fig.text(0.01, 0.01, f"레벨당 시험 목표 64개, 목표 하나당 시뮬레이션 41회, 학습용 지표(블러 0.02). 실행: {run.parent.name}",
             fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_val_progress(plt, run: Path, path: Path):
    eps = val_episodes(run)
    levels = sorted({e["level"] for e in eps})
    fig, axes = plt.subplots(1, len(levels), figsize=(4.2 * len(levels), 4.4), squeeze=False)
    for ax, lv in zip(axes[0], levels):
        sub = [e for e in eps if e["level"] == lv]
        steps = sorted({e["timesteps"] for e in sub})
        ax.scatter([e["timesteps"] for e in sub], [e["final_max_error"] for e in sub], s=10, color=C["ppo"], alpha=0.28,
                   linewidth=0, label="검증 목표 1개")
        med = [float(np.median([e["final_max_error"] for e in sub if e["timesteps"] == s])) for s in steps]
        ax.plot(steps, med, color=C["ppo"], linewidth=2.2, label="중앙값")
        ax.axhline(MAX_ERROR_TOL, color=INK2, linewidth=0.9, linestyle=":")
        ax.set_ylim(0, None)
        ax.set_xlim(0, steps[-1] * 1.03)
        ax.set_xticks(np.arange(0, steps[-1] + 1, 250_000))
        ax.set_xticklabels([f"{int(x / 1000)}k" for x in ax.get_xticks()])
        style(ax)
        ax.set_title(f"{LEVEL_NOTE[lv]}\n중앙값 {med[0]:.3f} → {med[-1]:.3f}", fontsize=10.5, loc="left")
        ax.set_xlabel("학습 스텝", fontsize=9)
    axes[0][0].set_ylabel("최대 오차", fontsize=9)
    axes[0][min(1, len(levels) - 1)].legend(fontsize=9, frameon=False, loc="upper right")
    fig.suptitle("학습이 진행되며 검증 목표의 오차가 어떻게 변했는가", fontsize=13, x=0.01, ha="left")
    fig.text(0.01, 0.01, f"3만 스텝마다 같은 검증 목표를 다시 설계. 점선은 통과 기준 {MAX_ERROR_TOL}. 세로축 범위는 레벨마다 다름. "
             f"실행: {run.parent.name}", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", default="training_logs")
    ap.add_argument("--run", default="fin4-shrink", help="run folder used for figures 3 and 4")
    ap.add_argument("--criterion-run", default="fin4-multi", help="run folder used for figure 1")
    ap.add_argument("--target-id", default="L1-val-15", help="validation target shown in figure 1")
    ap.add_argument("--out-dir", default="viz_out")
    a = ap.parse_args()
    plt = setup()
    logs, out = Path(a.logs), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    run = run_dir(logs, a.run)
    fig_criterion(plt, run_dir(logs, a.criterion_run), a.target_id, out / "fig1_criterion.png")
    if a.run in [name for name, _ in RUNS]:
        fig_ablation(plt, logs, out / "fig2_ablation.png")
    else:
        fig_methods(plt, run, out / "fig2_methods.png")
    fig_ecdf(plt, run, out / "fig3_test_ecdf.png")
    fig_val_progress(plt, run, out / "fig4_val_progress.png")
    for p in sorted(out.glob("fig*.png")):
        print(p)


if __name__ == "__main__":
    main()
