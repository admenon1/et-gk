#!/usr/bin/env python3
"""
benchmark.py  —  Compare tt_gk and et_gk on N randomised 15×7 environments.

Usage:
    python scripts/benchmark.py [--n_trials 10] [--n_obs 3] [--seed 42] [--no_plot]

Output:
    Summary table printed to stdout.
    One figure per trial saved to figures/bench_trial_XX.png.
"""

import sys, os, time, argparse
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.unicycle import Unicycle
from controllers.pure_pursuit import PurePursuitGoal
from controllers.backup_mpc import BackupOCP
from controllers.tt_gatekeeper import TTGatekeeper
from controllers.et_gatekeeper import ETGatekeeper
from utils.environment import CircleObstacleField
from utils.plotting import draw_scene

# ── Fixed sim params ───────────────────────────────────────────────────────────
DT          = 0.05
SIM_TIME    = 40.0
STEPS       = int(SIM_TIME / DT)
GOAL_TOL    = 0.5
ROBOT_R     = 0.2
SAFE_MARGIN = 0.1
DELTA_S     = 0.5
B_EMP       = 0.27
W_BAR       = 0.2


# ── Environment generator ──────────────────────────────────────────────────────
def make_env(rng, n_obs=3):
    min_clear = ROBOT_R + SAFE_MARGIN + 0.5

    def _feasible(px, py, obs):
        for ob in obs:
            if np.hypot(px - ob["cx"], py - ob["cy"]) < ob["r"] + min_clear:
                return False
        return True

    obstacles = []
    attempts  = 0
    while len(obstacles) < n_obs and attempts < 500:
        cx = rng.uniform(3.0, 12.0)
        cy = rng.uniform(0.8, 6.2)
        r  = rng.uniform(0.5, 1.0)
        ok = all(np.hypot(cx - o["cx"], cy - o["cy"]) > r + o["r"] + 1.0
                 for o in obstacles)
        if ok:
            obstacles.append({"cx": float(cx), "cy": float(cy), "r": float(r)})
        attempts += 1

    for _ in range(500):
        sx = rng.uniform(0.5, 2.5)
        sy = rng.uniform(0.5, 6.5)
        if _feasible(sx, sy, obstacles):
            break
    th0 = np.arctan2(rng.uniform(2.0, 6.0) - sy, 14.0 - sx)
    x0  = np.array([sx, sy, th0, 0.4])

    for _ in range(500):
        gx = rng.uniform(12.5, 14.5)
        gy = rng.uniform(0.5, 6.5)
        if _feasible(gx, gy, obstacles):
            break
    goal = np.array([gx, gy])

    return obstacles, x0, goal


# ── Single-trial runner ────────────────────────────────────────────────────────
def run_trial(algo, obstacles, x0, goal, backup):
    model   = Unicycle(dt=DT, v_bounds=(0.0, 2.5),
                       a_bounds=(-2.0, 2.0), w_bounds=(-2.0, 2.0))
    env     = CircleObstacleField(obstacles=obstacles, robot_radius=ROBOT_R)
    nominal = PurePursuitGoal(k_v=0.9, k_a=2.0, k_w=2.0, v_max=1.0, goal_tol=0.3)

    if algo == "tt_gk":
        controller = TTGatekeeper(
            model=model, nominal_controller=nominal,
            backup_controller=backup, env=env, dt=DT,
            nominal_horizon=1.5, horizon_discount=0.1,
            safe_margin=SAFE_MARGIN, delta_S=DELTA_S, b_emp=B_EMP,
        )
    else:  # et_gk
        controller = ETGatekeeper(
            model=model, nominal_controller=nominal,
            backup_controller=backup, env=env, dt=DT,
            nominal_horizon=1.5, horizon_discount=0.1,
            safe_margin=SAFE_MARGIN, delta_S=DELTA_S,
            a_emp=0.0, b_emp=B_EMP, L_hC=1.0, L_hS=1.0,
        )

    x         = np.array(x0)
    traj      = [x.copy()]
    modes     = []
    cpu_ms    = []
    psi_list  = []
    events    = []
    success   = False
    collision = False
    min_clear = np.inf
    rng_w     = np.random.default_rng()

    for k in range(STEPS):
        t0 = time.perf_counter()
        if algo == "et_gk":
            u, info = controller.compute_control(k, x, goal)
        else:
            u, info = controller.compute_control(x, goal)
        cpu_ms.append((time.perf_counter() - t0) * 1e3)

        w_dir = rng_w.standard_normal(4)
        w_dir /= np.linalg.norm(w_dir) + 1e-12
        w_mag = rng_w.uniform(0.0, W_BAR)
        x = model.step(x, u) + DT * w_mag * w_dir
        x[2] = (x[2] + np.pi) % (2 * np.pi) - np.pi
        x[3] = np.clip(x[3], 0.0, model.v_max)

        traj.append(x.copy())
        modes.append(info["mode"])
        psi_list.append(info.get("psi_safe", float("nan")))
        events.append(info.get("event", True))

        d, _ = env.min_signed_distance(x)
        min_clear = min(min_clear, d)

        if env.in_collision(x):
            collision = True
            break
        if np.hypot(x[0] - goal[0], x[1] - goal[1]) < GOAL_TOL:
            success = True
            break

    cpu_ms = np.array(cpu_ms)
    return {
        "algo":       algo,
        "success":    success,
        "collision":  collision,
        "steps":      len(modes),
        "time_s":     len(modes) * DT,
        "min_clear":  min_clear,
        "mean_cpu":   float(cpu_ms.mean()),
        "p95_cpu":    float(np.percentile(cpu_ms, 95)),
        "backup_pct": 100.0 * np.mean(["backup" in m for m in modes]),
        "n_events":   int(sum(events)),
        "psi_min":    float(np.nanmin(psi_list)) if psi_list else float("nan"),
        "traj":       np.array(traj),
        "modes":      modes,
    }


# ── Summary printer ────────────────────────────────────────────────────────────
def print_summary(all_results):
    algos   = ["tt_gk", "et_gk"]
    metrics = ["success", "collision", "time_s", "min_clear",
               "mean_cpu", "p95_cpu", "backup_pct", "n_events", "psi_min"]

    col_w = 22
    print("\n" + "=" * (18 + col_w * len(algos)))
    print(f"{'Metric':<18}", end="")
    for a in algos:
        print(f"{a:>{col_w}}", end="")
    print()
    print("-" * (18 + col_w * len(algos)))

    def fmt(vals, key):
        if key in ("success", "collision"):
            n = len(vals)
            return f"{sum(vals)}/{n} ({100*sum(vals)/max(n,1):.0f}%)"
        return f"{np.mean(vals):.3f} ± {np.std(vals):.3f}"

    for key in metrics:
        print(f"{key:<18}", end="")
        for a in algos:
            vals = [r[key] for r in all_results[a]]
            print(f"{fmt(vals, key):>{col_w}}", end="")
        print()
    print("=" * (18 + col_w * len(algos)) + "\n")


# ── Per-trial plot ─────────────────────────────────────────────────────────────
def plot_trial(trial_idx, obstacles, x0, goal, results_by_algo, save_dir):
    algos  = ["tt_gk", "et_gk"]
    colors = {"tt_gk": "#2ca02c", "et_gk": "#1f77b4"}

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Trial {trial_idx+1}", fontsize=12, weight="bold")

    for ax, algo in zip(axes, algos):
        draw_scene(ax, obstacles, goal, algo=algo)
        res = results_by_algo[algo]
        tr  = res["traj"]
        ax.plot(tr[:, 0], tr[:, 1], color=colors[algo], lw=1.8, alpha=0.85)
        ax.plot(x0[0], x0[1], "ko", markersize=7, label="start")
        outcome = "✓" if res["success"] else ("✗ col" if res["collision"] else "✗ time")
        ax.set_title(
            f"{algo}  {outcome}\n"
            f"mean_cpu={res['mean_cpu']:.1f}ms  p95={res['p95_cpu']:.1f}ms\n"
            f"events={res['n_events']}  bkp={res['backup_pct']:.0f}%",
            fontsize=9,
        )
        ax.set_xlim(-0.5, 15.5)
        ax.set_ylim(-0.5, 7.5)

    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    fig.savefig(os.path.join(save_dir, f"bench_trial_{trial_idx+1:02d}.png"),
                dpi=80, bbox_inches="tight")
    plt.close(fig)


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_trials", type=int, default=10)
    parser.add_argument("--n_obs",    type=int, default=3,
                        help="Obstacles per trial")
    parser.add_argument("--seed",     type=int, default=42)
    parser.add_argument("--no_plot",  action="store_true")
    args = parser.parse_args()

    rng         = np.random.default_rng(args.seed)
    all_results = {"tt_gk": [], "et_gk": []}

    for trial in range(args.n_trials):
        print(f"\n── Trial {trial+1}/{args.n_trials} ──────────────────────────────")
        obstacles, x0, goal = make_env(rng, n_obs=args.n_obs)
        print(f"  start={x0[:2].round(2)}  goal={goal.round(2)}")
        print(f"  obs={[(round(o['cx'],1), round(o['cy'],1), round(o['r'],2)) for o in obstacles]}")

        print("  Building BackupOCP ...", end=" ", flush=True)
        t_build = time.perf_counter()
        backup = BackupOCP(
            dt=DT, horizon=15,
            a_bounds=(-2.0, 2.0), w_bounds=(-2.0, 2.0), v_max=2.5,
            obstacles=obstacles, robot_radius=ROBOT_R,
            safe_margin=SAFE_MARGIN, delta_S=DELTA_S,
            Q_pos=3.0, R_a=1.0, R_w=0.05,
        )
        print(f"done ({(time.perf_counter()-t_build)*1e3:.0f} ms)")

        trial_results = {}
        for algo in ["tt_gk", "et_gk"]:
            print(f"  Running {algo} ...", end=" ", flush=True)
            t0  = time.perf_counter()
            res = run_trial(algo, obstacles, x0, goal, backup)
            elapsed = time.perf_counter() - t0
            all_results[algo].append(res)
            trial_results[algo] = res
            outcome = "GOAL" if res["success"] else ("COLL" if res["collision"] else "TIME")
            print(f"{outcome}  steps={res['steps']}  mean_cpu={res['mean_cpu']:.1f}ms"
                  f"  events={res['n_events']}  ({elapsed:.1f}s)")

        if not args.no_plot:
            plot_trial(trial, obstacles, x0, goal, trial_results, "figures")

    print_summary(all_results)


if __name__ == "__main__":
    main()