import time
import numpy as np
import matplotlib.pyplot as plt
import argparse

import os

from models.unicycle import Unicycle
from controllers.pure_pursuit import PurePursuitGoal
from controllers.backup_mpc import BackupOCP
from controllers.tt_gatekeeper import TTGatekeeper
from controllers.et_gatekeeper import ETGatekeeper
from utils.environment import CircleObstacleField
from utils.plotting import draw_scene, draw_robot, draw_trajectory_gradient


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", default="et_gk",
                   choices=["backup", "tt_gk", "et_gk"])
    return p.parse_args()


def main():
    args = parse_args()
    dt = 0.05
    steps = int(50.0 / dt)

    delta_S = 0.5
    safe_margin = 0.1
    b_emp = 0.27

    x    = np.array([0.5, 0.5, np.pi/6, 0.5])   # start bottom-left, heading toward goal
    goal = np.array([14.0, 6.0])                                 # top-right of 15×7 box

    obstacles = [
    {"cx": 3.5,  "cy": 4.5, "r": 1.5},
    {"cx": 8.0,  "cy": 2.0, "r": 1.2},
    {"cx": 10.0,  "cy": 6.0, "r": 1.4},
]

    model   = Unicycle(dt=dt, v_bounds=(0.00, 2.5),
                       a_bounds=(-2.0, 2.0), w_bounds=(-2.0, 2.0))
    env     = CircleObstacleField(obstacles=obstacles, robot_radius=0.2)
    nominal = PurePursuitGoal(k_v=0.9, k_a=2.0, k_w=2.0, v_max=1.0, goal_tol=0.3)
    backup  = BackupOCP(
        dt=dt, horizon=15,
        a_bounds=(-2.0, 2.0), w_bounds=(-2.0, 2.0), v_max=2.5,
        obstacles=obstacles, robot_radius=env.robot_radius,
        safe_margin=safe_margin, delta_S=delta_S,
        for_benchmark=False,
    )

    if args.algo == "backup":
        backup_standalone = BackupOCP(
            dt=dt, horizon=100,
            a_bounds=(-2.0, 2.0), w_bounds=(-2.0, 2.0), v_max=1.5,
            obstacles=obstacles, robot_radius=env.robot_radius,
            safe_margin=safe_margin, delta_S=delta_S,
            Q_pos=10.0, Q_th=0.1, R_a=1.0, R_w=1.0, for_benchmark=True,   # terminal = reach goal, not h_S
        )
        class _BackupController:
            def compute_control(self, x, goal_xy):
                u = backup_standalone.solve(x, goal_xy)
                return u, {"mode": "backup", "T_rem": 0.0,
                        "psi_safe": float("nan"), "event": False,
                        "nom_ms": 0.0, "backup_ms": 0.0}
        controller = _BackupController()
    elif args.algo == "tt_gk":
        controller = TTGatekeeper(
            model=model, nominal_controller=nominal,
            backup_controller=backup, env=env, dt=dt,
            nominal_horizon=1.5, horizon_discount=0.1,
            safe_margin=safe_margin, delta_S=delta_S, b_emp=b_emp,
        )
    else:
        controller = ETGatekeeper(
            model=model, nominal_controller=nominal,
            backup_controller=backup, env=env, dt=dt,
            nominal_horizon=1.5, horizon_discount=0.1,
            safe_margin=safe_margin, delta_S=delta_S,
            a_emp=0.0, b_emp=b_emp,   # ← replace after offline β study
            L_hC=1.0, L_hS=1.0,
        )

    traj, modes, cpu_ms, t_rems, psi_safes, events, nom_times, backup_times = [x.copy()], [], [], [], [], [], [], []
    success = False
    collision_count = 0
    min_clearance = np.inf

    plt.ion()
    fig, ax = plt.subplots(figsize=(6, 6))
    os.makedirs("figures", exist_ok=True)

    for k in range(steps):
        t0 = time.perf_counter()

        if args.algo == "et_gk":
            u, info = controller.compute_control(k, x, goal)
        else:
            u, info = controller.compute_control(x, goal)   # works for both backup and tt_gk

        cpu_ms.append((time.perf_counter() - t0) * 1e3)
        # x = model.step(x, u)
        # sigma = 0.005  # tune this: larger = more noise, more Psi_safe triggers
        # x = model.step(x, u) + np.random.normal(0, sigma, 4)
        # x[3] = np.clip(x[3], 0.0, model.v_max)  # keep v non-negative

        w_bar = 0.2          # [state/s] — tune this; matches the w̄ used in ρ
        w_dir = np.random.randn(4)
        w_dir /= (np.linalg.norm(w_dir) + 1e-12)
        w_mag = np.random.uniform(0.0, w_bar)   # uniform draw inside the ball
        x = model.step(x, u) + dt * w_mag * w_dir
        x[3] = np.clip(x[3], 0.0, model.v_max)


        traj.append(x.copy())
        modes.append(info["mode"])
        t_rems.append(info.get("T_rem", float("nan")))
        psi_safes.append(info.get("psi_safe", float("nan")))
        events.append(info.get("event", True))  # TT-GK always True
        nom_times.append(info.get("nom_ms", 0.0))
        backup_times.append(info.get("backup_ms", 0.0))


        dmin, _ = env.min_signed_distance(x)
        min_clearance = min(min_clearance, dmin)

        if env.in_collision(x):
            collision_count += 1
            print(f"[STOP] Collision at step {k}"); break

        if np.hypot(x[0]-goal[0], x[1]-goal[1]) < 0.5:
            success = True
            print(f"[DONE] Goal reached at step {k}"); break

        # draw_scene(ax, obstacles, goal)
        # tr = np.array(traj)
        # ax.plot(tr[:, 0], tr[:, 1], "k-", alpha=0.8, lw=1.5)
        # draw_robot(ax, x, mode=info["mode"])
        # ax.set_title(f"{args.algo} | {info['mode']} | CPU={cpu_ms[-1]:.1f}ms")
        # In the plotting loop (around line 85):
        draw_scene(ax, obstacles, goal, algo=args.algo)
        draw_trajectory_gradient(ax, traj, modes)  # ← NEW
        draw_robot(ax, x, mode=info["mode"], step=k, robot_radius=env.robot_radius)
        ax.set_title(f"{args.algo} | {info['mode']} | CPU={cpu_ms[-1]:.1f}ms")
        plt.pause(0.001)

        fig.savefig(f"figures/frame_{k:04d}.svg", bbox_inches="tight")
        fig.savefig(f"figures/frame_{k:04d}.png", bbox_inches="tight", dpi=80)

    os.system(f"ffmpeg -framerate {int(1/dt)} -i figures/frame_%04d.png figures/{args.algo}_sim.mp4")

    t_ax = np.arange(len(cpu_ms)) * dt

    for data, ylabel, title, color, fname in [
        (cpu_ms,    "CPU time (ms)",      "CPU Time per Step",         "steelblue", "cpu"),
        (t_rems,    "$T^{rem}_S$ (s)",    "Remaining Switching Time",  "orange",    "t_rem"),
        (psi_safes, "$\\Psi_{safe}$",     "Psi-safe",                  "purple",    "psi_safe"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(t_ax, data, lw=0.8, color=color)
        if fname == "psi_safe":
            ax.axhline(0, color="red", lw=0.8, ls="--")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        plt.tight_layout()
        fig.savefig(f"figures/{args.algo}_{fname}.svg", bbox_inches="tight")
        plt.close(fig)

    plt.ioff(); plt.show()
    cpu_ms = np.array(cpu_ms)
    print(f"Success: {success} | Collisions: {collision_count}")
    print(f"Min clearance: {min_clearance:.3f} m")
    print(f"Mean CPU: {cpu_ms.mean():.3f} ms | p95: {np.percentile(cpu_ms,95):.3f} ms")
    backup_pct = 100*np.mean(["backup" in m for m in modes])
    print(f"Backup usage: {backup_pct:.1f}%")
    n_searches = sum(events)
    print(f"Full GK searches: {n_searches} / {len(events)} steps ({100*n_searches/max(len(events),1):.1f}%)")
    print(f"Mean nominal eval:  {np.mean(nom_times):.3f} ms")
    print(f"Mean backup eval:   {np.mean(backup_times):.3f} ms")


if __name__ == "__main__":
    main()