#!/usr/bin/env python3
"""
fit_rho.py  —  Fit one scalar constant b_emp such that:

        gamma_emp(tau) = b_emp * tau

is a guaranteed upper envelope on the disturbance-induced deviation:

        d_j(tau) = || x_j^w(tau) - x_hat_j^can(tau) ||

where x_j^w starts from the SAME x_j as the nominal candidate but
is driven by bounded disturbances ||w(t)|| <= W_BAR.

b_emp = max_{j, tau>0}  d_j(tau) / tau

Usage:
    python scripts/fit_rho.py [--plot]

Output:
    Prints b_emp.  Load it into ETGatekeeper as self.b_emp.
"""

import sys, os, argparse
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.unicycle import Unicycle, wrap_angle          # ← wrap_angle imported
from controllers.pure_pursuit import PurePursuitGoal
from controllers.backup_mpc import BackupOCP
from utils.environment import CircleObstacleField

# ── Config ─────────────────────────────────────────────────────────────────────
DT    = 0.05
W_BAR = 0.2   # [state/s] — must match what you use in main_sim.py

OBSTACLES = [
    {"cx": 3.5,  "cy": 4.5, "r": 1.5},
    {"cx": 8.0,  "cy": 2.0, "r": 1.2},
    {"cx": 10.0,  "cy": 6.0, "r": 1.4},
]
GOAL = np.array([13.5, 6.0])

model   = Unicycle(dt=DT, v_bounds=(0.0, 2.5), a_bounds=(-2.0, 2.0), w_bounds=(-2.0, 2.0))
env     = CircleObstacleField(obstacles=OBSTACLES, robot_radius=0.25)
nominal = PurePursuitGoal(k_v=0.9, k_a=2.0, k_w=2.0, v_max=1.0, goal_tol=0.3)
backup  = BackupOCP(
    dt=DT, horizon=15,
    a_bounds=(-2.0, 2.0), w_bounds=(-2.0, 2.0), v_max=2.5,
    obstacles=OBSTACLES, robot_radius=env.robot_radius,
    safe_margin=0.05, delta_S=0.5,
)

T_S_STEPS   = int(round(1.5 / DT))
T_B_STEPS   = backup.N
TOTAL_STEPS = T_S_STEPS + T_B_STEPS
TAU_LEN     = TOTAL_STEPS + 1

# ── Sampling config ────────────────────────────────────────────────────────────
N_STATES = 50


# ── Feasible states scattered across the workspace ────────────────────────────
def collect_feasible_states(rng, n):
    states = []
    while len(states) < n:
        x = np.array([rng.uniform(0.5, 14.5), rng.uniform(0.5, 14.5),
                      rng.uniform(-np.pi, np.pi), rng.uniform(0.2, 0.9)])
        if env.min_signed_distance(x)[0] > 0.3:
            states.append(x)
    return states


# ── Nominal committed trajectory (w = 0) ──────────────────────────────────────
def run_nominal_traj(x0):
    """Returns ((TAU_LEN,4) array, U_seq) or (None, None) if infeasible."""
    traj = [np.array(x0)]
    x = np.array(x0, dtype=float)
    for _ in range(T_S_STEPS):
        u = nominal.compute_control(x, GOAL)
        x = model.step(x, u)
        traj.append(x.copy())
    try:
        U_seq = backup.solve_full_sequence(x, GOAL)
    except Exception:
        return None, None
    for i in range(T_B_STEPS):
        x = model.step(x, U_seq[i])
        traj.append(x.copy())
    return np.array(traj), U_seq


# ── Disturbance signal library ─────────────────────────────────────────────────
def build_disturbance_signals(rng):
    """Returns list of (TOTAL_STEPS, 4) arrays, each row ||w|| <= W_BAR."""
    sigs = []
    # Constant ± coordinate-axis
    for i in range(4):
        for sign in (+1, -1):
            w = np.zeros((TOTAL_STEPS, 4))
            w[:, i] = sign * W_BAR
            sigs.append(w)
    # Random constant direction, ||w|| = W_BAR
    for _ in range(6):
        d = rng.standard_normal(4); d /= np.linalg.norm(d)
        sigs.append(np.tile(d * W_BAR, (TOTAL_STEPS, 1)))
    # Piecewise-constant switching
    flip = max(1, T_S_STEPS // 4)
    for _ in range(4):
        w = np.zeros((TOTAL_STEPS, 4))
        for start in range(0, TOTAL_STEPS, flip):
            d = rng.standard_normal(4); d /= np.linalg.norm(d)
            w[start: start + flip] = d * W_BAR
        sigs.append(w)
    # Monte-Carlo: uniform in ball
    for _ in range(6):
        d = rng.standard_normal((TOTAL_STEPS, 4))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        mag = rng.uniform(0.0, W_BAR, (TOTAL_STEPS, 1))
        sigs.append(d * mag)
    return sigs


# ── Disturbed trajectory — same x0, NO initial perturbation ───────────────────
def run_perturbed_traj(x0, U_seq_nom, w_seq):
    """
    Simulate from the SAME x0 as the nominal candidate.
    Disturbance w_seq applied at every step.  No NMPC call here.
    """
    traj = [np.array(x0)]
    x = np.array(x0, dtype=float)
    for i in range(T_S_STEPS):
        u = nominal.compute_control(x, GOAL)
        x = model.step(x, u) + DT * w_seq[i]
        x[2] = wrap_angle(x[2])               # ← fix bug 1: re-wrap θ after disturbance
        x[3] = np.clip(x[3], 0.0, model.v_max)
        traj.append(x.copy())
    for i in range(T_B_STEPS):
        x = model.step(x, U_seq_nom[i]) + DT * w_seq[T_S_STEPS + i]
        x[2] = wrap_angle(x[2])               # ← fix bug 1: re-wrap θ after disturbance
        x[3] = np.clip(x[3], 0.0, model.v_max)
        traj.append(x.copy())
    return np.array(traj)


# ── Angle-aware state difference ──────────────────────────────────────────────
def state_diff_norm(a, b):
    """
    Euclidean norm of (a - b) with θ (index 2) wrapped to (−π, π].
    Prevents 2π jumps in d_seq when θ crosses the ±π boundary.
    Shape: a, b are (TAU_LEN, 4); returns (TAU_LEN,).
    """
    diff = a - b                                              # (TAU_LEN, 4)
    diff[:, 2] = np.vectorize(wrap_angle)(diff[:, 2])        # ← fix bug 2: wrap θ diff
    return np.linalg.norm(diff, axis=1)


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    rng = np.random.default_rng(42)

    print("Collecting feasible states ...")
    states = collect_feasible_states(rng, N_STATES)
    print(f"  → {len(states)} states")

    disturbances = build_disturbance_signals(rng)
    tau_vals = np.arange(TAU_LEN) * DT

    print(f"NMPC solves planned: {N_STATES}")
    print(f"Total rollouts: {N_STATES * len(disturbances)}")

    ys = []

    for si, x0 in enumerate(states):
        nom_traj, U_seq_nom = run_nominal_traj(x0)
        if nom_traj is None:
            print(f"  state {si}: nominal infeasible, skipping")
            continue

        # ── All disturbance signals — pure numpy, no NMPC ─────────────────────
        for w_seq in disturbances:
            pert = run_perturbed_traj(x0, U_seq_nom, w_seq)
            d_seq = state_diff_norm(pert, nom_traj)          # ← angle-aware norm

            for i in range(1, TAU_LEN):
                ys.append(d_seq[i] / tau_vals[i])

        print(f"  state {si+1}/{len(states)} done")

    ys = np.array(ys)
    print(f"\nData points: {len(ys)}")

    # ── b_emp = max  d(tau)/tau  — guaranteed upper envelope ──────────────────
    b_emp = float(np.max(ys))

    print(f"\n  b_emp = {b_emp:.6f}")
    print(f"\n  gamma_emp(tau) = {b_emp:.4f} * tau")

    if args.plot:
        import matplotlib.pyplot as plt
        tau_ax = np.arange(TAU_LEN) * DT
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(np.tile(tau_ax[1:], len(ys) // (TAU_LEN - 1)),
                   ys, s=1, alpha=0.1, color="steelblue", label="d(τ)/τ samples")
        ax.axhline(b_emp, color="r", lw=2, label=f"b_emp = {b_emp:.4f}")
        ax.set_xlabel("τ (s)")
        ax.set_ylabel("d(τ) / τ")
        ax.set_title("Empirical γ fit:  d(τ)/τ  ≤  b_emp")
        ax.legend()
        plt.tight_layout()
        plt.savefig("rho_fit.png", dpi=100)
        plt.show()
        print("Plot saved → rho_fit.png")


if __name__ == "__main__":
    main()