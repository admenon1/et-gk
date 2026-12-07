#!/usr/bin/env python3
"""Generate the figures and animation used by the static paper website."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.animation as animation
import matplotlib.lines as mlines
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from controllers.backup_mpc import BackupOCP
from controllers.et_gatekeeper import ETGatekeeper
from controllers.pure_pursuit import PurePursuitGoal
from controllers.tt_gatekeeper import TTGatekeeper
from models.unicycle import Unicycle
from utils.environment import CircleObstacleField


ASSET_DIR = REPO_ROOT / "docs" / "assets"

DT = 0.05
MAX_STEPS = 360
ROBOT_RADIUS = 0.2
SAFE_MARGIN = 0.1
DELTA_S = 0.5
B_EMP = 0.27
W_BAR = 0.2

START = np.array([0.5, 0.5, np.pi / 6, 0.5])
GOAL = np.array([14.0, 6.0])
OBSTACLES = [
    {"cx": 3.5, "cy": 4.5, "r": 1.5},
    {"cx": 8.0, "cy": 2.0, "r": 1.2},
    {"cx": 10.0, "cy": 6.0, "r": 1.4},
]

COLORS = {
    "nominal-tt": "#4f4f4f",
    "nominal-inactive": "#2f5d8a",
    "nominal-event": "#b56a1f",
    "backup": "#a33a32",
}


def build_controller(algo: str):
    model = Unicycle(
        dt=DT,
        v_bounds=(0.0, 2.5),
        a_bounds=(-2.0, 2.0),
        w_bounds=(-2.0, 2.0),
    )
    env = CircleObstacleField(OBSTACLES, robot_radius=ROBOT_RADIUS)
    nominal = PurePursuitGoal(
        k_v=0.9,
        k_a=2.0,
        k_w=2.0,
        v_max=1.0,
        goal_tol=0.3,
    )
    backup = BackupOCP(
        dt=DT,
        horizon=15,
        a_bounds=(-2.0, 2.0),
        w_bounds=(-2.0, 2.0),
        v_max=2.5,
        obstacles=OBSTACLES,
        robot_radius=ROBOT_RADIUS,
        safe_margin=SAFE_MARGIN,
        delta_S=DELTA_S,
    )

    common = dict(
        model=model,
        nominal_controller=nominal,
        backup_controller=backup,
        env=env,
        dt=DT,
        nominal_horizon=1.5,
        horizon_discount=0.1,
        safe_margin=SAFE_MARGIN,
        delta_S=DELTA_S,
    )

    if algo == "tt_gk":
        controller = TTGatekeeper(**common, b_emp=B_EMP)
    elif algo == "et_gk":
        controller = ETGatekeeper(
            **common,
            a_emp=0.0,
            b_emp=B_EMP,
            L_hC=1.0,
            L_hS=1.0,
        )
    else:
        raise ValueError(f"Unsupported algorithm: {algo}")

    return model, env, controller


def simulate(algo: str, seed: int = 23) -> dict[str, object]:
    model, env, controller = build_controller(algo)
    rng = np.random.default_rng(seed)
    state = START.copy()
    trajectory = [state.copy()]
    modes: list[str] = []
    events: list[bool] = []

    for step in range(MAX_STEPS):
        if algo == "et_gk":
            control, info = controller.compute_control(step, state, GOAL)
        else:
            control, info = controller.compute_control(state, GOAL)

        disturbance_direction = rng.standard_normal(4)
        disturbance_direction /= np.linalg.norm(disturbance_direction) + 1e-12
        disturbance_magnitude = rng.uniform(0.0, W_BAR)

        state = (
            model.step(state, control)
            + DT * disturbance_magnitude * disturbance_direction
        )
        state[2] = (state[2] + np.pi) % (2 * np.pi) - np.pi
        state[3] = np.clip(state[3], 0.0, model.v_max)

        trajectory.append(state.copy())
        modes.append(str(info["mode"]))
        events.append(bool(info.get("event", algo == "tt_gk")))

        if env.in_collision(state):
            raise RuntimeError(f"{algo} collided while generating website assets")
        if np.linalg.norm(state[:2] - GOAL) < 0.5:
            break

    if np.linalg.norm(state[:2] - GOAL) >= 0.5:
        raise RuntimeError(f"{algo} did not reach the goal within {MAX_STEPS} steps")

    return {
        "algorithm": algo,
        "trajectory": np.asarray(trajectory),
        "modes": modes,
        "events": np.asarray(events, dtype=bool),
    }


def configure_axes(ax: plt.Axes) -> None:
    ax.set_xlim(-0.25, 15.25)
    ax.set_ylim(-0.1, 7.1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x position (m)")
    ax.set_ylabel("y position (m)")
    ax.grid(True, color="#dedede", linewidth=0.6, linestyle=":")
    ax.set_axisbelow(True)

    for obstacle in OBSTACLES:
        ax.add_patch(
            patches.Circle(
                (obstacle["cx"], obstacle["cy"]),
                obstacle["r"] + ROBOT_RADIUS,
                facecolor="#e3e3e3",
                edgecolor="#555555",
                linewidth=1.0,
                zorder=2,
            )
        )

    ax.plot(
        START[0],
        START[1],
        marker="o",
        markersize=5,
        color="#111111",
        linestyle="none",
        zorder=5,
    )
    ax.plot(
        GOAL[0],
        GOAL[1],
        marker="D",
        markersize=6,
        markerfacecolor="white",
        markeredgecolor="#111111",
        linestyle="none",
        zorder=5,
    )


def plot_colored_trajectory(ax: plt.Axes, result: dict[str, object]) -> None:
    trajectory = np.asarray(result["trajectory"])
    modes = list(result["modes"])
    for index, mode in enumerate(modes):
        ax.plot(
            trajectory[index : index + 2, 0],
            trajectory[index : index + 2, 1],
            color=COLORS.get(mode, "#4f4f4f"),
            linewidth=2.0,
            solid_capstyle="round",
            zorder=4,
        )


def trajectory_legend(algo: str) -> list[mlines.Line2D]:
    if algo == "tt_gk":
        items = [
            ("Nominal control", COLORS["nominal-tt"]),
            ("Backup control", COLORS["backup"]),
        ]
    else:
        items = [
            ("Event-inactive nominal", COLORS["nominal-inactive"]),
            ("Event-active nominal", COLORS["nominal-event"]),
            ("Backup control", COLORS["backup"]),
        ]
    return [
        mlines.Line2D([], [], color=color, linewidth=2.2, label=label)
        for label, color in items
    ]


def save_trajectory_figure(result: dict[str, object], filename: str) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.2), constrained_layout=True)
    configure_axes(ax)
    plot_colored_trajectory(ax, result)
    ax.legend(
        handles=trajectory_legend(str(result["algorithm"])),
        loc="lower right",
        frameon=True,
        framealpha=1.0,
        edgecolor="#bdbdbd",
        fontsize=8,
    )
    fig.savefig(
        ASSET_DIR / filename,
        format="svg",
        facecolor="white",
        metadata={"Creator": "ET-GK website asset generator"},
    )
    plt.close(fig)


def save_method_figure() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.45), constrained_layout=True)
    panel_titles = [
        "Event-active: search",
        "Event-inactive: reuse",
        "Trigger: revalidate",
    ]

    time_axis = np.linspace(0.0, 1.0, 180)
    nominal_curve = 0.46 + 0.22 * np.sin(1.25 * np.pi * time_axis)
    switch_fraction = 0.62

    for ax, title in zip(axes, panel_titles):
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_title(title, fontsize=10.5, fontweight="semibold", pad=10)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#b8b8b8")

    axes[0].fill_between(
        time_axis,
        nominal_curve - 0.08,
        nominal_curve + 0.08,
        color="#dfe9f2",
        linewidth=0,
    )
    nominal_mask = time_axis <= switch_fraction
    backup_mask = time_axis >= switch_fraction
    axes[0].plot(
        time_axis[nominal_mask],
        nominal_curve[nominal_mask],
        color=COLORS["nominal-event"],
        linewidth=2.0,
    )
    axes[0].plot(
        time_axis[backup_mask],
        nominal_curve[backup_mask],
        color=COLORS["backup"],
        linewidth=2.0,
    )
    axes[0].axvline(switch_fraction, color="#555555", linestyle="--", linewidth=1.0)
    axes[0].plot(0.0, nominal_curve[0], "o", color="#111111", markersize=4)
    axes[0].plot(1.0, nominal_curve[-1], "D", color="#3d6b47", markersize=5)
    axes[0].text(0.12, 0.17, "execute search", ha="center", fontsize=8.5)
    axes[0].text(switch_fraction, 0.84, r"$T^*_{S,w}$", ha="center", fontsize=9)

    elapsed = 0.34
    axes[1].fill_between(
        time_axis,
        nominal_curve - 0.08,
        nominal_curve + 0.08,
        color="#ececec",
        linewidth=0,
    )
    axes[1].plot(time_axis, nominal_curve, color="#8b8b8b", linewidth=1.4)
    axes[1].plot(
        time_axis[time_axis <= switch_fraction],
        nominal_curve[time_axis <= switch_fraction],
        color=COLORS["nominal-inactive"],
        linewidth=2.0,
    )
    current_y = np.interp(elapsed, time_axis, nominal_curve)
    axes[1].plot(elapsed, current_y, "o", color="#111111", markersize=5)
    axes[1].axvline(switch_fraction, color="#777777", linestyle="--", linewidth=1.0)
    axes[1].annotate(
        r"$T^{rem}_S > \Delta t$",
        xy=((elapsed + switch_fraction) / 2.0, 0.72),
        ha="center",
        fontsize=9,
    )
    axes[1].text(0.5, 0.17, "bypass search", ha="center", fontsize=8.5)

    trigger_time = 0.57
    axes[2].fill_between(
        time_axis,
        nominal_curve - 0.08,
        nominal_curve + 0.08,
        color="#ececec",
        linewidth=0,
    )
    axes[2].plot(time_axis, nominal_curve, color="#8b8b8b", linewidth=1.4)
    trigger_y = np.interp(trigger_time, time_axis, nominal_curve)
    axes[2].plot(trigger_time, trigger_y, "o", color=COLORS["backup"], markersize=6)
    axes[2].axvline(trigger_time, color=COLORS["backup"], linestyle="--", linewidth=1.0)
    axes[2].annotate(
        r"$T^{rem}_S \leq \Delta t$",
        xy=(trigger_time, trigger_y),
        xytext=(0.72, 0.79),
        arrowprops={"arrowstyle": "-", "color": "#555555", "linewidth": 0.8},
        ha="center",
        fontsize=9,
    )
    axes[2].text(0.5, 0.17, "start a new search", ha="center", fontsize=8.5)

    fig.savefig(
        ASSET_DIR / "et-gk-method.svg",
        format="svg",
        facecolor="white",
        metadata={"Creator": "ET-GK website asset generator"},
    )
    plt.close(fig)


def save_hero_media(result: dict[str, object]) -> None:
    trajectory = np.asarray(result["trajectory"])
    modes = list(result["modes"])
    events = np.asarray(result["events"], dtype=bool)
    frame_indices = np.unique(
        np.linspace(1, len(trajectory) - 1, min(180, len(trajectory) - 1), dtype=int)
    )

    fig, ax = plt.subplots(figsize=(10.0, 4.65), constrained_layout=True)
    configure_axes(ax)

    path_line, = ax.plot([], [], color=COLORS["nominal-inactive"], linewidth=2.0, zorder=4)
    event_points, = ax.plot(
        [],
        [],
        linestyle="none",
        marker="o",
        markersize=4.0,
        markerfacecolor=COLORS["nominal-event"],
        markeredgecolor="white",
        markeredgewidth=0.5,
        zorder=6,
    )
    backup_points, = ax.plot(
        [],
        [],
        linestyle="none",
        marker="o",
        markersize=3.5,
        color=COLORS["backup"],
        zorder=6,
    )
    robot_point, = ax.plot([], [], marker="o", color="#111111", markersize=6, zorder=7)
    heading_line, = ax.plot([], [], color="#111111", linewidth=1.2, zorder=7)
    mode_text = ax.text(
        0.012,
        0.975,
        "",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "#bdbdbd", "pad": 4.0},
    )

    def update(frame_number: int):
        index = int(frame_indices[frame_number])
        path_line.set_data(trajectory[: index + 1, 0], trajectory[: index + 1, 1])

        event_indices = np.flatnonzero(events[:index]) + 1
        event_points.set_data(
            trajectory[event_indices, 0] if len(event_indices) else [],
            trajectory[event_indices, 1] if len(event_indices) else [],
        )

        backup_indices = np.array(
            [i + 1 for i, mode in enumerate(modes[:index]) if mode == "backup"],
            dtype=int,
        )
        backup_points.set_data(
            trajectory[backup_indices, 0] if len(backup_indices) else [],
            trajectory[backup_indices, 1] if len(backup_indices) else [],
        )

        state = trajectory[index]
        robot_point.set_data([state[0]], [state[1]])
        heading_length = 0.35
        heading_line.set_data(
            [state[0], state[0] + heading_length * np.cos(state[2])],
            [state[1], state[1] + heading_length * np.sin(state[2])],
        )

        mode = modes[min(index - 1, len(modes) - 1)]
        labels = {
            "nominal-inactive": "Nominal control - event inactive",
            "nominal-event": "Nominal control - event active",
            "backup": "Backup control",
        }
        mode_text.set_text(labels.get(mode, mode))
        return path_line, event_points, backup_points, robot_point, heading_line, mode_text

    movie = animation.FuncAnimation(
        fig,
        update,
        frames=len(frame_indices),
        interval=1000 / 15,
        blit=False,
        repeat=True,
    )
    writer = animation.FFMpegWriter(
        fps=15,
        codec="libx264",
        bitrate=1800,
        extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        metadata={"title": "ET-GK navigation simulation"},
    )
    movie.save(ASSET_DIR / "et-gk-hero.mp4", writer=writer, dpi=120)

    update(len(frame_indices) - 1)
    poster_png = ASSET_DIR / ".et-gk-hero-poster.png"
    fig.savefig(poster_png, dpi=150, facecolor="white")
    with Image.open(poster_png) as poster:
        poster.save(
            ASSET_DIR / "et-gk-hero-poster.webp",
            format="WEBP",
            quality=92,
            method=6,
        )
    poster_png.unlink()
    plt.close(fig)


def main() -> None:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    print("Simulating TT-GK ...", flush=True)
    tt_result = simulate("tt_gk")
    print("Simulating ET-GK ...", flush=True)
    et_result = simulate("et_gk")

    print("Writing trajectory figures ...", flush=True)
    save_trajectory_figure(tt_result, "tt-gk-trajectory.svg")
    save_trajectory_figure(et_result, "et-gk-trajectory.svg")
    print("Writing method schematic ...", flush=True)
    save_method_figure()
    print("Writing hero video and poster ...", flush=True)
    save_hero_media(et_result)
    print(f"Website assets written to {ASSET_DIR}")


if __name__ == "__main__":
    main()
