import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


def draw_scene(ax, obstacles, goal_xy, algo="et_gk"):
    """Draw obstacles, goal, and background."""
    ax.clear()
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.2, linestyle="--", color="gray")
    
    # Gradient or themed background
    ax.set_facecolor("#f8f9fa")
    
    # Draw obstacles with variation
    for i, ob in enumerate(obstacles):
        circle = plt.Circle(
            (ob["cx"], ob["cy"]), ob["r"],
            color="#d62728", alpha=0.35, edgecolor="#8b0000", linewidth=2
        )
        ax.add_patch(circle)
        # # Add obstacle index label
        # ax.text(ob["cx"], ob["cy"], str(i), 
        #         ha="center", va="center", fontsize=8, color="white", weight="bold")
    
    # Goal with star and glow effect
    ax.plot(goal_xy[0], goal_xy[1], "D", color="#2ca02c", markersize=16, 
            markeredgecolor="#0d5a0d", markeredgewidth=2, label="Goal", zorder=10)
    
    ax.set_xlim(-0.5, 15.5)
    ax.set_ylim(0.0, 7.0)    # ← was 15.5
    ax.set_xlabel("X (m)", fontsize=10, weight="bold")
    ax.set_ylabel("Y (m)", fontsize=10, weight="bold")
    # ax.legend(loc="upper left", fontsize=9)


def draw_robot(ax, x, mode="nominal-inactive", step=None, robot_radius=0.25):
    color_map = {
        "nominal-inactive": {"color": "#1f77b4"},
        "nominal-event":    {"color": "#ff7f0e"},
        "nominal-tt":       {"color": "#2ca02c"},
        "backup":           {"color": "#d62728"},
    }
    col = color_map.get(mode, {"color": "#7f7f7f"})["color"]

    # Robot body — drawn in data coordinates with the actual physical radius
    body = plt.Circle(
        (x[0], x[1]), robot_radius,
        color=col, alpha=0.85,
        edgecolor="black", linewidth=1.5, zorder=5
    )
    ax.add_patch(body)

    # Direction arrow
    arrow_len = robot_radius * 1.8
    ax.arrow(
        x[0], x[1],
        arrow_len * np.cos(x[2]), arrow_len * np.sin(x[2]),
        head_width=robot_radius * 0.5, head_length=robot_radius * 0.4,
        fc=col, ec="black", linewidth=1.2,
        length_includes_head=True, zorder=6
    )


def draw_trajectory_gradient(ax, traj, modes):
    """Draw trajectory with color gradient based on mode."""
    mode_colors = {
        "nominal-inactive": "#1f77b4",
        "nominal-event":    "#ff7f0e",
        "nominal-tt":       "#2ca02c",
        "backup":           "#d62728",
    }
    
    traj = np.array(traj)
    for i in range(len(traj) - 1):
        mode = modes[i] if i < len(modes) else "nominal-inactive"
        col = mode_colors.get(mode, "#7f7f7f")
        ax.plot(traj[i:i+2, 0], traj[i:i+2, 1], color=col, alpha=0.6, lw=2, zorder=1)


def plot_diagnostics_panel(fig, cpu_ms, modes, t_rems, psi_safes, algo):
    """Add a diagnostic panel showing real-time metrics."""
    # Add text box with current stats
    if len(cpu_ms) > 0:
        stats_text = (
            f"Algorithm: {algo.upper()}\n"
            f"Step: {len(cpu_ms)}\n"
            f"CPU: {cpu_ms[-1]:.2f} ms\n"
            f"Mean CPU: {np.mean(cpu_ms):.2f} ms\n"
            f"Mode: {modes[-1] if modes else 'N/A'}"
        )
        fig.text(0.02, 0.98, stats_text, transform=fig.transFigure,
                fontsize=9, verticalalignment="top", family="monospace",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8))