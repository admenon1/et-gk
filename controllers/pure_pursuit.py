import numpy as np
from models.unicycle import wrap_angle


class PurePursuitGoal:
    def __init__(self, k_v=0.9, k_a=2.0, k_w=2.0, v_max=1.0, goal_tol=0.3):
        self.k_v = k_v
        self.k_a = k_a
        self.k_w = k_w
        self.v_max = v_max
        self.goal_tol = goal_tol

    def compute_control(self, x, goal_xy):
        px, py, th, v = x
        dx, dy = goal_xy[0] - px, goal_xy[1] - py
        dist = np.hypot(dx, dy)

        if dist < self.goal_tol:
            return np.array([-self.k_a * v, 0.0])  # decelerate to stop

        e_th = wrap_angle(np.arctan2(dy, dx) - th)
        v_des = float(np.clip(self.k_v * dist, 0.0, self.v_max))
        return np.array([self.k_a * (v_des - v), self.k_w * e_th], dtype=float)