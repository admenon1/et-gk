import numpy as np


def wrap_angle(a: float) -> float:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class Unicycle:
    """Dynamic unicycle: x=[px,py,theta,v], u=[a,omega]"""
    def __init__(self, dt: float,
                 v_bounds=(0.0, 1.2),
                 a_bounds=(-1.5, 1.5),
                 w_bounds=(-2.0, 2.0)):
        self.dt = dt
        self.v_min, self.v_max = v_bounds
        self.a_min, self.a_max = a_bounds
        self.w_min, self.w_max = w_bounds

    def clamp_u(self, u):
        return np.array([
            np.clip(u[0], self.a_min, self.a_max),
            np.clip(u[1], self.w_min, self.w_max),
        ], dtype=float)

    def f(self, x, u):
        px, py, th, v = x
        a, w = self.clamp_u(u)
        v = float(np.clip(v, self.v_min, self.v_max))
        return np.array([v*np.cos(th), v*np.sin(th), w, a], dtype=float)

    def step(self, x, u):
        xn = np.array(x, dtype=float) + self.dt * self.f(x, u)
        xn[2] = wrap_angle(xn[2])
        xn[3] = float(np.clip(xn[3], self.v_min, self.v_max))
        return xn