import numpy as np
import time


class TTGatekeeper:
    def __init__(self, model, nominal_controller, backup_controller, env, dt,
                 nominal_horizon=1.5, horizon_discount=0.1,
                 safe_margin=0.15, delta_S=0.3, b_emp=0.0):
        self.model = model
        self.nominal = nominal_controller
        self.backup = backup_controller
        self.env = env
        self.dt = dt
        self.nominal_horizon = nominal_horizon
        self.horizon_discount = horizon_discount
        self.safe_margin = safe_margin
        self.delta_S = delta_S
        self.b_emp = b_emp

    # def _h_C(self, x):
    #     return self.env.min_signed_distance(x)[0] - self.safe_margin

    def _h_C(self, x, i):
        tau = i * self.dt
        return self.env.min_signed_distance(x)[0] - self.safe_margin - self.b_emp * tau

    # def _h_S(self, x):
    #     return self.env.min_signed_distance(x)[0] - self.safe_margin - self.delta_S

    def _h_S(self, x, i):
        tau = i * self.dt
        return self.env.min_signed_distance(x)[0] - self.safe_margin - self.delta_S - self.b_emp * tau

    def _candidate_valid(self, x0, goal_xy, Ts_steps):
        x = np.array(x0, dtype=float)
        for i in range(Ts_steps):
            u = self.nominal.compute_control(x, goal_xy)
            x = self.model.step(x, u)
            if self._h_C(x, i + 1) < 0:
                return False, None, 0.0          # ← was missing 0.0
        t0 = time.perf_counter()
        try:
            U_seq = self.backup.solve_full_sequence(x, goal_xy)
        except Exception:
            return False, None, (time.perf_counter() - t0) * 1e3   # ← was missing time
        for k in range(self.backup.N):
            x = self.model.step(x, U_seq[k])
            if self._h_C(x ,Ts_steps + k + 1) < 0:
                return False, None, (time.perf_counter() - t0) * 1e3
        backup_ms = (time.perf_counter() - t0) * 1e3
        if self._h_S(x, Ts_steps + self.backup.N) < 0:
            return False, None, backup_ms        # ← was missing backup_ms
        return True, U_seq, backup_ms

    def _find_Ts_star(self, x, goal_xy):
        total_backup_ms = 0.0
        max_s = int(round(self.nominal_horizon / self.dt))
        disc  = max(1, int(round(self.horizon_discount / self.dt)))
        for Ts in range(max_s, -1, -disc):
            valid, U_seq, bms = self._candidate_valid(x, goal_xy, Ts)
            total_backup_ms += bms
            if valid:
                return Ts, U_seq, total_backup_ms
        return 0, None, total_backup_ms

    def compute_control(self, x, goal_xy):
        t0 = time.perf_counter()
        nom_u = self.nominal.compute_control(x, goal_xy)
        nom_ms = (time.perf_counter() - t0) * 1e3

        Ts_star, U_seq, backup_ms = self._find_Ts_star(x, goal_xy)

        if Ts_star > 0:
            info = {"mode": "nominal-tt", "Ts_star": Ts_star,
                    "nom_ms": nom_ms, "backup_ms": backup_ms}
            return nom_u, info
        u_b = np.array(U_seq[0], dtype=float) if U_seq is not None else self.backup.solve(x, goal_xy)
        return u_b, {"mode": "backup", "Ts_star": 0,
                    "nom_ms": nom_ms, "backup_ms": backup_ms}