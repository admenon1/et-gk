import numpy as np


class ETGatekeeper:
    def __init__(self, model, nominal_controller, backup_controller, env, dt,
                 nominal_horizon=1.5, horizon_discount=0.1,
                 safe_margin=0.15, delta_S=0.3,
                 a_emp=1.0, b_emp=2.0, L_hC=1.0, L_hS=1.0):
        self.model = model
        self.nominal = nominal_controller
        self.backup = backup_controller
        self.env = env
        self.dt = dt          # control period δt
        self.nominal_horizon = nominal_horizon
        self.horizon_discount = horizon_discount
        self.safe_margin = safe_margin
        self.delta_S = delta_S
        self.a_emp = a_emp
        self.b_emp = b_emp
        self.L_hC = L_hC
        self.L_hS = L_hS

        # Committed trajectory bookkeeping
        self._com_traj   = None   # list of 4D states
        self._Ts_star_k  = 0      # T*_S in steps at last event
        self._event_k    = None   # step index of last event

    # ── helpers ──────────────────────────────────────────────────────────────

    # def _beta(self, r, tau):
    #     return self.C_emp * np.exp(self.L_emp * tau) * r

    def _rho(self, r, tau):
        return r + self.a_emp * tau * r + self.b_emp * tau   # = (1 + a*tau)*r + b*tau
    
    def _h_C(self, x, i):
        tau = i * self.dt
        return self.env.min_signed_distance(x)[0] - self.safe_margin - self.b_emp * tau

    def _h_S(self, x, i):
        tau = i * self.dt
        return self.env.min_signed_distance(x)[0] - self.safe_margin - self.delta_S - self.b_emp * tau

    def _candidate_valid(self, x0, goal_xy, Ts_steps):
        x = np.array(x0, dtype=float)
        for i in range(Ts_steps):
            u = self.nominal.compute_control(x, goal_xy)
            x = self.model.step(x, u)
            if self._h_C(x, i + 1) < 0:
                return False, None
        try:
            U_seq = self.backup.solve_full_sequence(x, goal_xy)
        except Exception:
            return False, None
        for i in range(self.backup.N):
            x = self.model.step(x, U_seq[i])
            if self._h_C(x, Ts_steps + i + 1) < 0:
                return False, None
        if self._h_S(x, Ts_steps + self.backup.N) < 0:
            return False, None
        return True, U_seq

    def _find_Ts_star(self, x, goal_xy):
        max_s = int(round(self.nominal_horizon / self.dt))
        disc  = max(1, int(round(self.horizon_discount / self.dt)))
        for Ts in range(max_s, -1, -disc):
            valid, U_seq = self._candidate_valid(x, goal_xy, Ts)
            if valid:
                return Ts, U_seq
        return 0, None

    def _build_committed_traj(self, x, goal_xy, Ts_steps, U_seq):
        """Simulate and store the full committed trajectory."""
        traj = [np.array(x, dtype=float)]
        state = np.array(x, dtype=float)
        for _ in range(Ts_steps):
            u = self.nominal.compute_control(state, goal_xy)
            state = self.model.step(state, u)
            traj.append(state.copy())
        if U_seq is not None:
            for i in range(self.backup.N):
                state = self.model.step(state, U_seq[i])
                traj.append(state.copy())
        return traj

    def _run_event(self, k, x, goal_xy):
        Ts_star, U_seq = self._find_Ts_star(x, goal_xy)
        self._com_traj  = self._build_committed_traj(x, goal_xy, Ts_star, U_seq)
        self._Ts_star_k = Ts_star
        self._event_k   = k
        return Ts_star, U_seq

    # ── event conditions ─────────────────────────────────────────────────────

    def _T_rem(self, k):
        """Remaining switching time in seconds."""
        elapsed = k - self._event_k
        self._T_rem_k = max(self._Ts_star_k - elapsed, 0) * self.dt
        return self._T_rem_k

    def _psi_safe(self, k, x):
        elapsed = k - self._event_k
        T_rem_steps = max(self._Ts_star_k - elapsed, 0)
        total_steps = T_rem_steps + self.backup.N

        return np.inf

        if elapsed >= len(self._com_traj):
            return -1.0  # safeguard: should not happen if horizon event works

        D = np.linalg.norm(x - self._com_traj[elapsed])
        suffix = self._com_traj[elapsed: elapsed + total_steps + 1]

        if len(suffix) < total_steps + 1:
            return -1.0  # committed traj too short

        self.psi = np.inf
        for i, x_com in enumerate(suffix[:-1]):
            tau = i * self.dt
            self.psi = min(self.psi, self._h_C(x_com, i) - self.L_hC * self._rho(D, tau))

        tau_term = total_steps * self.dt
        self.psi = min(self.psi, self._h_S(suffix[-1], total_steps) - self.L_hS * self._rho(D, tau_term))
        return self.psi

    # ── main entry point ─────────────────────────────────────────────────────

    def compute_control(self, k, x, goal_xy):
        """k: integer step index (must be passed from simulation loop)."""

        # ── Event active ──────────────────────────────────────────────────
        is_initial  = self._com_traj is None
        horizon_evt = (not is_initial) and (self._T_rem(k) <= self.dt)
        psi_evt     = (not is_initial) and (not horizon_evt) and (self._psi_safe(k, x) <= 0)

        if is_initial or horizon_evt or psi_evt:
            trigger = "init" if is_initial else ("horizon" if horizon_evt else "psi_safe")
            Ts_star, U_seq = self._run_event(k, x, goal_xy)

            if Ts_star > 0:
                u = self.nominal.compute_control(x, goal_xy)
                return u, {"mode": "nominal-event", "Ts_star": Ts_star,
                           "event": True, "trigger": trigger, "T_rem": self._T_rem(k), "psi_safe": self._psi_safe(k, x)}
            else:
                # Apply u*_0 from the validated candidate — do NOT re-solve
                u_b = np.array(U_seq[0], dtype=float) if U_seq is not None \
                      else self.backup.solve(x, goal_xy)
                return u_b, {"mode": "backup", "Ts_star": 0,
                             "event": True, "trigger": trigger, "T_rem": self._T_rem(k),
                            "psi_safe": self._psi_safe(k, x)}

        # ── Event inactive ────────────────────────────────────────────────
        u = self.nominal.compute_control(x, goal_xy)
        return u, {"mode": "nominal-inactive", "Ts_star": self._Ts_star_k,
                   "event": False, "T_rem": self._T_rem(k), "psi_safe": self._psi_safe(k, x)}