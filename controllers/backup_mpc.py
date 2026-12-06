import casadi as ca
import numpy as np


class BackupOCP:
    def __init__(self, dt, horizon=35,
             a_bounds=(-1.5, 1.5), w_bounds=(-2.0, 2.0),
             v_max=1.2, obstacles=None, robot_radius=0.25,
             safe_margin=0.15, delta_S=0.3,
             Q_pos=3.0, Q_th=0.1, R_a=1.0, R_w=0.05, for_benchmark=False): 
        self.dt = dt
        self.N = int(horizon)
        self.a_min, self.a_max = a_bounds
        self.w_min, self.w_max = w_bounds
        self.v_max = v_max
        self.obstacles = obstacles or []
        self.robot_radius = float(robot_radius)
        self.safe_margin = float(safe_margin)
        self.delta_S = float(delta_S)
        self.Q_pos, self.Q_th = Q_pos, Q_th
        self.R_a, self.R_w = R_a, R_w
        self.nx, self.nu = 4, 2
        self._nw = self.nx * (self.N + 1) + self.nu * self.N
        self._offset_u = self.nx * (self.N + 1)   # ← assign FIRST
        self.for_benchmark = for_benchmark
        self._build_solver()                 # ← then build

    def _build_solver(self):
        N, nx, nu = self.N, self.nx, self.nu
        X     = ca.SX.sym("X", nx, N + 1)
        U     = ca.SX.sym("U", nu, N)
        x0_p  = ca.SX.sym("x0", nx)
        gxy_p = ca.SX.sym("gxy", 2)

        w, lbw, ubw, g, lbg, ubg, J = [], [], [], [], [], [], 0

        for k in range(N + 1):
            w += [X[:, k]]
            lbw += [-ca.inf, -ca.inf, -ca.inf, 0.0]
            ubw += [ ca.inf,  ca.inf,  ca.inf, self.v_max]
        for k in range(N):
            w += [U[:, k]]
            lbw += [self.a_min, self.w_min]
            ubw += [self.a_max, self.w_max]

        g += [X[:, 0] - x0_p]; lbg += [0]*nx; ubg += [0]*nx

        for k in range(N):
            xk, uk = X[:, k], U[:, k]
            vk, thk, ak, wk = xk[3], xk[2], uk[0], uk[1]
            f = ca.vertcat(vk*ca.cos(thk), vk*ca.sin(thk), wk, ak)
            g += [X[:, k+1] - (xk + self.dt*f)]; lbg += [0]*nx; ubg += [0]*nx
            J += self.R_a*ak**2 + self.R_w*wk**2
            ex = xk[0] - gxy_p[0]
            ey = xk[1] - gxy_p[1]
            J += self.Q_pos * (ex*ex + ey*ey)
            
            # Benchmark MPC (N_obs constraints per step — slower, standard MPC formulation):
            if self.for_benchmark:
                for ob in self.obstacles:
                    dx = xk[0] - float(ob["cx"]); dy = xk[1] - float(ob["cy"])
                    r2 = (float(ob["r"]) + self.robot_radius + self.safe_margin)**2
                    g += [dx*dx + dy*dy - r2]; lbg += [0.]; ubg += [ca.inf]
            else:
                h_C_k = None
                for ob in self.obstacles:
                    dx = xk[0] - float(ob["cx"]); dy = xk[1] - float(ob["cy"])
                    expr = dx*dx + dy*dy - (float(ob["r"]) + self.robot_radius + self.safe_margin)**2
                    h_C_k = expr if h_C_k is None else ca.fmin(h_C_k, expr)
                g += [h_C_k]; lbg += [0.]; ubg += [ca.inf]

            

        xN = X[:, N]
        J += self.Q_pos * ((xN[0]-gxy_p[0])**2 + (xN[1]-gxy_p[1])**2)
        J += self.Q_th * xN[2]**2


        # Gatekeeper mode: h_S terminal safety constraint (original)
        h_S_N = None
        for ob in self.obstacles:
            dx = xN[0] - float(ob["cx"]); dy = xN[1] - float(ob["cy"])
            expr = dx*dx + dy*dy - (float(ob["r"]) + self.robot_radius + self.safe_margin + self.delta_S)**2
            h_S_N = expr if h_S_N is None else ca.fmin(h_S_N, expr)
        g += [h_S_N]; lbg += [0.]; ubg += [ca.inf]

        nlp = {"x": ca.vertcat(*w), "f": J, "g": ca.vertcat(*g),
               "p": ca.vertcat(x0_p, gxy_p)}
        self._solver = ca.nlpsol(f"backup_ocp_{id(self)}", "ipopt", nlp,
                                 {"ipopt.print_level": 0, "print_time": 0,
                                  "ipopt.max_iter": 400})
        self._lbw = np.array(lbw, dtype=float)
        self._ubw = np.array(ubw, dtype=float)
        self._lbg = np.array(lbg, dtype=float)
        self._ubg = np.array(ubg, dtype=float)

    def _optimize(self, x0, goal_xy):
        p = np.array([*x0, *goal_xy], dtype=float)
        sol = self._solver(x0=np.zeros(self._nw), lbx=self._lbw, ubx=self._ubw,
                           lbg=self._lbg, ubg=self._ubg, p=p)
        z = np.array(sol["x"]).squeeze()
        return z[self._offset_u: self._offset_u + self.nu*self.N].reshape(self.N, self.nu)

    def solve_full_sequence(self, x0, goal_xy):
        return self._optimize(np.asarray(x0, dtype=float).flatten(), goal_xy)

    def solve(self, x0, goal_xy):
        return np.array(self._optimize(np.asarray(x0, dtype=float).flatten(), goal_xy)[0], dtype=float).copy()