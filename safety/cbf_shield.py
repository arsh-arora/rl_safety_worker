# safety/cbf_shield.py
import numpy as np
from qpsolvers import solve_qp

class CBFShield:
    def __init__(self, u_max=1.0, alpha=5.0, w_u=1.0, eps=1e-8):
        self.u_max = u_max
        self.alpha = alpha
        self.w_u = w_u
        self.eps = eps

    def solve(self, u_rl, A_list, b_list):
        """
        Project RL action u_rl to the closest u that satisfies A u >= b (CBF constraints)
        with box limits |u_i| <= u_max.
        Quadratic prog: min 0.5*(u-u_rl)^T I (u-u_rl)
        s.t. A u >= b;  -u_max <= u <= u_max
        """
        n = u_rl.size
        P = np.eye(n) * self.w_u
        q = -P @ u_rl

        # Inequalities: A u >= b  ==>  (-A) u <= (-b)
        A = []
        lb = []
        ub = []

        if A_list:
            A_mat = -np.vstack(A_list)
            b_vec = -np.hstack(b_list)
            A.append(A_mat); ub.append(b_vec)

        # Box: -u_max <= u <= u_max
        A_box = np.vstack([ np.eye(n), -np.eye(n) ])
        b_box = np.hstack([ np.full(n, self.u_max), np.full(n, self.u_max) ])
        A.append(A_box); ub.append(b_box)

        A = np.vstack(A); ub = np.hstack(ub)

        u = solve_qp(P, q, A, ub, solver="osqp")
        if u is None or np.any(np.isnan(u)) or np.any(np.isinf(u)):
            # If infeasible or contains NaN/Inf, fallback to safe action (zero)
            return np.zeros_like(u_rl)
        # Clip to ensure bounds are respected
        return np.clip(u, -self.u_max, self.u_max)
