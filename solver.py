"""
solver.py — MPC 求解器 (OOP 封装)

MpcSolver 负责: 接收模型 + 参数 → 求解 → 输出最优控制序列.
只做求解, 不涉及路径/仿真逻辑, 便于独立调试和优化.
"""

import numpy as np
from scipy.optimize import minimize
from cvxopt import matrix as cvx_matrix, solvers as cvx_solvers

from models import LinearSecondOrderModel, KinematicBicycleModel, ModelConstraints

cvx_solvers.options['show_progress'] = False
cvx_solvers.options['maxiters'] = 200


class MpcSolver:
    """
    MPC 求解器 — 根据模型类型自动选择线性 QP 或非线性 SLSQP.

    用法:
        solver = MpcSolver(model, N_horizon, Q_diag, R_diag, F_diag, constraints)
        U_opt = solver.solve(x_current, x_ref_horizon, u_prev)
    """

    def __init__(
        self,
        model,                              # LinearSecondOrderModel | KinematicBicycleModel
        model_type: str,                    # "linear" | "bicycle"
        N_horizon: int,                     # 预测步数
        Q_diag: list[float],                # 状态代价对角线 [q1,q2,q3,q4]
        R_diag: list[float],                # 控制代价对角线 [r1,r2]
        F_diag: list[float] | None = None,  # 终端代价对角线, None=Q
        constraints: ModelConstraints | None = None,
        penalty_weight: float = 100.0,      # 非线性软约束惩罚系数
    ):
        self.model = model
        self.model_type = model_type
        self.N = N_horizon
        self.nx = model.nx
        self.nu = model.nu

        # 代价矩阵 (对角 → 方阵)
        self.Q = self._diag(Q_diag, self.nx)
        self.R = self._diag(R_diag, self.nu)
        self.F = self._diag(F_diag, self.nx) if F_diag else self.Q

        # 约束
        self.constraints = constraints
        self.penalty_weight = penalty_weight

        # 线性 MPC 预计算 (仅 linear 模型)
        self._A_bar = None
        self._B_bar = None
        if self.model_type == "linear":
            self._build_condensed()

    @staticmethod
    def _diag(values: list[float], size: int) -> np.ndarray:
        arr = np.array(values, dtype=float).flatten()
        m = np.zeros((size, size))
        n = min(len(arr), size)
        for i in range(n):
            m[i, i] = arr[i]
        return m

    # ── 线性 MPC 预处理 ──

    def _build_condensed(self):
        """预构建 condensed dynamics 矩阵 A_bar, B_bar"""
        A, B = self.model.get_linear_dynamics()
        nx, nu, N = self.nx, self.nu, self.N
        self._A_bar = np.zeros((N * nx, nx))
        self._B_bar = np.zeros((N * nx, N * nu))
        for i in range(N):
            self._A_bar[i * nx:(i + 1) * nx, :] = np.linalg.matrix_power(A, i + 1)
            for j in range(i + 1):
                block = np.linalg.matrix_power(A, i - j) @ B
                self._B_bar[i * nx:(i + 1) * nx, j * nu:(j + 1) * nu] = block

    # ── 统一求解入口 ──

    def solve(self,
              x_current: np.ndarray,
              x_ref_horizon: np.ndarray,
              u_prev: np.ndarray | None = None) -> np.ndarray:
        """
        求解 MPC, 返回最优控制序列 (N, nu).

        Args:
            x_current:      当前状态 (nx,)
            x_ref_horizon:  参考窗口 (N, nx)
            u_prev:         上一时刻预测序列 (N, nu) 或控制向量 (nu,), warm-start
        """
        if self.model_type == "linear":
            return self._solve_linear_qp(x_current, x_ref_horizon)
        else:
            return self._solve_nonlinear_slsqp(x_current, x_ref_horizon, u_prev)

    # ═══════════════════════════════════════
    #  线性 QP 求解
    # ═══════════════════════════════════════

    def _solve_linear_qp(self, x0: np.ndarray,
                         x_ref: np.ndarray) -> np.ndarray:
        """
        Condensed QP → cvxopt.

        min  ½ Uᵀ P U + qᵀ U
        s.t. G·U ≤ h
        """
        N, nx, nu = self.N, self.nx, self.nu
        A_bar, B_bar = self._A_bar, self._B_bar

        # 代价
        Q_bar = np.kron(np.eye(N - 1), self.Q)
        Q_bar = np.block([[Q_bar, np.zeros(((N - 1) * nx, nx))],
                           [np.zeros((nx, (N - 1) * nx)), self.F]])
        R_bar = np.kron(np.eye(N), self.R)

        d = A_bar @ x0 - x_ref.reshape(-1)
        P = 2.0 * (B_bar.T @ Q_bar @ B_bar + R_bar)
        q = 2.0 * (B_bar.T @ Q_bar @ d)
        P = (P + P.T) / 2 + 1e-8 * np.eye(N * nu)

        # 不等式约束
        G_list, h_list = [], []

        if self.constraints is not None:
            u_min, u_max = self.constraints.u_min, self.constraints.u_max
            if u_min is not None and u_max is not None:
                G_list.append(np.eye(N * nu))
                h_list.append(np.tile(u_max, N))
                G_list.append(-np.eye(N * nu))
                h_list.append(np.tile(-u_min, N))

            x_min, x_max = self.constraints.x_min, self.constraints.x_max
            if x_min is not None and x_max is not None:
                for i in range(nx):
                    if not (np.isfinite(x_min[i]) or np.isfinite(x_max[i])):
                        continue
                    for k in range(N):
                        row = k * nx + i
                        B_row = B_bar[row:row + 1, :]
                        ax0 = float(A_bar[row:row + 1, :] @ x0)
                        if np.isfinite(x_max[i]):
                            G_list.append(B_row)
                            h_list.append(np.array([x_max[i] - ax0]))
                        if np.isfinite(x_min[i]):
                            G_list.append(-B_row)
                            h_list.append(np.array([-x_min[i] + ax0]))

        # QP 求解
        P_cvx = cvx_matrix(P)
        q_cvx = cvx_matrix(q)
        if G_list:
            G_full = np.vstack(G_list)
            h_full = np.concatenate(h_list)
            sol = cvx_solvers.qp(P_cvx, q_cvx, cvx_matrix(G_full), cvx_matrix(h_full))
        else:
            sol = cvx_solvers.qp(P_cvx, q_cvx)

        return np.array(sol['x']).flatten().reshape(N, nu)

    # ═══════════════════════════════════════
    #  非线性 SLSQP 求解
    # ═══════════════════════════════════════

    def _solve_nonlinear_slsqp(self, z0: np.ndarray,
                                z_ref: np.ndarray,
                                u_prev: np.ndarray | None = None) -> np.ndarray:
        """
        非线性 MPC → scipy SLSQP.

        Warm-start: 移位上一时刻最优解 (标准 MPC 做法).
        状态约束用二次惩罚法.
        """
        N, nx, nu = self.N, self.nx, self.nu
        model = self.model

        # 默认控制界
        u_min = np.array([-model.max_accel, -model.max_steer])
        u_max = np.array([model.max_accel, model.max_steer])
        if self.constraints is not None:
            if self.constraints.u_min is not None:
                u_min = self.constraints.u_min
            if self.constraints.u_max is not None:
                u_max = self.constraints.u_max

        # 状态约束 (软约束)
        x_min = x_max = None
        if self.constraints is not None:
            x_min = self.constraints.x_min
            x_max = self.constraints.x_max

        # Warm-start: 移位上一时刻最优解
        if u_prev is not None and len(u_prev.shape) == 2 and u_prev.shape == (N, nu):
            u_warm = np.zeros((N, nu))
            u_warm[:-1] = u_prev[1:]
            u_warm[-1] = u_prev[-1]
            u0 = u_warm.flatten()
        elif u_prev is not None and len(u_prev.shape) == 1 and len(u_prev) == nu:
            u0 = np.tile(u_prev, N)
        else:
            u0 = np.zeros(N * nu)

        bounds = [(u_min[j % nu], u_max[j % nu]) for j in range(N * nu)]

        def cost(u_flat):
            U = u_flat.reshape(N, nu)
            z = z0.copy()
            total = 0.0
            for k in range(N):
                u_k = U[k]
                e = z - z_ref[k]
                total += e @ self.Q @ e + u_k @ self.R @ u_k
                if x_min is not None:
                    viol = np.maximum(0, x_min - z)
                    total += self.penalty_weight * np.sum(viol ** 2)
                if x_max is not None:
                    viol = np.maximum(0, z - x_max)
                    total += self.penalty_weight * np.sum(viol ** 2)
                z = model.step(z, u_k)
            e_N = z - z_ref[-1]
            total += e_N @ self.F @ e_N
            return total

        res = minimize(cost, u0, method='SLSQP', bounds=bounds,
                       options={'maxiter': 80, 'ftol': 1e-4, 'disp': False})
        return res.x.reshape(N, nu)
