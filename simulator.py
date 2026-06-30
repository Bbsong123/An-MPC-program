"""
simulator.py — MPC 仿真主循环

调用 solver.MpcSolver 求解, 推进模型, 收集结果.
无 try/except, 假设环境依赖完整.
"""

import time
from typing import Callable, Optional
import numpy as np

from models import LinearSecondOrderModel, KinematicBicycleModel, ModelConstraints
from paths import generate_path
from solver import MpcSolver


class StepResult:
    """单步 MPC 结果"""
    def __init__(self, t: float, x: np.ndarray, u: np.ndarray,
                 x_ref: np.ndarray, solve_ms: float,
                 U_pred: np.ndarray):
        self.t = t
        self.x = x
        self.u = u
        self.x_ref = x_ref
        self.solve_ms = solve_ms
        self.U_pred = U_pred


class SimulationResult:
    """完整仿真结果"""
    def __init__(self):
        self.steps: list[StepResult] = []
        self.path_info: dict = {}
        self.config: dict = {}
        self.solve_times_ms: list[float] = []

    @property
    def t_history(self) -> np.ndarray:
        return np.array([s.t for s in self.steps])

    @property
    def x_history(self) -> np.ndarray:
        return np.array([s.x for s in self.steps])

    @property
    def u_history(self) -> np.ndarray:
        return np.array([s.u for s in self.steps])

    @property
    def x_ref_history(self) -> np.ndarray:
        return np.array([s.x_ref for s in self.steps])


def run_simulation(
    model_type: str,
    path_name: str,
    T: float = 10.0,
    dt: float = 0.1,
    N_horizon: int = 20,
    Q_diag: list[float] | None = None,
    R_diag: list[float] | None = None,
    F_diag: list[float] | None = None,
    wheelbase: float = 2.5,
    use_constraints: bool = False,
    custom_u_min: list[float] | None = None,
    custom_u_max: list[float] | None = None,
    custom_x_min: list[float] | None = None,
    custom_x_max: list[float] | None = None,
    penalty_weight: float = 100.0,
    path_params: dict | None = None,
    progress_callback: Optional[Callable[[float], None]] = None,
) -> SimulationResult:
    """运行一次完整 MPC 闭环仿真"""

    if Q_diag is None:
        Q_diag = [10.0, 10.0, 1.0, 1.0]
    if R_diag is None:
        R_diag = [0.1, 0.1]
    if F_diag is None:
        F_diag = Q_diag.copy()

    result = SimulationResult()
    result.config = dict(
        model_type=model_type, path_name=path_name,
        T=T, dt=dt, N_horizon=N_horizon,
        Q_diag=Q_diag, R_diag=R_diag, F_diag=F_diag,
        wheelbase=wheelbase, use_constraints=use_constraints,
    )

    # 初始化模型
    if model_type == "linear":
        model = LinearSecondOrderModel(dt)
    else:
        model = KinematicBicycleModel(dt, wheelbase)

    nx, nu = model.nx, model.nu

    # 约束
    constraints = None
    if use_constraints:
        u_min = np.array(custom_u_min, dtype=float) if custom_u_min else np.full(nu, -np.inf)
        u_max = np.array(custom_u_max, dtype=float) if custom_u_max else np.full(nu, +np.inf)
        x_min = np.array(custom_x_min, dtype=float) if custom_x_min else np.full(nx, -np.inf)
        x_max = np.array(custom_x_max, dtype=float) if custom_x_max else np.full(nx, +np.inf)
        constraints = ModelConstraints(u_min, u_max, x_min, x_max)

    # 路径
    pad = N_horizon * dt * 2
    path_data = generate_path(path_name, T + pad, dt, path_params)
    result.path_info = path_data

    # 参考状态数组
    if model_type == "linear":
        x_ref_full = np.column_stack([
            path_data["x"], path_data["y"],
            path_data["vx"], path_data["vy"],
        ])
    else:
        x_ref_full = np.column_stack([
            path_data["x"], path_data["y"],
            path_data["psi"], path_data["v"],
        ])

    # 初始状态
    x_current = x_ref_full[0].copy()
    if model_type == "bicycle" and x_current[3] < 0.1:
        x_current[3] = 1.0
    u_prev = np.zeros(nu)

    # 创建求解器 (一次构建, 复用)
    solver = MpcSolver(model, model_type, N_horizon, Q_diag, R_diag, F_diag,
                       constraints, penalty_weight)

    N_sim = int(T / dt)

    for step in range(N_sim):
        t_now = step * dt

        # 提取参考窗口
        istart, iend = step, step + N_horizon
        x_ref_horizon = np.zeros((N_horizon, nx))
        n_avail = min(iend, len(x_ref_full)) - istart
        if n_avail > 0:
            x_ref_horizon[:n_avail] = x_ref_full[istart:istart + n_avail]
        for k in range(n_avail, N_horizon):
            x_ref_horizon[k] = x_ref_full[-1]

        # 求解
        t0 = time.perf_counter()
        U_opt = solver.solve(x_current, x_ref_horizon, u_prev)
        t1 = time.perf_counter()
        solve_ms = (t1 - t0) * 1000

        # 取第一步控制 → 推进状态
        u_applied = U_opt[0].copy()
        x_next = model.step(x_current, u_applied)
        if constraints is not None:
            x_next = np.clip(x_next, constraints.x_min, constraints.x_max)

        sr = StepResult(
            t=t_now, x=x_next, u=u_applied,
            x_ref=x_ref_full[min(step, len(x_ref_full) - 1)].copy(),
            solve_ms=solve_ms, U_pred=U_opt,
        )
        result.steps.append(sr)
        result.solve_times_ms.append(solve_ms)
        x_current = x_next
        u_prev = U_opt  # 完整预测序列, 供下一帧 warm-start

        if progress_callback:
            progress_callback((step + 1) / N_sim * 100)

    # 最终状态
    result.steps.append(StepResult(
        t=N_sim * dt, x=x_current, u=np.zeros(nu),
        x_ref=x_ref_full[min(N_sim, len(x_ref_full) - 1)].copy(),
        solve_ms=0.0, U_pred=np.zeros((0, nu)),
    ))

    return result
