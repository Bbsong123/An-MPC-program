"""
models.py  —  动力学模型定义
══════════════════════════════════════════════════

提供两种车辆/质点动力学模型:

1. LinearSecondOrderModel (线性二阶模型)
   - 状态: [x, y, vx, vy]  (位置 + 速度)
   - 控制: [ax, ay]         (加速度)
   - 离散化: x_{k+1} = A·x_k + B·u_k
   - A, B 为用户给定的固定矩阵

2. KinematicBicycleModel (运动学自行车模型)
   - 状态: [x, y, ψ, v]     (位置 + 航向角 + 速率)
   - 控制: [a, δ]           (加速度 + 前轮转角)
   - 连续动力学 → RK4 离散化
   - 关键参数: 轴距 L (wheelbase)

约束系统:
   ModelConstraints 封装控制量上下界 (u_min, u_max)
   和状态量上下界 (x_min, x_max), 用于 MPC 约束求解.
"""

import numpy as np
from dataclasses import dataclass


# ╔══════════════════════════════════════════════════════════════╗
# ║                     约束数据结构                             ║
# ╚══════════════════════════════════════════════════════════════╝

@dataclass
class ModelConstraints:
    """
    控制量 & 状态量约束.

    u_min / u_max: 控制输入上下界  (nu 维向量)
    x_min / x_max: 状态上下界      (nx 维向量)
    不约束的维度设为 ±inf.
    """
    u_min: np.ndarray
    u_max: np.ndarray
    x_min: np.ndarray
    x_max: np.ndarray

    @staticmethod
    def no_constraints(nu: int, nx: int) -> "ModelConstraints":
        """创建无约束实例 (所有界为 ±∞)"""
        return ModelConstraints(
            u_min=np.full(nu, -np.inf),
            u_max=np.full(nu, +np.inf),
            x_min=np.full(nx, -np.inf),
            x_max=np.full(nx, +np.inf),
        )


# ╔══════════════════════════════════════════════════════════════╗
# ║              线性二阶模型 (Double Integrator)                ║
# ╚══════════════════════════════════════════════════════════════╝

class LinearSecondOrderModel:
    """
    二阶线性速度-加速度模型.

    连续意义:
        ẋ = vx,  ẏ = vy
        v̇x = ax,  v̇y = ay

    给定离散化矩阵 A (4×4) 和 B (4×2):
        x_{k+1} = A·x_k + B·u_k

    A = [[1, 0, dt, 0],
         [0, 1, 0, dt],
         [0, 0, 1,  0],
         [0, 0, 0,  1]]

    B = [[0,   0],
         [0,   0],
         [0.5, 0],
         [0, 1.2]]
    """

    def __init__(self, dt: float = 0.1):
        """
        Args:
            dt: 离散时间步长 (s)
        """
        self.dt = dt
        self.nx = 4   # 状态维度: [x, y, vx, vy]
        self.nu = 2   # 控制维度: [ax, ay]

        # ── 给定的状态转移矩阵 ──
        self.A = np.array([
            [1, 0, self.dt, 0],
            [0, 1, 0, self.dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ])

        # ── 给定的控制矩阵 ──
        self.B = np.array([
            [0, 0],
            [0, 0],
            [0.5, 0],
            [0, 1.2],
        ])

        # ── 默认约束 (位置无界, 速度 ±20 m/s, 加速度 ±5 m/s²) ──
        self.default_constraints = ModelConstraints(
            u_min=np.array([-5.0, -5.0]),
            u_max=np.array([+5.0, +5.0]),
            x_min=np.array([-np.inf, -np.inf, -20.0, -20.0]),
            x_max=np.array([+np.inf, +np.inf, +20.0, +20.0]),
        )

    def step(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """
        单步状态推进:  x_next = A·x + B·u

        Args:
            x: 当前状态 (4,)
            u: 控制输入 (2,)
        Returns:
            下一时刻状态 (4,)
        """
        return self.A @ x + self.B @ u

    def simulate(self, x0: np.ndarray, u_seq: np.ndarray) -> np.ndarray:
        """
        开环仿真 N 步, 返回完整轨迹.

        Args:
            x0:    初始状态 (4,)
            u_seq: 控制序列 (N, 2)
        Returns:
            状态轨迹 (N+1, 4), 第 0 行为 x0
        """
        N = len(u_seq)
        traj = np.zeros((N + 1, self.nx))
        traj[0] = x0
        for k in range(N):
            traj[k + 1] = self.step(traj[k], u_seq[k])
        return traj

    def get_linear_dynamics(self) -> tuple[np.ndarray, np.ndarray]:
        """返回 (A, B) 用于线性 MPC QP 构建"""
        return self.A.copy(), self.B.copy()

    @property
    def state_labels(self) -> list[str]:
        """状态量中文标签"""
        return ["x (m)", "y (m)", "vx (m/s)", "vy (m/s)"]

    @property
    def control_labels(self) -> list[str]:
        """控制量中文标签"""
        return ["ax (m/s²)", "ay (m/s²)"]


# ╔══════════════════════════════════════════════════════════════╗
# ║                 运动学自行车模型                             ║
# ╚══════════════════════════════════════════════════════════════╝

class KinematicBicycleModel:
    """
    运动学自行车模型 (Kinematic Bicycle Model).

    连续动力学:
        ẋ   = v · cos(ψ)
        ẏ   = v · sin(ψ)
        ψ̇   = v · tan(δ) / L
        v̇   = a

    其中 L 为轴距 (wheelbase).

    离散化方法: 四阶 Runge-Kutta (RK4), 精度高于欧拉法.

    控制限界 (硬约束):
        |a|     ≤ max_accel  (默认 3 m/s²)
        |δ|     ≤ max_steer  (默认 45° = 0.785 rad)
    """

    def __init__(self, dt: float = 0.1, wheelbase: float = 2.5):
        """
        Args:
            dt:       离散时间步长 (s)
            wheelbase: 轴距 L (m), 典型轿车约 2.5-3.0m
        """
        self.dt = dt
        self.L = wheelbase
        self.nx = 4   # 状态: [x, y, ψ, v]
        self.nu = 2   # 控制: [a, δ]

        # ── 物理限界 ──
        self.max_steer = np.deg2rad(45)   # 45° → rad
        self.max_accel = 3.0               # m/s²

        # ── 默认约束 ──
        self.default_constraints = ModelConstraints(
            u_min=np.array([-self.max_accel, -self.max_steer]),
            u_max=np.array([+self.max_accel, +self.max_steer]),
            x_min=np.array([-np.inf, -np.inf, -np.pi, -5.0]),
            x_max=np.array([+np.inf, +np.inf, +np.pi, +30.0]),
        )

    def _rhs(self, z: np.ndarray, u: np.ndarray) -> np.ndarray:
        """
        连续动力学右端函数 f(z, u).

        Args:
            z: 状态 [x, y, ψ, v]
            u: 控制 [a, δ]
        Returns:
            dz/dt = [ẋ, ẏ, ψ̇, v̇]
        """
        x, y, psi, v = z
        a, delta = u

        # 限幅到物理可行范围
        a = np.clip(a, -self.max_accel, self.max_accel)
        delta = np.clip(delta, -self.max_steer, self.max_steer)

        return np.array([
            v * np.cos(psi),          # ẋ
            v * np.sin(psi),          # ẏ
            v * np.tan(delta) / self.L,  # ψ̇
            a,                         # v̇
        ])

    def step(self, z: np.ndarray, u: np.ndarray) -> np.ndarray:
        """
        RK4 单步推进.

        Args:
            z: 当前状态 (4,)
            u: 控制输入 (2,)
        Returns:
            下一时刻状态 (4,)
        """
        dt = self.dt
        k1 = self._rhs(z, u)
        k2 = self._rhs(z + 0.5 * dt * k1, u)
        k3 = self._rhs(z + 0.5 * dt * k2, u)
        k4 = self._rhs(z +       dt * k3, u)
        return z + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

    def simulate(self, z0: np.ndarray, u_seq: np.ndarray) -> np.ndarray:
        """
        开环仿真 N 步.

        Args:
            z0:    初始状态 (4,)
            u_seq: 控制序列 (N, 2)
        Returns:
            状态轨迹 (N+1, 4)
        """
        N = len(u_seq)
        traj = np.zeros((N + 1, self.nx))
        traj[0] = z0
        for k in range(N):
            traj[k + 1] = self.step(traj[k], u_seq[k])
        return traj

    @property
    def state_labels(self) -> list[str]:
        """状态量中文标签"""
        return ["x (m)", "y (m)", "ψ (rad)", "v (m/s)"]

    @property
    def control_labels(self) -> list[str]:
        """控制量中文标签"""
        return ["a (m/s²)", "δ (rad)"]
