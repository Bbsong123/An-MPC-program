"""
paths.py — 参考路径库 (精简版: 1 基础 + 2 组合)
═══════════════════════════════════════════════════════

路径:
  1. figure8    — 8 字绕圈 (基础路径)
  2. combined_s — 连续转弯 (Continuous Steering)
  3. combined_b — 直道急弯 (Straight-Brake-Turn)
"""

import numpy as np

PATH_REGISTRY: dict[str, dict] = {}


def _register(name: str, label: str, complexity: int):
    def deco(fn):
        PATH_REGISTRY[name] = {"fn": fn, "label": label, "complexity": complexity}
        return fn
    return deco


def _smooth_derivatives(x, y, dt, window=5):
    N = len(x)
    if N < 3:
        return np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
    vx = np.zeros(N); vy = np.zeros(N)
    vx[1:-1] = (x[2:] - x[:-2]) / (2 * dt)
    vy[1:-1] = (y[2:] - y[:-2]) / (2 * dt)
    vx[0] = (x[1] - x[0]) / dt; vy[0] = (y[1] - y[0]) / dt
    vx[-1] = (x[-1] - x[-2]) / dt; vy[-1] = (y[-1] - y[-2]) / dt
    if window > 1 and N > window:
        k = np.ones(window) / window
        vx = np.convolve(vx, k, mode='same')
        vy = np.convolve(vy, k, mode='same')
    v = np.sqrt(vx**2 + vy**2)
    psi = np.arctan2(vy, vx)
    return vx, vy, psi, v


# ═══════════════════════════════════════════════
#  1. 8 字绕圈 (基础路径)
# ═══════════════════════════════════════════════

@_register("figure8", "8字绕圈 Figure-8", 1)
def figure8_path(t: np.ndarray, params: dict | None = None) -> dict:
    """Lissajous 8 字: x = A·sin(ωt), y = A·sin(2ωt)"""
    p = params or {}
    A = p.get("A", 12.0)
    omega = p.get("omega", 0.5)
    x = A * np.sin(omega * t)
    y = A * np.sin(2 * omega * t)
    vx = A * omega * np.cos(omega * t)
    vy = 2 * A * omega * np.cos(2 * omega * t)
    v = np.sqrt(vx**2 + vy**2)
    psi = np.arctan2(vy, vx)
    return dict(t=t.copy(), x=x, y=y, vx=vx, vy=vy, psi=psi, v=v)


# ═══════════════════════════════════════════════
#  2. 组合 A: 连续转弯 (Continuous Steering)
#    侧重频繁的方向变化, 测试转向响应
#    5 段: 缓正弦 → S弯右 → S弯左 → 8字 → 蛇形
# ═══════════════════════════════════════════════

def _sinusoid_seg(tt, A, omega, vx0):
    x = vx0 * tt
    y = A * np.sin(omega * tt)
    vx = np.full_like(tt, vx0)
    vy = A * omega * np.cos(omega * tt)
    v = np.sqrt(vx**2 + vy**2)
    psi = np.arctan2(vy, vx)
    return x, y, vx, vy, psi, v


@_register("combined_s", "连续转弯 Steering", 2)
def combined_s_path(t: np.ndarray, params: dict | None = None) -> dict:
    """连续转弯路径 — 测试模型的方向切换能力"""
    N = len(t)
    dt = t[1] - t[0] if N > 1 else 0.1

    # 5 段比例
    ratios = [0.15, 0.20, 0.20, 0.25, 0.20]
    sizes = [max(1, int(r * N)) for r in ratios]
    sizes[-1] += N - sum(sizes)

    x_all = np.zeros(N)
    y_all = np.zeros(N)
    vx_all = np.zeros(N)
    vy_all = np.zeros(N)
    psi_all = np.zeros(N)
    v_all = np.zeros(N)

    idx = 0
    ox, oy = 0.0, 0.0

    # 段1: 直线起步
    n1 = sizes[0]; tt = np.arange(n1) * dt; v0 = 6.0
    x_all[:n1] = v0 * tt + ox; y_all[:n1] = oy
    vx_all[:n1] = v0; vy_all[:n1] = 0; psi_all[:n1] = 0; v_all[:n1] = v0
    ox = x_all[n1-1]; oy = y_all[n1-1]
    idx = n1

    # 段2-5: 连续方向变化
    segs = [
        lambda tt: _sinusoid_seg(tt, A=8.0, omega=0.8, vx0=6.0),   # 正弦右左
        lambda tt: _sinusoid_seg(tt, A=-7.0, omega=1.0, vx0=5.5),  # 反向正弦
        _make_figure8_seg(A=8.0, omega=0.7),                         # 8字
        lambda tt: _sinusoid_seg(tt, A=6.0, omega=1.2, vx0=5.0),   # 快速蛇形
    ]

    for n_seg, seg_fn in zip(sizes[1:], segs):
        tt = np.arange(n_seg) * dt
        sx, sy, svx, svy, spsi, sv = seg_fn(tt)
        x_all[idx:idx+n_seg] = sx - sx[0] + ox
        y_all[idx:idx+n_seg] = sy - sy[0] + oy
        vx_all[idx:idx+n_seg] = svx
        vy_all[idx:idx+n_seg] = svy
        psi_all[idx:idx+n_seg] = spsi
        v_all[idx:idx+n_seg] = sv
        ox = x_all[idx+n_seg-1]
        oy = y_all[idx+n_seg-1]
        idx += n_seg

    return dict(t=t.copy(), x=x_all, y=y_all,
                vx=vx_all, vy=vy_all, psi=psi_all, v=v_all)


def _make_figure8_seg(A=8.0, omega=0.7):
    def fn(tt):
        x = A * np.sin(omega * tt)
        y = A * np.sin(2 * omega * tt)
        vx = A * omega * np.cos(omega * tt)
        vy = 2 * A * omega * np.cos(2 * omega * tt)
        v = np.sqrt(vx**2 + vy**2)
        psi = np.arctan2(vy, vx)
        return x, y, vx, vy, psi, v
    return fn


# ═══════════════════════════════════════════════
#  3. 组合 B: 直道急弯 (Straight-Brake-Turn)
#    侧重加速/减速 + 大角度转弯, 测试速度控制
#    5 段: 加速直道 → 直角右弯 → 减速直道 → 直角左弯 → 8字收尾
# ═══════════════════════════════════════════════

def _right_angle_turn_seg(tt, v0, radius, direction=1):
    """生成一段圆弧转弯 (direction: +1=右转, -1=左转)"""
    N = len(tt)
    dt = tt[1] - tt[0] if N > 1 else 0.1
    T = tt[-1] - tt[0]

    # 三段: 直行 → 圆弧 → 出弯直行
    n1 = max(1, int(N * 0.35))
    n2 = max(1, int(N * 0.30))
    n3 = N - n1 - n2

    x = np.zeros(N); y = np.zeros(N)
    vx = np.zeros(N); vy = np.zeros(N)
    psi = np.zeros(N); v = np.full(N, v0)

    # 直行 1
    for i in range(n1):
        x[i] = v0 * tt[i]; y[i] = 0
        vx[i] = v0; vy[i] = 0; psi[i] = 0

    # 圆弧转弯
    x1 = x[n1-1]
    t0_turn = tt[n1]
    t1_turn = tt[n1+n2-1]
    dur = max(t1_turn - t0_turn, 0.01)
    cx = x1
    cy = -radius * direction

    for i in range(n2):
        idx = n1 + i
        frac = (tt[idx] - t0_turn) / dur
        theta = -direction * np.pi / 2 * frac
        x[idx] = cx + radius * np.cos(theta)
        y[idx] = cy + radius * np.sin(theta)
        vx[idx] = v0 * np.cos(theta)
        vy[idx] = -direction * v0 * np.sin(theta)
        psi[idx] = theta

    # 出弯直行
    x2 = x[n1+n2-1]; y2 = y[n1+n2-1]
    theta_end = -direction * np.pi / 2
    for i in range(n3):
        idx = n1 + n2 + i
        dtl = tt[idx] - tt[n1+n2-1]
        x[idx] = x2 + v0 * np.cos(theta_end) * dtl
        y[idx] = y2 - v0 * np.sin(theta_end) * dtl
        vx[idx] = v0 * np.cos(theta_end)
        vy[idx] = -v0 * np.sin(theta_end)
        psi[idx] = theta_end

    return x, y, vx, vy, psi, v


@_register("combined_b", "直道急弯 Speed-Turn", 2)
def combined_b_path(t: np.ndarray, params: dict | None = None) -> dict:
    """直道急弯路径 — 测试加速/制动 + 大角度转向"""
    N = len(t)
    dt = t[1] - t[0] if N > 1 else 0.1

    ratios = [0.18, 0.22, 0.18, 0.22, 0.20]
    sizes = [max(1, int(r * N)) for r in ratios]
    sizes[-1] += N - sum(sizes)

    x_all = np.zeros(N)
    y_all = np.zeros(N)
    vx_all = np.zeros(N)
    vy_all = np.zeros(N)
    psi_all = np.zeros(N)
    v_all = np.zeros(N)

    idx = 0; ox, oy = 0.0, 0.0

    segs = [
        # 段1: 加速直道 (速度递增)
        (sizes[0], lambda tt: _accelerate_straight(tt, v_start=3.0, v_end=10.0)),
        # 段2: 直角右弯 (大半径)
        (sizes[1], lambda tt: _right_angle_turn_seg(tt, v0=8.0, radius=12.0, direction=1)),
        # 段3: 减速直道
        (sizes[2], lambda tt: _accelerate_straight(tt, v_start=8.0, v_end=4.0)),
        # 段4: 直角左弯
        (sizes[3], lambda tt: _right_angle_turn_seg(tt, v0=5.0, radius=8.0, direction=-1)),
        # 段5: 8字收尾
        (sizes[4], _make_figure8_seg(A=6.0, omega=0.8)),
    ]

    for n_seg, seg_fn in segs:
        tt = np.arange(n_seg) * dt
        sx, sy, svx, svy, spsi, sv = seg_fn(tt)
        x_all[idx:idx+n_seg] = sx - sx[0] + ox
        y_all[idx:idx+n_seg] = sy - sy[0] + oy
        vx_all[idx:idx+n_seg] = svx
        vy_all[idx:idx+n_seg] = svy
        psi_all[idx:idx+n_seg] = spsi
        v_all[idx:idx+n_seg] = sv
        ox = x_all[idx+n_seg-1]
        oy = y_all[idx+n_seg-1]
        idx += n_seg

    return dict(t=t.copy(), x=x_all, y=y_all,
                vx=vx_all, vy=vy_all, psi=psi_all, v=v_all)


def _accelerate_straight(tt, v_start=3.0, v_end=10.0):
    """加速/减速直线: v 从 v_start 线性变到 v_end"""
    N = len(tt)
    T = tt[-1] - tt[0] if N > 1 else 1.0
    a = (v_end - v_start) / max(T, 0.01)
    x = v_start * tt + 0.5 * a * tt**2
    y = np.zeros(N)
    vx = v_start + a * tt
    vy = np.zeros(N)
    v = np.abs(vx)
    psi = np.zeros(N)
    return x, y, vx, vy, psi, v


# ═══════════════════════════════════════════════
#  统一入口
# ═══════════════════════════════════════════════

def generate_path(name: str, T: float = 10.0, dt: float = 0.1,
                  params: dict | None = None) -> dict:
    if name not in PATH_REGISTRY:
        raise ValueError(f"Unknown path: {name}. Available: {list(PATH_REGISTRY)}")
    t = np.arange(0, T, dt)
    return PATH_REGISTRY[name]["fn"](t, params)


def list_paths() -> list[dict]:
    return [{"name": k, "label": v["label"], "complexity": v["complexity"]}
            for k, v in PATH_REGISTRY.items()]
