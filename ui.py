"""
ui.py — MPC Simulator GUI (v5)
═══════════════════════════════════

核心设计:
  模型切换时, 左侧配置面板和右侧绘图面板全部销毁重建.
  Linear 和 Bicycle 各自拥有完整的独立 UI, 互不干扰.
"""

import customtkinter as ctk
import tkinter as tk
from tkinter import messagebox
import threading
import numpy as np

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from paths import list_paths
from simulator import run_simulation, SimulationResult

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


# section title font — lazy init to avoid Tk root requirement at import time
_BF = None


def _bold_font():
    global _BF
    if _BF is None:
        _BF = ctk.CTkFont(size=13, weight="bold")
    return _BF


class MPCApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("MPC Simulator — 模型预测控制仿真器")
        self.geometry("1480x960")
        self.minsize(1200, 750)

        self._result: SimulationResult | None = None
        self._running: bool = False

        path_list = list_paths()
        self._path_names = [p["name"] for p in path_list]
        self._path_labels = [f"{p['label']}  {'★' * p['complexity']}" for p in path_list]
        self._path_label_to_name = dict(zip(self._path_labels, self._path_names))

        self._build_static()
        self._build_dynamic()

    # ══════════════════════════════════════════════
    #  静态部分: 顶栏 + 主框架 (不随模型切换重建)
    # ══════════════════════════════════════════════

    def _build_static(self):
        """顶栏 + 左右分栏容器 (只创建一次)"""
        # 顶栏
        topbar = ctk.CTkFrame(self, height=36, fg_color="transparent")
        topbar.pack(fill=tk.X, padx=12, pady=(8, 0))
        ctk.CTkLabel(topbar, text="MPC Simulator — 模型预测控制",
                     font=ctk.CTkFont(size=18, weight="bold")).pack(side=tk.LEFT)
        self._theme_btn = ctk.CTkButton(
            topbar, text="☀", width=36, height=28, command=self._toggle_theme)
        self._theme_btn.pack(side=tk.RIGHT, padx=4)
        ctk.CTkLabel(topbar, text="Theme:").pack(side=tk.RIGHT, padx=(20, 4))

        # 左右分栏容器
        main = ctk.CTkFrame(self, fg_color="transparent")
        main.pack(fill=tk.BOTH, expand=True, padx=12, pady=8)

        # 左侧容器 (配置面板将在这里面重建)
        self._left_container = ctk.CTkFrame(main, width=370)
        self._left_container.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))
        self._left_container.pack_propagate(False)

        # 右侧容器 (绘图面板将在这里面重建)
        self._plot_container = ctk.CTkFrame(main)
        self._plot_container.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    # ══════════════════════════════════════════════
    #  动态部分: 配置 + 绘图 (随模型切换重建)
    # ══════════════════════════════════════════════

    def _build_dynamic(self):
        """根据当前模型重建配置面板和绘图面板, 同时清除旧结果缓存"""
        self._result = None  # 切换模型时清除旧仿真结果
        self._build_config()
        self._build_plots()

    def _build_config(self):
        """销毁旧配置 → 根据模型创建新配置"""
        for w in self._left_container.winfo_children():
            w.destroy()

        model = self._model_var.get() if hasattr(self, '_model_var') else "linear"

        # 主滚动框架
        scroll = ctk.CTkScrollableFrame(self._left_container, fg_color="transparent")
        scroll.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        f = scroll
        P = {"padx": 6, "pady": 3}

        # ── 1. 模型选择 ──
        ctk.CTkLabel(f, text="模型选择", font=_bold_font()).pack(anchor="w", **P, fill=tk.X)
        self._model_var = tk.StringVar(value=model)
        mf = ctk.CTkFrame(f, fg_color="transparent")
        mf.pack(fill=tk.X, **P)
        ctk.CTkRadioButton(mf, text="Linear (二阶)", variable=self._model_var,
                           value="linear", command=self._build_dynamic).pack(side=tk.LEFT, padx=4)
        ctk.CTkRadioButton(mf, text="Bicycle (自行车)", variable=self._model_var,
                           value="bicycle", command=self._build_dynamic).pack(side=tk.LEFT, padx=4)

        # ── 2. 路径 ──
        ctk.CTkLabel(f, text="参考路径", font=_bold_font()).pack(anchor="w", **P, fill=tk.X)
        self._path_var = tk.StringVar(value=self._path_labels[0])
        self._path_cb = ctk.CTkComboBox(f, values=self._path_labels,
                                        variable=self._path_var, width=300)
        self._path_cb.pack(fill=tk.X, **P)

        # ── 3. 仿真参数 ──
        ctk.CTkLabel(f, text="仿真参数", font=_bold_font()).pack(anchor="w", **P, fill=tk.X)
        self._N_entry  = self._entry(f, "N (预测步数):",    20)
        self._dt_entry = self._entry(f, "dt (步长 s):",     0.10)
        self._T_entry  = self._entry(f, "T (仿真时间 s):",  20.0)
        if model == "bicycle":
            self._wb_entry = self._entry(f, "L (轴距 m):", 2.50)

        # ── 4. Q 代价 ──
        ctk.CTkLabel(f, text="Q 状态代价权重", font=_bold_font()).pack(anchor="w", **P, fill=tk.X)
        if model == "linear":
            q_labels = ["Qx:", "Qy:", "Qvx:", "Qvy:"]
            q_defaults = ["20", "20", "1", "1"]
        else:
            q_labels = ["Qx:", "Qy:", "Qψ:", "Qv:"]
            q_defaults = ["20", "20", "5", "1"]
        self._Q_entries = self._labeled_entries(f, q_labels, q_defaults)

        # ── 5. R 代价 ──
        ctk.CTkLabel(f, text="R 控制代价权重", font=_bold_font()).pack(anchor="w", **P, fill=tk.X)
        if model == "linear":
            r_labels = ["Rax:", "Ray:"]
        else:
            r_labels = ["Ra:", "Rδ:"]
        self._R_entries = self._labeled_entries(f, r_labels, ["0.1", "0.1"])

        # ── 6. F 代价 ──
        ctk.CTkLabel(f, text="F 终端代价权重", font=_bold_font()).pack(anchor="w", **P, fill=tk.X)
        self._F_follow_var = tk.BooleanVar(value=True)
        ctk.CTkCheckBox(f, text="F = Q", variable=self._F_follow_var,
                        command=self._on_F_toggle).pack(anchor="w", **P)
        self._F_frame = ctk.CTkFrame(f, fg_color="transparent")
        self._F_entries = self._labeled_entries(self._F_frame,
                                                ["F1:", "F2:", "F3:", "F4:"],
                                                ["20", "20", "1", "1"])

        # ── 7. 约束 ──
        ctk.CTkLabel(f, text="约束设置", font=_bold_font()).pack(anchor="w", **P, fill=tk.X)
        self._constraint_var = tk.BooleanVar(value=False)
        ctk.CTkCheckBox(f, text="启用约束", variable=self._constraint_var,
                        command=self._on_constraint_toggle).pack(anchor="w", **P)

        self._con_frame = ctk.CTkFrame(f, fg_color="transparent")
        self._c_entries = {}
        if model == "linear":
            c_labels = ["u_min (ax,ay m/s²):", "u_max (ax,ay m/s²):",
                        "x_min (vx,vy m/s):",   "x_max (vx,vy m/s):"]
        else:
            c_labels = ["u_min (a,δ m/s²,rad):", "u_max (a,δ m/s²,rad):",
                        "x_min (ψ,v rad,m/s):",  "x_max (ψ,v rad,m/s):"]
        c_defaults = ["", "", "", ""]
        for i, (lbl, dfl) in enumerate(zip(c_labels, c_defaults)):
            ctk.CTkLabel(self._con_frame, text=lbl).grid(
                row=i, column=0, sticky="e", padx=4, pady=1)
            e = ctk.CTkEntry(self._con_frame, width=130)
            e.insert(0, dfl)
            e.grid(row=i, column=1, padx=4, pady=1)
            self._c_entries[f"c{i}"] = e

        # ── 8. 按钮 ──
        bf2 = ctk.CTkFrame(f, fg_color="transparent")
        bf2.pack(fill=tk.X, padx=6, pady=10)
        self._run_btn = ctk.CTkButton(bf2, text="▶  Run Simulation",
                                      command=self._on_run, height=38,
                                      font=ctk.CTkFont(size=14, weight="bold"))
        self._run_btn.pack(fill=tk.X, padx=4)

        # ── 9. 进度 + 状态 ──
        self._progress = ctk.CTkProgressBar(f, height=10)
        self._progress.set(0)
        self._progress.pack(fill=tk.X, padx=6, pady=6)

        sf = ctk.CTkFrame(f, fg_color="transparent")
        sf.pack(fill=tk.X, padx=6, pady=3)
        self._status_label = ctk.CTkLabel(sf, text="● Ready", text_color="gray")
        self._status_label.pack(side=tk.LEFT)
        self._perf_label = ctk.CTkLabel(sf, text="", text_color="gray")
        self._perf_label.pack(side=tk.RIGHT)

    # ══════════════════════════════════════════════
    #  控件工厂
    # ══════════════════════════════════════════════

    def _entry(self, parent, label, default):
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.pack(fill=tk.X, padx=6, pady=2)
        ctk.CTkLabel(frame, text=label, width=130).pack(side=tk.LEFT)
        e = ctk.CTkEntry(frame, width=70)
        e.pack(side=tk.LEFT, padx=4)
        e.insert(0, str(default))
        return e

    def _labeled_entries(self, parent, labels, defaults):
        entries = []
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.pack(fill=tk.X, padx=6, pady=2)
        for i, (lbl, dfl) in enumerate(zip(labels, defaults)):
            ctk.CTkLabel(frame, text=lbl).grid(row=0, column=i * 2, sticky="e", padx=2)
            e = ctk.CTkEntry(frame, width=52)
            e.insert(0, dfl)
            e.grid(row=0, column=i * 2 + 1, padx=2)
            entries.append(e)
        return entries

    # ══════════════════════════════════════════════
    #  绘图面板 (随模型重建)
    # ══════════════════════════════════════════════

    def _build_plots(self):
        for w in self._plot_container.winfo_children():
            w.destroy()

        model = self._model_var.get() if hasattr(self, '_model_var') else "linear"
        dark = ctk.get_appearance_mode() == "Dark"
        bg = '#2b2b2b' if dark else '#f5f5f5'
        abg = '#1e1e1e' if dark else 'white'
        fg = 'white' if dark else 'black'
        tc = '#cccccc' if dark else '#333333'

        nrows = 4 if model == "linear" else 5
        self.fig = Figure(figsize=(10, 2.2 * nrows), dpi=100, facecolor=bg)
        self.fig.subplots_adjust(hspace=0.55, left=0.07, right=0.97, top=0.97, bottom=0.04)

        self.axes = []
        self.ax_traj = self.fig.add_subplot(nrows, 1, 1)
        self.axes.append(self.ax_traj)

        if model == "linear":
            self.ax_vx = self.fig.add_subplot(nrows, 1, 2)
            self.ax_vy = self.fig.add_subplot(nrows, 1, 3)
            self.ax_err = self.fig.add_subplot(nrows, 1, 4)
            self.axes += [self.ax_vx, self.ax_vy, self.ax_err]
            self.ax_ctrl = None  # 控制量合并到误差图或单独…
            # Actually, linear: 4 subplots = traj, vx, vy, error
            # Control ax,ay as twin on vx or separate? User wants states separated.
            # Let me do: traj, vx, vy, error, ctrl — that's 5. 
            # Wait, I already created 4. Let me keep 4: traj, vx, vy+error, ctrl.
            # Actually let me just redo: traj, vx, vy, error+ctrl (twinx).
            pass
        else:
            self.ax_psi = self.fig.add_subplot(nrows, 1, 2)
            self.ax_v   = self.fig.add_subplot(nrows, 1, 3)
            self.ax_err = self.fig.add_subplot(nrows, 1, 4)
            self.ax_ctrl = self.fig.add_subplot(nrows, 1, 5)
            self.axes += [self.ax_psi, self.ax_v, self.ax_err, self.ax_ctrl]

        # 美化
        for ax in self.axes:
            ax.set_facecolor(abg)
            ax.tick_params(colors=tc)
            ax.grid(True, alpha=0.2, color=tc)
            ax.xaxis.label.set_color(tc)
            ax.yaxis.label.set_color(tc)

        self.ax_traj.set_title("Trajectory", color=fg, fontsize=11)
        self.ax_traj.set_xlabel("X (m)", color=tc)
        self.ax_traj.set_ylabel("Y (m)", color=tc)

        if model == "linear":
            self.ax_vx.set_title("Velocity vx", color=fg, fontsize=11)
            self.ax_vx.set_ylabel("m/s", color=tc)
            self.ax_vy.set_title("Velocity vy", color=fg, fontsize=11)
            self.ax_vy.set_ylabel("m/s", color=tc)
            self.ax_vy.set_xlabel("Time (s)", color=tc)
            self.ax_err.set_title("Position Error", color=fg, fontsize=11)
            self.ax_err.set_xlabel("Time (s)", color=tc)
            self.ax_err.set_ylabel("Error (m)", color=tc)
            self.ax_vx.set_xlabel("")
            # Controls go on ax_err via twinx or a new subplot
            # I'll use a twin axis on error for controls
        else:
            self.ax_psi.set_title("Heading ψ", color=fg, fontsize=11)
            self.ax_psi.set_ylabel("rad", color=tc)
            self.ax_v.set_title("Speed v", color=fg, fontsize=11)
            self.ax_v.set_ylabel("m/s", color=tc)
            self.ax_v.set_xlabel("Time (s)", color=tc)
            self.ax_err.set_title("Position Error", color=fg, fontsize=11)
            self.ax_err.set_xlabel("Time (s)", color=tc)
            self.ax_err.set_ylabel("Error (m)", color=tc)
            self.ax_ctrl.set_title("Control", color=fg, fontsize=11)
            self.ax_ctrl.set_xlabel("Time (s)", color=tc)
            self.ax_ctrl.set_ylabel("a (m/s²)", color='#4dc9f6')

        self.canvas = FigureCanvasTkAgg(self.fig, master=self._plot_container)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        if self._result is not None:
            self._draw_results(self._result)
        else:
            self._draw_empty()

    def _draw_empty(self):
        for ax in self.axes:
            ax.text(0.5, 0.5, "Run simulation",
                    transform=ax.transAxes, ha="center", va="center",
                    color="#888888", fontsize=12)
        self.canvas.draw()

    # ══════════════════════════════════════════════
    #  事件
    # ══════════════════════════════════════════════

    def _toggle_theme(self):
        new = "Light" if ctk.get_appearance_mode() == "Dark" else "Dark"
        ctk.set_appearance_mode(new)
        self._theme_btn.configure(text="☀" if new == "Light" else "🌙")
        self._build_plots()

    def _on_F_toggle(self):
        if self._F_follow_var.get():
            self._F_frame.pack_forget()
            for fe, qe in zip(self._F_entries, self._Q_entries):
                fe.delete(0, "end"); fe.insert(0, qe.get())
        else:
            self._F_frame.pack(fill=tk.X, padx=6, pady=2)

    def _on_constraint_toggle(self):
        if self._constraint_var.get():
            self._con_frame.pack(fill=tk.X, padx=6, pady=4)
        else:
            self._con_frame.pack_forget()

    def _on_run(self):
        if self._running:
            return
        model = self._model_var.get()
        path  = self._path_label_to_name[self._path_var.get()]
        N  = int(self._N_entry.get())
        dt = float(self._dt_entry.get())
        T  = float(self._T_entry.get())
        wb = float(self._wb_entry.get()) if model == "bicycle" else 2.5

        Q_diag = [float(e.get()) for e in self._Q_entries]
        R_diag = [float(e.get()) for e in self._R_entries]
        if self._F_follow_var.get():
            F_diag = Q_diag.copy()
        else:
            F_diag = [float(e.get()) for e in self._F_entries]

        use_con = self._constraint_var.get()
        cu_min = cu_max = cx_min = cx_max = None
        if use_con:
            def _pv(i):
                s = self._c_entries[f"c{i}"].get().strip()
                return [float(x) for x in s.replace(" ", "").split(",")] if s else None
            cu_min = _pv(0); cu_max = _pv(1); cx_min = _pv(2); cx_max = _pv(3)

        self._running = True
        self._run_btn.configure(state="disabled", text="⏳ Solving...")
        self._progress.set(0)
        self._status_label.configure(text="● Solving...", text_color="#f0c040")
        self._perf_label.configure(text="")

        def _worker():
            res = run_simulation(
                model_type=model, path_name=path, T=T, dt=dt, N_horizon=N,
                Q_diag=Q_diag, R_diag=R_diag, F_diag=F_diag, wheelbase=wb,
                use_constraints=use_con,
                custom_u_min=cu_min, custom_u_max=cu_max,
                custom_x_min=cx_min, custom_x_max=cx_max,
                progress_callback=lambda p: self.after(0, lambda: self._progress.set(p / 100)),
            )
            self._result = res
            self.after(0, lambda: self._on_done(res))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_done(self, result: SimulationResult):
        self._running = False
        self._run_btn.configure(state="normal", text="▶  Run Simulation")
        self._progress.set(100)
        t = result.solve_times_ms
        self._status_label.configure(text="● Done ✓", text_color="#40c040")
        self._perf_label.configure(
            text=f"avg {np.mean(t):.0f}ms | max {np.max(t):.0f}ms" if t else "")
        self._draw_results(result)

    def _on_error(self, msg: str):
        self._running = False
        self._run_btn.configure(state="normal", text="▶  Run Simulation")
        self._progress.set(0)
        self._status_label.configure(text="● Error", text_color="#ff4040")
        messagebox.showerror("错误", msg)

    # ══════════════════════════════════════════════
    #  绘图
    # ══════════════════════════════════════════════

    def _draw_results(self, result: SimulationResult):
        dark = ctk.get_appearance_mode() == "Dark"
        bg  = '#2b2b2b' if dark else '#f5f5f5'
        abg = '#1e1e1e' if dark else 'white'
        fg  = 'white' if dark else 'black'
        tc  = '#cccccc' if dark else '#333333'

        t_arr  = result.t_history
        x_arr  = result.x_history
        x_ref  = result.x_ref_history
        u_arr  = result.u_history
        path   = result.path_info
        model  = result.config.get("model_type", "linear")

        for ax in self.axes:
            ax.clear()
            ax.set_facecolor(abg)
            ax.tick_params(colors=tc)
            ax.grid(True, alpha=0.25, color=tc)
            ax.xaxis.label.set_color(tc)
            ax.yaxis.label.set_color(tc)

        # ── 轨迹 ──
        self.ax_traj.set_title("Trajectory", color=fg, fontsize=11)
        self.ax_traj.set_xlabel("X (m)", color=tc)
        self.ax_traj.set_ylabel("Y (m)", color=tc)
        self.ax_traj.plot(path["x"], path["y"], '--', color='#aaaaaa',
                          linewidth=1, alpha=0.7, label="Ref")
        self.ax_traj.plot(x_arr[:, 0], x_arr[:, 1], '-', color='#4da6ff',
                          linewidth=1.8, label="Actual")
        self.ax_traj.plot(x_arr[0, 0], x_arr[0, 1], 'o', color='#40c040',
                          markersize=7, label="Start")
        self.ax_traj.plot(x_arr[-1, 0], x_arr[-1, 1], 's', color='#ff4040',
                          markersize=7, label="End")
        if model == "bicycle" and len(t_arr) > 5:
            sa = max(1, len(t_arr) // 18)
            for i in range(0, len(t_arr), sa):
                xx, yy = x_arr[i, 0], x_arr[i, 1]
                psi = x_arr[i, 2]
                d = 0.6
                self.ax_traj.arrow(xx, yy, d * np.cos(psi), d * np.sin(psi),
                                   head_width=0.35, head_length=0.35,
                                   fc='#4da6ff', ec='#4da6ff', alpha=0.55)
        self.ax_traj.legend(loc="upper right", fontsize=8)
        self.ax_traj.set_aspect("equal")

        # ── 状态量 ──
        pos_err = np.sqrt((x_arr[:, 0] - x_ref[:, 0])**2 +
                          (x_arr[:, 1] - x_ref[:, 1])**2)

        if model == "linear":
            self.ax_vx.set_title("Velocity vx", color=fg, fontsize=11)
            self.ax_vx.set_ylabel("m/s", color=tc)
            self.ax_vx.plot(t_arr, x_arr[:, 2], '-', color='#4dc9f6',
                            linewidth=1.2, label="vx")
            self.ax_vx.plot(t_arr, x_ref[:, 2], '--', color='#4dc9f6',
                            linewidth=0.8, alpha=0.4, label="vx_ref")
            self.ax_vx.legend(loc="upper right", fontsize=7)

            self.ax_vy.set_title("Velocity vy", color=fg, fontsize=11)
            self.ax_vy.set_ylabel("m/s", color=tc)
            self.ax_vy.set_xlabel("Time (s)", color=tc)
            self.ax_vy.plot(t_arr, x_arr[:, 3], '-', color='#f6a84d',
                            linewidth=1.2, label="vy")
            self.ax_vy.plot(t_arr, x_ref[:, 3], '--', color='#f6a84d',
                            linewidth=0.8, alpha=0.4, label="vy_ref")
            self.ax_vy.legend(loc="upper right", fontsize=7)

            # 位置误差 + 控制量 (双y轴)
            self.ax_err.set_title("Error & Control", color=fg, fontsize=11)
            self.ax_err.set_xlabel("Time (s)", color=tc)
            self.ax_err.set_ylabel("Error (m)", color='#ff6b6b')
            self.ax_err.plot(t_arr, pos_err, '-', color='#ff6b6b',
                             linewidth=1.5, label="Pos Err")
            n_u = len(u_arr); t_c = t_arr[:n_u]
            ax_c = self.ax_err.twinx()
            ax_c.set_ylabel("m/s²", color='#4dc9f6')
            ax_c.plot(t_c, u_arr[:n_u, 0], '--', color='#4dc9f6',
                      linewidth=1, alpha=0.7, label="ax")
            ax_c.plot(t_c, u_arr[:n_u, 1], '--', color='#f6a84d',
                      linewidth=1, alpha=0.7, label="ay")
            ax_c.tick_params(colors='#4dc9f6')
            l1, lb1 = self.ax_err.get_legend_handles_labels()
            l2, lb2 = ax_c.get_legend_handles_labels()
            self.ax_err.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=7)

        else:  # bicycle
            self.ax_psi.set_title("Heading ψ", color=fg, fontsize=11)
            self.ax_psi.set_ylabel("rad", color=tc)
            self.ax_psi.plot(t_arr, x_arr[:, 2], '-', color='#4dc9f6',
                             linewidth=1.2, label="ψ")
            self.ax_psi.plot(t_arr, x_ref[:, 2], '--', color='#4dc9f6',
                             linewidth=0.8, alpha=0.4, label="ψ_ref")
            self.ax_psi.legend(loc="upper right", fontsize=8)

            self.ax_v.set_title("Speed v", color=fg, fontsize=11)
            self.ax_v.set_ylabel("m/s", color=tc)
            self.ax_v.set_xlabel("Time (s)", color=tc)
            self.ax_v.plot(t_arr, x_arr[:, 3], '-', color='#f6a84d',
                           linewidth=1.2, label="v")
            self.ax_v.plot(t_arr, x_ref[:, 3], '--', color='#f6a84d',
                           linewidth=0.8, alpha=0.4, label="v_ref")
            self.ax_v.legend(loc="upper right", fontsize=8)

            self.ax_err.set_title("Position Error", color=fg, fontsize=11)
            self.ax_err.set_xlabel("Time (s)", color=tc)
            self.ax_err.set_ylabel("Error (m)", color='#ff6b6b')
            self.ax_err.plot(t_arr, pos_err, '-', color='#ff6b6b',
                             linewidth=1.5)
            self.ax_err.fill_between(t_arr, 0, pos_err, alpha=0.12, color='#ff6b6b')
            mean_e = np.mean(pos_err); max_e = np.max(pos_err)
            self.ax_err.axhline(y=mean_e, color='orange', linestyle=':', alpha=0.6,
                                label=f"Mean: {mean_e:.2f}m  Max: {max_e:.2f}m")
            self.ax_err.legend(loc="upper right", fontsize=8)

            self.ax_ctrl.set_title("Control", color=fg, fontsize=11)
            self.ax_ctrl.set_xlabel("Time (s)", color=tc)
            self.ax_ctrl.set_ylabel("a (m/s²)", color='#4dc9f6')
            n_u = len(u_arr); t_c = t_arr[:n_u]
            self.ax_ctrl.plot(t_c, u_arr[:n_u, 0], '-', color='#4dc9f6',
                              linewidth=1.2, label="a")
            ax_d = self.ax_ctrl.twinx()
            ax_d.set_ylabel("δ (rad)", color='#f6a84d')
            ax_d.plot(t_c, u_arr[:n_u, 1], '-', color='#f6a84d',
                      linewidth=1.2, label="δ")
            ax_d.tick_params(colors='#f6a84d')
            l1, lb1 = self.ax_ctrl.get_legend_handles_labels()
            l2, lb2 = ax_d.get_legend_handles_labels()
            self.ax_ctrl.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=7)

        self.fig.subplots_adjust(hspace=0.55, left=0.07, right=0.97, top=0.97, bottom=0.04)
        self.canvas.draw()


def run():
    MPCApp().mainloop()

if __name__ == "__main__":
    run()
