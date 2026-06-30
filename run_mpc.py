"""
run_mpc.py — 一键启动 (工作区根目录)
用法: python run_mpc.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "mpc_simulator"))

from ui import run

if __name__ == "__main__":
    print("MPC Simulator starting...")
    run()
