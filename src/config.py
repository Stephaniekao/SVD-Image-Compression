"""Shared settings for every script, so each parameter is set in one place.

All paths are built from the location of this file, so every script works
no matter which folder it is run from.
"""
from pathlib import Path

# Paths
ROOT = Path(__file__).resolve().parent.parent   # repository folder
DATA_PATH = ROOT / "data" / "photo.jpeg"         # real image
FIGURES_DIR = ROOT / "figures"                   # every figure is saved here

# Power iteration (methods.py)
TOL = 1e-12          # stop when ||v_{t+1} - v_t|| < TOL
MAX_ITER = 10_000    # at most this many iterations for each singular vector
SEED = 0             # seed of the random start vector and of the simulation

# Simulation A = L + SIM_NOISE * E (simulate.py)
SIM_M = 120          # rows m
SIM_N = 80           # columns n
SIM_RANK = 5         # rank r of the noise-free matrix L
SIM_NOISE = 0.01     # noise level
