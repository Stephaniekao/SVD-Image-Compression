"""Simulation test: the from-scratch SVD on a matrix with a known answer.

Runs methods.py on the simulation A = L + 0.01 E (120 x 80, rank 5, seed 0)
and checks it in three ways:

  Part 1. Against numpy.linalg.svd: sigma_i, U, V (signs aligned), tail sum.
  Part 2. Against the truth L for four sizes, with the predicted error
          0.01 sqrt((m + n) / (mn)) and a log-log plot of the error.
  Part 3. Stress test: ask for k = 8, where sigma_{i+1} / sigma_i is close to 1.

numpy.linalg is used here only to check the answers, never inside methods.py.

Run:  python src/check_simulation.py
"""
import matplotlib.pyplot as plt
import numpy as np

from config import FIGURES_DIR, SIM_NOISE, SIM_RANK, TOL
from methods import my_rank_k, my_svd_power
from simulate import simulate_low_rank
from verify import align_signs, report

SIZES = [(60, 40), (120, 80), (480, 320), (1200, 800)]   # (m, n), fixed 3:2 ratio
K_STRESS = 8                                             # stress test: 3 noise components
MAX_ITERS = (10, 50, 200, 1000, 5000)                    # iteration limits to compare


def part1_library():
    """Part 1: compare with numpy.linalg.svd and check the tail-sum identity."""
    print("\n=== Part 1: from-scratch SVD vs numpy.linalg.svd ===")
    k = SIM_RANK
    A = simulate_low_rank()

    sig, U, V = my_svd_power(A, k=k)
    U_lib, s_lib, Vt_lib = np.linalg.svd(A, full_matrices=False)   # check only

    report("sigma_1..5 vs library", sig, s_lib[:k])

    # Same sign for u_i and v_i, because u_i = A v_i / sigma_i
    sgn = align_signs(U, U_lib[:, :k])
    report("U (signs aligned)", U * sgn, U_lib[:, :k])
    report("V (signs aligned)", V * sgn, Vt_lib[:k].T)

    # Tail sum: ||A - A_k||_F^2 = sum_{i>k} sigma_i^2   (Iteration 2 Q5)
    A_k = my_rank_k(sig, U, V, k)
    error = np.sum((A - A_k) ** 2)
    tail = np.sum(s_lib[k:] ** 2)
    print(f"||A - A_k||_F^2 = {error}   sum_(i>k) sigma_i^2 = {tail}")
    report("tail sum vs sum sigma_i^2", error, tail)


def part2_truth():
    """Part 2: compare with the truth L for four sizes; log-log plot of the error."""
    print("\n=== Part 2: from-scratch SVD vs the truth ===")
    k = SIM_RANK

    ms, errs, errs_raw = [], [], []
    for m, n in SIZES:
        A, L = simulate_low_rank(m=m, n=n, return_truth=True)
        sig, U, V = my_svd_power(A, k=k)
        A_k = my_rank_k(sig, U, V, k)
        err = np.linalg.norm(A_k - L) / np.linalg.norm(L)
        err_raw = np.linalg.norm(A - L) / np.linalg.norm(L)
        # A_k keeps the noise of about k (m + n) entries, ||L||_F^2 ~ r m n
        pred = SIM_NOISE * np.sqrt((m + n) / (m * n))
        ms.append(m)
        errs.append(err)
        errs_raw.append(err_raw)
        print(f"{m:5d} x {n:<4d}  ||A_k - L||/||L|| = {err:.2e}   "
              f"prediction = {pred:.2e}   ||A - L||/||L|| = {err_raw:.2e}")
    print(f"prediction for ||A - L||/||L|| = 0.01/sqrt(5) = {SIM_NOISE / np.sqrt(SIM_RANK):.2e}")

    slope = np.polyfit(np.log(ms), np.log(errs), 1)[0]
    print(f"log-log slope = {slope:.2f}   (expected about -0.5)")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure()
    plt.loglog(ms, errs, "o-", label="Rank-5 approximation")
    plt.loglog(ms, errs_raw, "s-", label="Noisy input")
    plt.xlabel("m")
    plt.ylabel("relative error")
    plt.legend()
    plt.savefig(FIGURES_DIR / "sim_error_vs_size.png", dpi=300, bbox_inches="tight")
    plt.close()


def part3_stress():
    """Part 3: stress test, k = 8 (the noise singular values are almost equal)."""
    print("\n=== Part 3: stress test, k = 8 ===")
    k = K_STRESS
    A = simulate_low_rank()
    _, s_lib, Vt_lib = np.linalg.svd(A, full_matrices=False)       # check only
    V_lib = Vt_lib[:k].T

    # Error shrinks by (sigma_{i+1} / sigma_i)^2 per iteration, so
    # iterations needed ~ log(tol) / log((sigma_{i+1} / sigma_i)^2)
    ratio = s_lib[1:k + 1] / s_lib[:k]
    iters = np.ceil(np.log(TOL) / np.log(ratio ** 2)).astype(int)
    print("sigma_1..9 =", s_lib[:k + 1])
    print("sigma_(i+1) / sigma_i =", ratio)
    print("estimated iterations for v_1..8 =", iters)

    for max_iter in MAX_ITERS:
        _, _, V = my_svd_power(A, k, tol=TOL, max_iter=max_iter)
        sgn = align_signs(V, V_lib)
        col_err = np.abs(V * sgn - V_lib).max(axis=0)              # error of each v_i
        noise_errors = ", ".join(f"{err:.2e}" for err in col_err[SIM_RANK:])
        print(f"max_iter = {max_iter:4d}  max error v_1..5 = {col_err[:SIM_RANK].max():.2e}"
              f"  errors v_6..8 = [{noise_errors}]")


def main():
    part1_library()
    part2_truth()
    part3_stress()


if __name__ == "__main__":
    main()
