"""Simulation with a known answer (moved from the Iteration 2 script simulation.py).

Model:  A = L + noise * E,   L = B C,
        B shape (m, r), C shape (r, n), E shape (m, n), all entries ~ N(0, 1).
L has rank r exactly (the truth); A is L plus small noise.

Run:  python src/simulate.py   (checks that the matrix matches Iteration 2)
"""
import numpy as np

from config import SEED, SIM_M, SIM_N, SIM_NOISE, SIM_RANK


def simulate_low_rank(m=SIM_M, n=SIM_N, r=SIM_RANK, noise=SIM_NOISE, seed=SEED,
                      return_truth=False):
    """Simulate a rank-r matrix plus Gaussian noise.

    Input:  m, n (shape), r (rank of L), noise (noise level), seed,
            return_truth (bool).
    Output: A, shape (m, n); with return_truth=True, (A, L), where L = B C
            is the noise-free rank-r matrix, shape (m, n).
    The random draws are made in the same order as in Iteration 2
    (B, then C, then E), so seed=0 gives exactly the Iteration 2 matrix.
    """
    rng = np.random.default_rng(seed)
    B = rng.normal(size=(m, r))
    C = rng.normal(size=(r, n))
    L = B @ C                                   # truth: rank r
    A = L + noise * rng.normal(size=(m, n))     # observed data
    if return_truth:
        return A, L
    return A


def main():
    """Check that simulate_low_rank() reproduces the Iteration 2 matrix exactly."""
    rng = np.random.default_rng(SEED)
    A_old = (rng.normal(size=(SIM_M, SIM_RANK)) @ rng.normal(size=(SIM_RANK, SIM_N))
             + SIM_NOISE * rng.normal(size=(SIM_M, SIM_N)))
    A, L = simulate_low_rank(return_truth=True)

    print("A shape:", A.shape)
    print("Max |A - A_iteration2|:", np.abs(A - A_old).max())   # should be 0.0
    print("Max |A - L| (noise size):", np.abs(A - L).max())


if __name__ == "__main__":
    main()
