"""SVD from scratch with NumPy only (no numpy.linalg).

Each function is one step of Algorithm 1 in the report (power iteration with
deflation on A^T A). Symbols follow the report:

    A        data matrix, shape (m, n)
    M        Gram matrix A^T A, shape (n, n)
    lambda_i eigenvalues of M, sigma_i = sqrt(lambda_i)
    u_i      left singular vectors, length m (columns of U)
    v_i      right singular vectors, length n (columns of V)

The same functions run the small example, the simulation and the real data.
"""
import numpy as np

from config import MAX_ITER, SEED, TOL


# Helper: ||x||_2 = sqrt(x^T x)
def my_norm(x):
    """Euclidean norm of a vector.

    Input:  x, shape (p,).
    Output: ||x||_2 (float).
    """
    norm = np.sqrt(x @ x)
    return norm


# Step 1: M = A^T A   (M is symmetric positive semi-definite, Iteration 2 Q1)
def my_gram(A):
    """Gram matrix of A.

    Input:  A, shape (m, n).
    Output: M = A^T A, shape (n, n).
    """
    M = np.transpose(A) @ A
    return M


# Step 2: v_{t+1} = M v_t / ||M v_t||,   lambda = v^T M v
def my_power_iteration(M, tol=TOL, max_iter=MAX_ITER, seed=SEED):
    """Largest eigenpair of a symmetric positive semi-definite matrix.

    Input:  M, shape (n, n); tol, max_iter, seed (see config.py).
    Output: lam (float), the largest eigenvalue;
            v, shape (n,), its unit eigenvector (||v|| = 1).
    Stops when ||v_{t+1} - v_t|| < tol, or after max_iter iterations.
    Each iteration shrinks the error by about lambda_2 / lambda_1.
    """
    n = M.shape[0]
    rng = np.random.default_rng(seed)
    v = rng.normal(size=n)          # random start vector
    v /= my_norm(v)

    for _ in range(max_iter):
        w = M @ v                   # multiply by M
        w /= my_norm(w)             # normalize back to length 1
        diff = my_norm(w - v)
        v = w
        if diff < tol:
            break

    lam = v @ M @ v                 # Rayleigh quotient, since ||v|| = 1
    return lam, v


# Step 3: M <- M - lambda v v^T   (deflation)
def my_deflate(M, lam, v):
    """Remove a found eigenpair, so the next one becomes the largest.

    Input:  M, shape (n, n); lam (float); v, shape (n,), with ||v|| = 1.
    Output: M - lam v v^T, shape (n, n).
    """
    return M - lam * np.outer(v, v)


# Step 4: sigma_i = sqrt(lambda_i),   u_i = A v_i / sigma_i   (Iteration 2 Q2)
def my_svd_power(A, k, tol=TOL, max_iter=MAX_ITER, seed=SEED):
    """Top-k SVD by power iteration and deflation (Steps 1-4 of Algorithm 1).

    Input:  A, shape (m, n); k, number of singular values;
            tol, max_iter, seed (see config.py).
    Output: sig, shape (k,), largest first;
            U, shape (m, k), columns u_i;
            V, shape (n, k), columns v_i (V, not V^T).
    If M becomes zero or an eigenvalue is not positive (rounding), the loop
    stops and the remaining entries stay 0.
    """
    m, n = A.shape
    sig = np.zeros(k)
    U = np.zeros((m, k))
    V = np.zeros((n, k))
    M = my_gram(A)                                  # Step 1

    for i in range(k):
        if not M.any():                             # nothing left to find
            break
        lam, v = my_power_iteration(M, tol=tol, max_iter=max_iter, seed=seed)  # Step 2
        if lam <= 0:                                # sqrt would fail
            break
        sig[i] = np.sqrt(lam)                       # Step 4
        V[:, i] = v
        U[:, i] = (A @ v) / sig[i]
        if i + 1 < k:
            M = my_deflate(M, lam, v)               # Step 3

    return sig, U, V


# Step 5: A_k = sum_{i<=k} sigma_i u_i v_i^T = U_k Sigma_k V_k^T   (Iteration 2 Q3)
def my_rank_k(sig, U, V, k):
    """Rank-k approximation.

    Input:  sig, shape (K,); U, shape (m, K); V, shape (n, K); k <= K.
    Output: A_k, shape (m, n).
    """
    return (U[:, :k] * sig[:k]) @ V[:, :k].T       # scales column i of U by sigma_i


# Step 6: energy(k) = sum_{i<=k} sigma_i^2 / ||A||_F^2   (Iteration 2 Q4)
def my_energy(sig, A):
    """Fraction of ||A||_F^2 kept by the top k singular values, k = 1, ..., K.

    The denominator ||A||_F^2 equals the sum of all sigma_i^2, so only the
    top K singular values are needed.
    Input:  sig, shape (K,); A, shape (m, n).
    Output: energy, shape (K,).
    """
    A = np.asarray(A, dtype=float)
    sig = np.asarray(sig, dtype=float)
    total = np.sum(A ** 2)
    cumulative = np.cumsum(sig ** 2)

    if total == 0:
        return np.zeros_like(cumulative)

    cumulative /= total
    return cumulative


# Step 7: storage = k (m + n + 1)   (Iteration 2 Q5)
def my_storage_cost(k, m, n):
    """Numbers stored for a rank-k approximation: u_i (m), v_i (n) and sigma_i (1) per term.

    Input:  k, m, n (int).
    Output: k (m + n + 1) (int).
    """
    return k * (m + n + 1)
