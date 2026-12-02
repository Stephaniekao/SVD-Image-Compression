"""Baseline: SVD compression vs downsampling, at the same storage cost.

Baseline. Shrink the image to m' x n' by area averaging, store those m' n'
numbers, then enlarge it back to m x n by bilinear interpolation.
Both steps are matrix products, so the baseline is
    A_base = P_m (D_m A D_n^T) P_n^T,
where D_m (m' x m) averages rows, D_n (n' x n) averages columns, and
P_m (m x m'), P_n (n x n') interpolate them back.

Fair comparison. For each k, the SVD stores k(m + n + 1) numbers. We choose
m' = round(s m), n' = round(s n) with s = sqrt(k(m + n + 1) / (mn)), so the
baseline stores about the same number of values and keeps the aspect ratio.

Metrics. Relative Frobenius error ||A - B||_F / ||A||_F, and
PSNR = 10 log10(1 / MSE) in dB for pixels in [0, 1] (higher is better).

Run:  python src/baseline.py
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from image_analysis import load_image
from methods import my_svd_power, my_rank_k, my_storage_cost

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "figures"
K_LIST = [5, 10, 20, 30, 50, 100]
K_SHOW = 20                       # k for the side-by-side figure


# D[i, j] = length of overlap of output cell i with input pixel j, divided by the cell width
def area_matrix(n_out, n_in):
    """Area-averaging matrix that shrinks a length-n_in signal to length n_out.

    Input:  n_out, n_in (int, n_out <= n_in).
    Output: D (n_out x n_in). Each row sums to 1.
    """
    D = np.zeros((n_out, n_in))
    width = n_in / n_out
    for i in range(n_out):
        start, end = i * width, (i + 1) * width
        for j in range(int(np.floor(start)), min(int(np.ceil(end)), n_in)):
            overlap = min(end, j + 1) - max(start, j)
            if overlap > 0:
                D[i, j] = overlap / width
    return D


# Bilinear weights: output pixel i sits at x = (i + 0.5) n_in / n_out - 0.5 in input coordinates
def interp_matrix(n_out, n_in):
    """Linear-interpolation matrix that enlarges a length-n_in signal to length n_out.

    Input:  n_out, n_in (int, n_out >= n_in).
    Output: P (n_out x n_in). Each row sums to 1.
    """
    P = np.zeros((n_out, n_in))
    for i in range(n_out):
        x = (i + 0.5) * n_in / n_out - 0.5
        x = min(max(x, 0.0), n_in - 1.0)
        j0 = int(np.floor(x))
        j1 = min(j0 + 1, n_in - 1)
        w = x - j0
        P[i, j0] += 1 - w
        P[i, j1] += w
    return P


# A_base = P_m (D_m A D_n^T) P_n^T
def downsample_baseline(A, m_small, n_small):
    """Shrink A to m_small x n_small by area averaging, then enlarge back.

    Input:  A (m x n), m_small, n_small (int).
    Output: A_base (m x n), the reconstructed image.
    """
    m, n = A.shape
    D_m, D_n = area_matrix(m_small, m), area_matrix(n_small, n)
    P_m, P_n = interp_matrix(m, m_small), interp_matrix(n, n_small)
    small = D_m @ A @ D_n.T
    return P_m @ small @ P_n.T


def rel_error(A, B):
    """Relative Frobenius error ||A - B||_F / ||A||_F."""
    return np.sqrt(np.sum((A - B) ** 2) / np.sum(A ** 2))


# PSNR = 10 log10(peak^2 / MSE), peak = 1 for pixels in [0, 1]
def psnr(A, B):
    """Peak signal-to-noise ratio in dB, for images scaled to [0, 1]."""
    mse = np.mean((A - B) ** 2)
    return 10 * np.log10(1.0 / mse)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load the grayscale matrix A
    A = load_image(ROOT / "data" / "photo.jpeg")
    m, n = A.shape

    # 2. From-scratch SVD, once, for the largest k
    sig, U, V = my_svd_power(A, k=max(K_LIST))

    # 3. Both methods at the same storage
    print("\n=== SVD vs Downsampling at the Same Storage ===")
    print(f"Image: {m} x {n}, mn = {m * n} numbers")
    print(f"{'k':>4s} {'SVD storage':>12s} {'small size':>11s} {'base storage':>13s} "
          f"{'SVD rel.err':>12s} {'base rel.err':>13s} {'SVD PSNR':>9s} {'base PSNR':>10s}")

    rows = []
    for k in K_LIST:
        storage = my_storage_cost(k, m, n)
        s = np.sqrt(storage / (m * n))
        m_small, n_small = round(s * m), round(s * n)

        A_svd = my_rank_k(sig, U, V, k)
        A_base = downsample_baseline(A, m_small, n_small)

        row = {
            "k": k,
            "storage_svd": storage,
            "storage_base": m_small * n_small,
            "size": f"{m_small}x{n_small}",
            "err_svd": rel_error(A, A_svd),
            "err_base": rel_error(A, A_base),
            "psnr_svd": psnr(A, A_svd),
            "psnr_base": psnr(A, A_base),
        }
        rows.append(row)
        print(f"{k:4d} {row['storage_svd']:12d} {row['size']:>11s} {row['storage_base']:13d} "
              f"{row['err_svd']:12.4f} {row['err_base']:13.4f} "
              f"{row['psnr_svd']:9.2f} {row['psnr_base']:10.2f}")

    # 4. Figure 1: error against storage
    storage_svd = [r["storage_svd"] / (m * n) for r in rows]
    storage_base = [r["storage_base"] / (m * n) for r in rows]

    plt.figure(figsize=(6, 4))
    plt.plot(storage_svd, [r["err_svd"] for r in rows], "o-", label="SVD (rank k)")
    plt.plot(storage_base, [r["err_base"] for r in rows], "s-", label="Downsample + bilinear")
    for r, x in zip(rows, storage_svd):
        plt.annotate(f"k={r['k']}", (x, r["err_svd"]), textcoords="offset points",
                     xytext=(4, 4), fontsize=8)
    plt.xlabel("storage / mn")
    plt.ylabel(r"relative error $\|A - \hat{A}\|_F / \|A\|_F$")
    plt.title("Error at the same storage")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "baseline_error_vs_storage.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    # 5. Figure 2: side by side at k = K_SHOW
    row = next(r for r in rows if r["k"] == K_SHOW)
    m_small, n_small = (int(x) for x in row["size"].split("x"))
    A_svd = my_rank_k(sig, U, V, K_SHOW)
    A_base = downsample_baseline(A, m_small, n_small)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    panels = [
        (A, f"original\n{m * n} numbers"),
        (A_svd, f"SVD, k = {K_SHOW}\n{row['storage_svd']} numbers, "
                f"error {row['err_svd']:.1%}"),
        (A_base, f"downsample to {row['size']}\n{row['storage_base']} numbers, "
                 f"error {row['err_base']:.1%}"),
    ]
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(np.clip(img, 0, 1), cmap="gray", vmin=0, vmax=1)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "baseline_side_by_side.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    print("\n=== Figures Saved ===")
    print(OUTPUT_DIR / "baseline_error_vs_storage.png")
    print(OUTPUT_DIR / "baseline_side_by_side.png")


if __name__ == "__main__":
    main()
