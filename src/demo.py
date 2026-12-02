"""Live demo: drag a slider to change k and watch the image change.

Three panels: the original, the SVD rank-k image A_k, and the downsampling
baseline at the same storage. The titles show the storage k(m + n + 1) and
the relative error ||A - A_k||_F / ||A||_F of each method.

The from-scratch SVD (my_svd_power, k = K_MAX) takes about a minute, so it
is computed once and saved to cache/svd_k100.npz. Later runs start at once.

Run:
  python src/demo.py                    # window with a slider (for the live demo)
  python src/demo.py --k 2 5 20 50      # no window; save figures/demo_k*.png (backup)
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

from image_analysis import load_image
from methods import my_svd_power, my_rank_k, my_storage_cost
from baseline import downsample_baseline, rel_error

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache" / "svd_k100.npz"
OUTPUT_DIR = ROOT / "figures"
K_MAX = 100
K_START = 5


def load_svd(A):
    """Return (sig, U, V) of A for the top K_MAX terms, from the cache if possible.

    Input:  A (m x n).
    Output: sig (K_MAX), U (m x K_MAX), V (n x K_MAX).
    """
    if CACHE.exists():
        data = np.load(CACHE)
        if data["U"].shape == (A.shape[0], K_MAX) and data["V"].shape == (A.shape[1], K_MAX):
            print(f"Loaded the SVD from {CACHE}")
            return data["sig"], data["U"], data["V"]

    print(f"Computing my_svd_power(A, k={K_MAX}) once; this takes about a minute ...")
    sig, U, V = my_svd_power(A, k=K_MAX)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, sig=sig, U=U, V=V)
    print(f"Saved the SVD to {CACHE}")
    return sig, U, V


def reconstruct(A, sig, U, V, k):
    """SVD and baseline images for one k, at the same storage.

    Input:  A (m x n), sig, U, V (from load_svd), k (int).
    Output: A_k, A_base (m x n), and a dict of storage and error numbers.
    """
    m, n = A.shape
    storage = my_storage_cost(k, m, n)
    s = np.sqrt(storage / (m * n))
    m_small, n_small = max(1, round(s * m)), max(1, round(s * n))

    A_k = my_rank_k(sig, U, V, k)
    A_base = downsample_baseline(A, m_small, n_small)
    info = {
        "storage": storage,
        "fraction": storage / (m * n),
        "size": f"{m_small}x{n_small}",
        "err_svd": rel_error(A, A_k),
        "err_base": rel_error(A, A_base),
    }
    return A_k, A_base, info


def titles(k, info):
    """Panel titles for one k."""
    return (
        f"SVD, k = {k}\n{info['storage']} numbers ({info['fraction']:.1%}), "
        f"error {info['err_svd']:.1%}",
        f"downsample to {info['size']}\nsame storage, error {info['err_base']:.1%}",
    )


def draw(axes, A, A_k, A_base, k, info):
    """Draw the three panels. Returns the two image objects that change with k."""
    m, n = A.shape
    axes[0].imshow(A, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(f"original\n{m * n} numbers", fontsize=12)
    t_svd, t_base = titles(k, info)
    im_svd = axes[1].imshow(np.clip(A_k, 0, 1), cmap="gray", vmin=0, vmax=1)
    axes[1].set_title(t_svd, fontsize=12)
    im_base = axes[2].imshow(np.clip(A_base, 0, 1), cmap="gray", vmin=0, vmax=1)
    axes[2].set_title(t_base, fontsize=12)
    for ax in axes:
        ax.axis("off")
    return im_svd, im_base


def run_live(A, sig, U, V):
    """Open a window with a slider for k."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    plt.subplots_adjust(bottom=0.2)
    A_k, A_base, info = reconstruct(A, sig, U, V, K_START)
    im_svd, im_base = draw(axes, A, A_k, A_base, K_START, info)

    slider_ax = fig.add_axes([0.2, 0.06, 0.6, 0.04])
    slider = Slider(slider_ax, "k", 1, K_MAX, valinit=K_START, valstep=1)

    def update(value):
        k = int(value)
        A_k, A_base, info = reconstruct(A, sig, U, V, k)
        im_svd.set_data(np.clip(A_k, 0, 1))
        im_base.set_data(np.clip(A_base, 0, 1))
        t_svd, t_base = titles(k, info)
        axes[1].set_title(t_svd, fontsize=12)
        axes[2].set_title(t_base, fontsize=12)
        fig.canvas.draw_idle()

    slider.on_changed(update)
    plt.show()
    return slider, update            # kept so the slider stays alive


def run_saved(A, sig, U, V, ks):
    """Save one three-panel figure per k (no window)."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("\n=== Demo Frames ===")
    for k in ks:
        A_k, A_base, info = reconstruct(A, sig, U, V, k)
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
        draw(axes, A, A_k, A_base, k, info)
        plt.tight_layout()
        path = OUTPUT_DIR / f"demo_k{k}.png"
        plt.savefig(path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"k = {k:3d}: SVD error {info['err_svd']:.4f}, baseline error "
              f"{info['err_base']:.4f}, storage {info['fraction']:.2%}  ->  {path}")


def main():
    parser = argparse.ArgumentParser(description="SVD compression demo")
    parser.add_argument("--k", type=int, nargs="+",
                        help=f"save frames for these k (1 to {K_MAX}) instead of opening a window")
    args = parser.parse_args()

    A = load_image(ROOT / "data" / "photo.jpeg")
    sig, U, V = load_svd(A)

    if args.k:
        bad = [k for k in args.k if not 1 <= k <= K_MAX]
        if bad:
            parser.error(f"k must be between 1 and {K_MAX}: {bad}")
        run_saved(A, sig, U, V, args.k)
    else:
        run_live(A, sig, U, V)


if __name__ == "__main__":
    main()
