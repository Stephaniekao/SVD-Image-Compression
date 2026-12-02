"""Probability and uncertainty: how much noise does the rank-5 approximation remove?

Model (Iteration 2, unchanged): A = L + 0.01 E with L = B C of rank 5, and
B, C, E with independent N(0, 1) entries, 120 x 80.
For one seed, the relative error e = ||A_5 - L||_F / ||L||_F is one number.
A new seed draws new B, C, E, so e is a random variable. We repeat the
simulation for R seeds and report:
  1. the sample mean and standard deviation of e,
  2. a 95% confidence interval for E[e]:  mean +- 1.96 s / sqrt(R)   (CLT),
  3. a 95% prediction interval for one new run: the 2.5% and 97.5% quantiles,
and compare them with the prediction 0.01 sqrt((m + n) / (mn)) from Section 3.
We also do the same for the noisy matrix itself, e_A = ||A - L||_F / ||L||_F,
whose prediction is 0.01 / sqrt(5).

Run:  python src/probability.py
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from simulate import simulate_low_rank
from methods import my_svd_power, my_rank_k

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "figures"

M, N, R0, NOISE = 120, 80, 5, 0.01     # Iteration 2 model
N_RUNS = 200                           # number of seeds
Z_95 = 1.96                            # 97.5% quantile of N(0, 1)


def summarize(name, values, prediction):
    """Print mean, sd, 95% CI for the mean and 95% interval for one run.

    Input:  name (str), values (length R), prediction (float).
    Output: dict with mean, sd, ci (2-tuple), pi (2-tuple).
    """
    R = len(values)
    mean = values.mean()
    sd = values.std(ddof=1)
    half = Z_95 * sd / np.sqrt(R)
    ci = (mean - half, mean + half)
    pi = (np.quantile(values, 0.025), np.quantile(values, 0.975))

    print(f"\n=== {name} ===")
    print(f"Mean = {mean:.4e},  SD = {sd:.4e},  CV = {sd / mean:.1%}")
    print(f"95% CI for the mean:        [{ci[0]:.4e}, {ci[1]:.4e}]")
    print(f"95% interval for one run:   [{pi[0]:.4e}, {pi[1]:.4e}]")
    print(f"Prediction = {prediction:.4e}")
    print(f"  inside the 95% CI for the mean:      {ci[0] <= prediction <= ci[1]}")
    print(f"  inside the 95% interval for one run: {pi[0] <= prediction <= pi[1]}")
    print(f"Fraction of runs below the prediction: {np.mean(values < prediction):.2f}")
    return {"mean": mean, "sd": sd, "ci": ci, "pi": pi}


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Repeat the simulation for seeds 0, 1, ..., N_RUNS - 1
    err_rank5 = np.zeros(N_RUNS)
    err_noisy = np.zeros(N_RUNS)
    for seed in range(N_RUNS):
        A, L = simulate_low_rank(m=M, n=N, r=R0, noise=NOISE, seed=seed, return_truth=True)
        sig, U, V = my_svd_power(A, k=R0)
        A5 = my_rank_k(sig, U, V, R0)
        norm_L = np.sqrt(np.sum(L ** 2))
        err_rank5[seed] = np.sqrt(np.sum((A5 - L) ** 2)) / norm_L
        err_noisy[seed] = np.sqrt(np.sum((A - L) ** 2)) / norm_L

    # 2. Predictions from Section 3
    pred_rank5 = NOISE * np.sqrt((M + N) / (M * N))
    pred_noisy = NOISE / np.sqrt(R0)

    print(f"\n=== Simulation: {N_RUNS} seeds, {M} x {N}, rank {R0}, noise {NOISE} ===")
    s5 = summarize("Rank-5 approximation: ||A_5 - L||_F / ||L||_F", err_rank5, pred_rank5)
    sA = summarize("Noisy matrix: ||A - L||_F / ||L||_F", err_noisy, pred_noisy)

    ratio = err_rank5 / err_noisy
    print("\n=== Noise removed by truncation ===")
    print(f"Mean of e_5 / e_A = {ratio.mean():.3f}  (prediction sqrt(r(m+n)/(mn)) = "
          f"{np.sqrt(R0 * (M + N) / (M * N)):.3f})")
    print(f"So truncation cuts the error to about {ratio.mean():.0%} of the noisy matrix's error.")

    # 3. Figure: histograms with the intervals and predictions
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, values, stats, pred, title in [
        (axes[0], err_rank5, s5, pred_rank5, r"Rank-5 approximation $\|A_5 - L\|_F / \|L\|_F$"),
        (axes[1], err_noisy, sA, pred_noisy, r"Noisy matrix $\|A - L\|_F / \|L\|_F$"),
    ]:
        ax.hist(values, bins=25, color="C0", alpha=0.7)
        ax.axvspan(*stats["pi"], color="C1", alpha=0.15, label="95% interval (one run)")
        ax.axvline(stats["mean"], color="C0", lw=2, label="mean")
        ax.axvline(pred, color="C3", ls="--", lw=2, label="prediction")
        ax.set_xlabel("relative error")
        ax.set_ylabel("number of seeds")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "probability_error_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    print("\n=== Figures Saved ===")
    print(OUTPUT_DIR / "probability_error_distribution.png")


if __name__ == "__main__":
    main()
