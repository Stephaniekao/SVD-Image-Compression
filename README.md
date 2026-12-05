# Image Compression and Reconstruction Using the SVD

**DS5020 Final Project**
**Team members:** Chengyuan Liu, Wan Chi Kao

We compress a grayscale image by keeping only its largest singular values. We wrote the SVD **from scratch with NumPy only** (power iteration with deflation on AᵀA). We check it in three ways: with a small example that has an exact answer, with a simulation where the true answer is known, and with `numpy.linalg.svd`.

`numpy.linalg` is used only to check our answers. It is never used inside `src/methods.py`.

## Research questions

| | Question |
|---|---|
| RQ1 | How much storage does a rank-k SVD need for a given image quality? |
| RQ2 | Does our from-scratch SVD match a library, and when is it slow? |
| RQ3 | Does the SVD beat a simple baseline at the same storage? |
| RQ4 | How much does the error vary over random simulated data, and does it match our prediction? |

## Dataset

| | |
|---|---|
| File | `data/photo.jpeg` (included in this repository) |
| Source | An illustration generated with ChatGPT (OpenAI) from a photo of Wan Chi Kao's own pet. It is AI-generated, not a camera photo. |
| License | Under OpenAI's Terms of Use, the user owns the generated output. We share it here only for this course project. |
| Size | 724 × 1086 pixels, RGB, JPEG |
| Preprocessing | Converted to grayscale with 0.299R + 0.587G + 0.114B, then divided by 255, so every entry is in [0, 1]. No pixels are removed. This is done by `load_image()` in `src/image_analysis.py`. |

The simulated data is made in code (`src/simulate.py`): A = L + 0.01·E. Here L = BC has rank exactly 5, and B, C and E have N(0, 1) entries. The default size is 120 × 80 with seed 0.

## Setup

We use Python 3.10 or later.

```bash
python -m pip install -r requirements.txt
```

## How to reproduce all results

Run this one command from the main repository folder:

```bash
python src/run_all.py
```

It runs every script below in order and stops if one of them fails. Every number in the report and the slides is printed by one of these scripts, and every figure is saved in `figures/`. The paths are built from the repository folder, so the scripts also work when you run them from another folder.

| Script | What it does | Figures |
|---|---|---|
| `test_methods.py` | Tests each function in `methods.py` on the 2 × 2 example | – |
| `simulate.py` | Checks that the simulation matches Iteration 2 exactly | – |
| `small_example.py` | Computes the SVD of A = [[3, 0], [4, 5]] step by step with exact fractions | – |
| `check_simulation.py` | Compares with NumPy and with the truth L, and runs the k = 8 stress test | `sim_error_vs_size.png` |
| `image_analysis.py` | Prints image statistics | `original_image.png`, `rgb_histogram.png`, `grayscale_image.png` |
| `run_real.py` | Runs the SVD on the real image: library check, energy, error and storage | `real_energy.png`, `real_reconstructions.png` |
| `check_assumptions.py` | Checks the four assumptions, on the simulation first, then on the image | `assumption_checks.png` |
| `baseline.py` | Compares the SVD with downsampling + bilinear enlarging at the same storage | `baseline_error_vs_storage.png`, `baseline_side_by_side.png` |
| `probability.py` | Repeats the simulation over 200 seeds: mean, SD and 95% intervals of the error | `probability_error_distribution.png` |
| `demo.py --k 2 5 20 50 100` | Saves one demo frame per k (original, SVD and baseline side by side) | `demo_k*.png` |

You can also run one script by itself, for example `python src/check_simulation.py`.

**Live demo.** `python src/demo.py` opens a window with a slider for k (1 to 100). The first run computes the SVD once (about a minute) and saves it to `cache/svd_k100.npz`; later runs start at once.

All parameters are set in one place, `src/config.py`: the stopping tolerance (10⁻¹²), the maximum number of iterations (10,000), the random seed (0), the simulation size and noise level, and the file paths.

## Main results

**Library check (RQ2).** On the simulation, the top 5 singular values match `numpy.linalg.svd` to 7.11 × 10⁻¹⁴. U and V (after aligning signs) match to 3.03 × 10⁻¹². On the real image, the top 50 singular values match to about 2 × 10⁻¹³, and U and V to about 4 × 10⁻¹¹. Small rounding differences can change a little from computer to computer.

**Truth check.** The rank-5 approximation is close to the truth L, and the error gets smaller as the matrix gets bigger:

| Size | ‖A₅ − L‖ / ‖L‖ | Prediction 0.01·√((m + n)/(mn)) | ‖A − L‖ / ‖L‖ |
|---|---:|---:|---:|
| 60 × 40 | 2.01e-03 | 2.04e-03 | 4.28e-03 |
| 120 × 80 | 1.48e-03 | 1.44e-03 | 4.78e-03 |
| 480 × 320 | 7.33e-04 | 7.22e-04 | 4.50e-03 |
| 1200 × 800 | 4.56e-04 | 4.56e-04 | 4.49e-03 |

The log–log slope is −0.50, so the error shrinks like 1/√m.

![Simulation error against size](figures/sim_error_vs_size.png)

**Slow convergence (RQ2).** Each step of power iteration multiplies the error by about (σᵢ₊₁/σᵢ)². In the k = 8 stress test, σ₆, σ₇ and σ₈ come from noise and are almost equal (σ₉/σ₈ ≈ 0.99). So v₈ needs about 1,900 iterations, while v₁, …, v₅ need at most about 250.

**Small example.** For A = [[3, 0], [4, 5]], the eigenvalues of AᵀA are 45 and 5, so the singular values are 3√5 and √5. The exact rank-1 approximation is [[3/2, 3/2], [9/2, 9/2]], and its squared error is exactly 5 = σ₂².

**Storage vs. quality (RQ1).** A rank-k approximation stores k(m + n + 1) numbers, out of mn = 786,264 for the original image.

| k | Energy kept | Relative error | Storage / mn |
|---:|---:|---:|---:|
| 2 (95% energy) | 95.69% | 20.75% | 0.46% |
| 5 | 97.74% | 15.03% | 1.15% |
| 20 | 99.17% | 9.09% | 4.61% |
| 50 | 99.54% | 6.75% | 11.52% |

The 95% energy rule gives only k = 2 (and 99% energy needs k = 16), but the k = 2 image is still blurry. The reason is that the mean brightness alone has 86.75% of the energy. Without the mean brightness, 95% energy needs k = 28. We recommend k = 50: it keeps 11.5% of the numbers with 6.75% error, and the image looks clear.

![Energy kept by rank](figures/real_energy.png)

![Real-image reconstructions](figures/real_reconstructions.png)

**Assumptions.** The simulation has a clear gap after σ₅, but the real image does not: its singular values go down slowly. A small total error can still hide large errors at single pixels, so we also look at the images. The image is 724 × 1086, so AᵀA is 1086 × 1086 with rank at most 724, which makes it singular. This is not a problem, because power iteration only finds the largest eigenvalues.

![Assumption checks](figures/assumption_checks.png)

**Baseline (RQ3).** The baseline shrinks the image by averaging and enlarges it back, using the same number of stored values as the SVD.

| k | Storage / mn | SVD error | Baseline error |
|---:|---:|---:|---:|
| 5 | 1.2% | 15.0% | 8.9% |
| 20 | 4.6% | 9.1% | 7.2% |
| 50 | 11.5% | 6.8% | 6.3% |
| 100 | 23.0% | 5.3% | 5.5% |

The baseline wins below about 19% storage, and the SVD wins above that. This does not contradict Eckart–Young, which compares matrices of the same rank, not the same storage: at the storage of k = 5, the baseline image has rank up to 78.

![SVD vs downsampling](figures/baseline_error_vs_storage.png)

**Uncertainty (RQ4).** Over 200 seeds, the rank-5 error ‖A₅ − L‖ / ‖L‖ has mean 1.438 × 10⁻³ and SD 7.3 × 10⁻⁵. The 95% confidence interval for the mean is [1.428, 1.448] × 10⁻³, and it contains our prediction 1.443 × 10⁻³.

![Error over 200 seeds](figures/probability_error_distribution.png)

## Project structure

```text
.
├── data/photo.jpeg               # AI-generated image (see Dataset)
├── figures/                      # every figure, made by the scripts
├── src/
│   ├── config.py                 # all parameters and paths
│   ├── run_all.py                # runs every script in order
│   ├── methods.py                # from-scratch SVD, one function per algorithm step
│   ├── simulate.py               # simulation with a known answer
│   ├── verify.py                 # comparison and sign-alignment helpers
│   ├── image_analysis.py         # data exploration and load_image()
│   ├── test_methods.py           # tests of each function in methods.py
│   ├── small_example.py          # the 2 x 2 example, step by step
│   ├── check_simulation.py       # simulation test
│   ├── run_real.py               # real image and library comparison
│   ├── check_assumptions.py      # assumption checks
│   ├── baseline.py               # SVD vs downsampling at the same storage
│   ├── probability.py            # error distribution over 200 seeds
│   ├── demo.py                   # live demo with a slider for k
│   └── simulation.py             # Iteration 2 check (kept for reference only)
├── docs/                         # reports (PDF) and project plans (Excel)
├── requirements.txt
└── README.md
```

## Team contributions

- **Wan Chi Kao:** the from-scratch SVD (`methods.py`, `test_methods.py`), the simulation test and stress test (`check_simulation.py`), and the code structure (`config.py`, `run_all.py`). Project leader for Iteration 3.
- **Chengyuan Liu:** the small example, the real-image analysis and the assumption checks (`small_example.py`, `run_real.py`, `check_assumptions.py`, `verify.py`), the baseline comparison, the uncertainty study and the demo (`baseline.py`, `probability.py`, `demo.py`). Project leader for Iteration 2.

## Reports

- [Final technical report](docs/final_report.pdf)
- [Iteration 2 report](docs/iteration2.pdf)
- [Iteration 3 report](docs/Iteration3.pdf)
- Project plans: [Iteration 2](docs/Iteration2_Project_Plan.xlsx), [Iteration 3](docs/Iteration3_Project_Plan.xlsx)
