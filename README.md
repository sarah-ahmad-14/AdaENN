# AdaENN
A ridge-weighted adaptive elastic-net trained by proximal gradient in a neural-network framework with prediction–parsimony tuning for sparse high-dimensional regression.
This repository provides the experimental configurations, hyperparameter search grids, deterministic pseudorandom number generator (PRNG) seed protocols, and dataset.

## Reproducibility Specifications
- **Base PRNG Seed:** `6142` (`NumPy` and `PyTorch`)
- **Simulation Seed Offset:** `6142 + m + 100p` for replicate $m \in \{1, \dots, M\}$ and dimensionality $p$
- **Environment:** Python 3.13.16, NumPy 2.1.3, scikit-learn 1.6.1, PyTorch 2.11.0+cpu
- **Dataset:** UCI Online News Popularity Dataset (`https://archive.ics.uci.edu/dataset/332/online+news+popularity`)

## Repository Contents
- `algorithm/adaenn_algorithm.tex` — LaTeX pseudocode for the AdaENN training and tuning procedure (Algorithm 1).
- `data/online_news_popularity.zip` — Benchmark dataset archive (excluding non-predictive `url` and `timedelta` columns during preprocessing).
