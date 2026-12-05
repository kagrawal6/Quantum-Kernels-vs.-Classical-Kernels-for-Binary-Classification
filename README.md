# Classical vs. Quantum Kernels for Binary Classification and Their Practicality

18-619 Introduction to Quantum Computing, final project (Fall 2026).
Steve Cho, Kushal Agrawal, Collin Shen, Shunzhe (Jerry) Yang, Prateek Tandon

We compare four models on the same binary classification tasks, under identical splits, preprocessing, tuning and five random seeds:

- **Linear SVM**
- **RBF SVM**
- **Neural network (MLP)**, a non-kernel baseline
- **Quantum kernel SVM (QSVM)**: data are encoded into quantum states with a Z/ZZ feature map, the kernel is the fidelity between two states (Havlíček et al. [3]), and a classical SVM is trained on it

Datasets: Breast Cancer Wisconsin [2] and MNIST digits 3 vs 5 [1], reduced with PCA to 2–8 features (one qubit per feature).

## Setup

Python 3.11+ recommended.

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Data are downloaded automatically on first use: Breast Cancer ships with scikit-learn, and MNIST is fetched from OpenML and cached as `data/raw/mnist_3v5.npz`.

The simulator experiments need no credentials. Only the hardware run (`scripts/run_hardware.py`) needs AWS credentials; see [HARDWARE.md](HARDWARE.md). Never commit keys.

## Reproduce the results

Run everything from the repository root. Every sweep appends to its CSV and skips runs already present, so an interrupted sweep can simply be restarted.

```bash
# 0. Sanity checks (optional)
python scripts/check_data.py                     # data pipeline + PCA variance table
python scripts/check_kernels.py                  # kernels match sklearn / direct statevector overlaps

# 1. Experiments (all models x both datasets x 5 seeds)
python scripts/run_experiment.py --sweep baseline     # -> results/baseline.csv
python scripts/run_experiment.py --sweep features     # -> results/features.csv
python scripts/run_experiment.py --sweep train_size   # -> results/train_size.csv
python scripts/run_experiment.py --sweep params       # -> results/params.csv (bandwidth, feature map, reps, entanglement, RBF gamma)
python scripts/run_experiment.py --sweep shots        # -> results/shots.csv
python scripts/summarize.py results/baseline.csv      # mean ± std over seeds

# 2. Figures (results/*.csv -> figures/*.png)
python scripts/plot_qsvm_results.py
python scripts/plot_classical_results.py
```

Quick test: add `--seeds 0 --datasets breast_cancer` to any sweep. `--dry-run` lists the runs without running them.

### Where each report item comes from

| Report item | Data | Script |
|---|---|---|
| Table: baseline comparison | `results/baseline.csv` | `run_experiment.py --sweep baseline`, `summarize.py` |
| Fig: bandwidth and kernel concentration | `results/params.csv` | `plot_qsvm_results.py` → `qsvm_bandwidth.png` |
| Feature map, entanglement, repetitions | `results/params.csv` | `run_experiment.py --sweep params` |
| Fig: shots | `results/shots.csv` | `plot_qsvm_results.py` → `qsvm_shots.png` |
| Fig: features and training size | `results/features.csv`, `results/train_size.csv` | `plot_classical_results.py` → `compare_features.png`, `compare_train_size.png` |
| Fig: decision boundaries | computed on the fly | `plot_classical_results.py` → `compare_decision_boundaries.png` |
| Fig: computation time | `results/train_size.csv`, `results/features.csv` | `plot_qsvm_results.py` → `timing.png` |
| Fig: circuits and cloud cost | device prices in `configs/default.yaml` (`hardware:`) | `plot_qsvm_results.py` → `qsvm_hardware_cost.png` |
| Fig: hardware kernel vs exact | `results/hardware/Cepheus-1-108Q_*/` | `run_hardware.py --submit` → `kernel_vs_exact.png` |
| Choice of PCA | printed table | `compare_reduction.py` |
| Choice of bandwidth 0.05 | validation split only (test set untouched) | `pick_bandwidth.py`; extended study in `bandwidth_study.py` |

Machine used for all timings: Apple M5 Pro, 24 GB memory (details in `results/machine.txt`).

## Repository layout

```
README.md            this file
EXPERIMENTS.md       measurement spec: metrics, defaults, sweeps, CSV columns
HARDWARE.md          how to run on AWS Braket safely (spending caps)
requirements.txt     Python dependencies
configs/             shared defaults and sweep values (default.yaml)
data/                datasets (downloaded on first use) + split rules
src/
  data/              load, split, PCA, scale to [0, pi]
  classical/         linear + RBF kernels, MLP
  quantum/           Z/ZZ feature maps, fidelity kernels (exact + shot noise), hardware run, cost counts
  evaluation/        metrics, timers, models, sweep runner
scripts/             command-line entry points (see scripts/README.md)
results/             experiment CSVs and the hardware run
figures/             plots
```

Interfaces between the `src/` parts are described in [src/README.md](src/README.md). A kernel is just `kernel(XA, XB=None, **params) -> matrix`; the evaluation harness does everything else, identically for every model.

# AI Acknowledgement
We used Claude and ChatGPT to debug and set up the scripts needed to run the list of experiments that we proposed. They helped
us format the scripts, such that appropriate actions are taken. They also explained what libraries can be used to do certain operations and to generate figures.

## References

1. Y. LeCun, C. Cortes, and C. J. C. Burges, "MNIST handwritten digit database," 2010.
2. W. Wolberg, O. Mangasarian, N. Street, and W. Street, "Breast Cancer Wisconsin (Diagnostic)," UCI Machine Learning Repository, 1993. https://doi.org/10.24432/C5DW2B
3. V. Havlíček et al., "Supervised learning with quantum-enhanced feature spaces," *Nature*, vol. 567, pp. 209–212, 2019. https://doi.org/10.1038/s41586-019-0980-2
4. S. Thanasilp, S. Wang, M. Cerezo, and Z. Holmes, "Exponential concentration in quantum kernel methods," *Nature Communications*, vol. 15, 2024. https://doi.org/10.1038/s41467-024-49287-w
