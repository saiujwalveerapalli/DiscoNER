# Variational Quantum Classifier vs. Classical Baselines

**Com S 434/534 (Intro to Quantum Computing), Fall 2026 · Solo course project · Sai Ujwal Veerapalli**

A small parameterized quantum circuit (variational quantum classifier, VQC) is trained to classify
simple binary datasets using PennyLane. Its accuracy and training behavior are compared with
classical models of similar size.

## Project files

| File | What it does |
|---|---|
| `data.py` | Loads the three datasets and scales features to [0, π] (rotation angles) |
| `models.py` | The VQC model and the classical baselines |
| `run_experiments.py` | Runs all experiments and saves tables and figures to `results/` |
| `vqc_iris.py` | The original simple demo (Iris only), still works |
| `requirements.txt` | Python packages needed |

## How to run (Mac)

```bash
source .venv/bin/activate
pip install -r requirements.txt        # only needed once (adds pandas)
python run_experiments.py --quick      # fast check, about 1 minute
python run_experiments.py              # full run, about 10-20 minutes
```

## The quantum model

- **Encoding:** each feature becomes an RX rotation angle on one of 4 qubits (angle embedding).
  Datasets with 2 features repeat them: [x1, x2, x1, x2].
- **Trainable circuit:** `StronglyEntanglingLayers`, i.e. 3 trainable rotations per qubit per layer,
  followed by a ring of CNOT gates that entangles the qubits.
- **Data re-uploading:** the input is encoded again before each layer, which makes the model more expressive.
- **Output:** expectation value ⟨Z⟩ on qubit 0 plus a trainable bias. Positive means class 1, negative means class 0.
- **Training:** mean squared error loss, Adam optimizer (step size 0.1), batch size 10, 30 epochs.
  Gradients are computed by automatic differentiation of the simulated circuit.
- **Size:** 2 layers × 4 qubits × 3 angles + 1 bias = **25 parameters**.

## Classical baselines

- **MLP (matched size):** one hidden layer, with the number of hidden units chosen so the total
  parameter count is about 25. This is the main fair comparison.
- **Logistic regression:** a linear model with very few parameters.
- **SVM (RBF kernel):** a strong classical reference. It is not size-matched, since its size grows with the data.

## Datasets

| Dataset | Samples | Features | Why it is included |
|---|---|---|---|
| Iris (versicolor vs virginica) | 100 | 4 | Real data, almost linearly separable |
| Moons | 200 | 2 | Curved boundary, noisy |
| Circles | 200 | 2 | One class inside the other; no straight line can separate them |

All datasets use a 70/30 stratified train/test split. Scaling is fitted on the training set only.

## Experiments

1. **Main comparison:** all models on all datasets, over 5 random seeds (mean ± std).
2. **Depth study:** VQC with 1–5 layers on Moons, with and without data re-uploading.
3. **Shot noise:** a real quantum computer estimates ⟨Z⟩ from a finite number of measurements (shots).
   We evaluate the trained VQC with 10 to 5000 shots, to see how much accuracy is lost.

## Outputs (`results/`)

| File | Content |
|---|---|
| `summary.md` | All result tables, ready to copy into the report |
| `fig1_accuracy_comparison.png` | Bar chart of test accuracy, all models and datasets |
| `fig2_training_curves.png` | VQC loss and accuracy per epoch (training behavior) |
| `fig3_decision_boundaries.png` | Decision regions of VQC, MLP, and logistic regression on Moons and Circles |
| `fig4_depth_study.png` | Accuracy vs number of layers |
| `fig5_shot_noise.png` | Accuracy vs number of shots |
| `exp*_*.csv` | Raw numbers for every run |

## Limitations

- All circuits run on a noiseless simulator. Shot noise is studied, but hardware noise (gate errors, decoherence) is not.
- The datasets are small and low-dimensional, so they cannot show a quantum advantage. The goal is
  to compare behavior at equal size, not to claim one.
- Results depend on random initialization, which is why every experiment is repeated over several seeds.
