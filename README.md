# ML-Based Process Scheduling

Predicting process run times with machine learning to improve CPU scheduling decisions.

Course project for Operating Systems, Kuwait University (Fall 2024/2025).

## Overview

Shortest Job First (SJF) is the scheduling algorithm that minimizes average waiting time, but it needs to know each job's run time in advance, which is rarely available in practice. This project trains regression models to **predict process run times** from job metadata, then feeds those predictions into SJF and compares the results against First Come First Serve (FCFS).

The models are trained on a real grid computing workload trace of about 400,000 jobs. Features include submit time, wait time, CPU time used, memory used, requested time, requested memory, status and user ID.

## Models compared

| Model | Implementation |
|---|---|
| Linear regression | From scratch (NumPy) |
| Linear regression | scikit-learn |
| Neural network | TensorFlow / Keras |
| Decision tree | scikit-learn |
| Random forest | scikit-learn |
| K-nearest neighbors | scikit-learn |
| Support vector regression | scikit-learn |

Separately, `NurealNetworkClass.py` contains a **neural network built from scratch in NumPy**, with its own forward propagation, backpropagation, ReLU activation and MSE/MAE loss functions. It runs as a standalone script and is not part of the main comparison.

Models are evaluated by **mean absolute error (MAE)** on held-out test data, with plots comparing training and test error across all models.

## Scheduling

Predicted run times are passed to the scheduling algorithms in `SchedulingAlgorithms/`:

- **FCFS** (First Come First Serve): baseline
- **SJF** (Shortest Job First): driven by each model's predictions

Results are plotted as turnaround time vs. waiting time for each model.

## Project structure

```
MachineLearningModels/   Data preprocessing, train/test split and all regression models
SchedulingAlgorithms/    FCFS and SJF implementations
PlottingMethods/         Scheduling result plots
submission/              Final course submission
main.py                  Interactive menu: train models, compare them, run scheduling
```

## Running it

Windows:

```
setup.bat    # creates a virtual environment and installs requirements
start.bat    # runs main.py
```

Any platform:

```
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

## Tech

Python, NumPy, pandas, scikit-learn, TensorFlow, Matplotlib
