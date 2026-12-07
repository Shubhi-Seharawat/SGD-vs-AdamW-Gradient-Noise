# SGD vs. AdamW: Understanding the Effect of Batch Size on Gradient Noise, Optimization, and Memory Usage

**Contents:** [About](#1-about-the-project) · [Objectives](#2-project-objectives) · [Setup](#3-experimental-setup) · [Hypotheses](#4-research-hypotheses) · [Roadmap](#5-project-roadmap) · [Step 4](#6-step-4-training-results) · [Step 5](#7-step-5-gradient-noise-results) · [Step 6](#8-step-6-gpu-memory-results) · [Step 7](#9-step-7-combined-analysis) · [Step 8](#10-step-8-final-technical-report) · [Repository guide](#11-repository-guide) · [Reproducing](#12-reproducing-the-experiments)

## 1. About the Project

We use CIFAR-10 and ResNet-18 to study how batch size affects training with two optimizers: SGD with momentum and AdamW.

Our main research question is:

**How does batch size affect gradient noise, and do SGD with momentum and AdamW respond differently to changes in batch size?**

All measurement and analysis steps are complete: the training sweep (Step 4), the direct gradient-noise measurement (Step 5), the GPU memory measurement (Step 6), the combined analysis (Step 7) and the final technical report (Step 8). The final presentation is prepared separately by the team.

**Key findings**

- **Gradient noise (H1):** at fixed weights, gradient variance falls as `1/B`. The fitted exponents were −1.004 (untrained), −0.972 (SGD-trained) and −0.997 (AdamW-trained), and every 95% interval contains −1.
- **Optimizer differences (H2):** both optimizers lose about 10 percentage points of accuracy from B=32 to B=512, but SGD's accuracy varies far more with the learning rate (16.48 vs 6.28 pp), and AdamW-trained weights have about 7.5× lower gradient variance.
- **Memory (H3):** AdamW uses exactly 2.00× the optimizer-state memory of SGD at every batch size (85.25 vs 42.63 MiB).

## 2. Project Objectives

- Compare training loss, validation loss, and accuracy across batch sizes and learning rates.
- Measure how mini-batch gradient variance and standard deviation change as batch size increases.
- Compare the GPU memory used by SGD with momentum and AdamW during a training update.

## 3. Experimental Setup

| Setting | Step 4: Training experiments | Step 5: Gradient noise | Step 6: GPU memory measurement |
|---|---|---|---|
| Dataset | CIFAR-10 | CIFAR-10 | CIFAR-10 |
| Model | ResNet-18 adapted for 32 × 32 images | Same architecture | Same architecture |
| Framework | PyTorch | PyTorch 2.15.0 | PyTorch 2.6.0+cu124 |
| Environment | Google Colab GPU, then Apple Silicon Mac (MPS) | Apple Silicon GPU (MPS) | NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB, CUDA build 12.4 |
| Batch sizes | 32, 64, 128, 256, 512 | 32, 64, 128, 256, 512 | 32, 64, 128, 256, 512 |
| SGD settings | Learning rates: 0.001, 0.01, 0.1 | Learning rate: 0.01; momentum: 0.9 | Learning rate: 0.01; momentum: 0.9 |
| AdamW settings | Learning rates: 0.0001, 0.001, 0.01 | Learning rate: 0.001; weight decay: 0.01 | Learning rate: 0.001; weight decay: 0.01 |
| Work per configuration | 10 training epochs | Two reference models (10 epochs, batch 128); 100 mini-batches per batch size at 3 sets of fixed weights | One warm-up update and one measured update |
| Random seed | 42 | 42 | 42 |

## 4. Research Hypotheses

**H1 — Effect of batch size on gradient noise.** At fixed model weights, we expect gradient variance to decrease approximately as `1/B`, where `B` is the batch size. We expect gradient standard deviation to decrease approximately as `1/√B`. **Supported:** the fitted exponents were −1.004, −0.972 and −0.997, and every 95% interval contains −1.

**H2 — Differences between optimizers.** We expect SGD with momentum and AdamW to respond differently to changes in gradient noise. **Supported:** both lose about 10 percentage points from B=32 to B=512, but SGD's accuracy varies far more with the learning rate (16.48 vs 6.28 pp), and AdamW-trained weights have about 7.5× lower gradient variance.

**H3 — Memory requirements.** We expect AdamW to use more optimizer-state memory because it stores running estimates of both the gradients and their squared values. **Supported:** AdamW uses exactly 2.00× the optimizer-state memory of SGD at every batch size.

## 5. Project Roadmap

| Step | Work | Status |
|---|---|---|
| 1 | Set up CIFAR-10, ResNet-18, and the training loop | Completed |
| 2 | Verify that SGD with momentum and AdamW both work | Completed |
| 3 | Document the theory, hypotheses, metrics, and methodology | Completed |
| 4 | Run the batch-size and learning-rate experiments | Completed |
| 5 | Measure gradient noise at fixed trained weights | Completed |
| 6 | Measure optimizer-state and peak training memory | Completed |
| 7 | Analyze and compare the training, gradient-noise, and memory results | Completed |
| 8 | Prepare the final report and presentation | Report completed; presentation prepared by the team |

## 6. Step 4: Training Results

We completed **30 training configurations**: 2 optimizers × 5 batch sizes × 3 learning rates. Each configuration ran for 10 epochs, giving **300 epoch records** in the [final training results](results/final_experiment_results.csv).

We used 45,000 images for training and 5,000 for validation. The CSV records training loss, training accuracy, validation loss, validation accuracy, and time per epoch. We used validation accuracy to compare configurations and kept the test set separate from learning-rate selection.

All 30 checkpoints were verified during the original training run. The checkpoint files were excluded from GitHub and were not available afterwards, so Step 5 retrained two reference checkpoints with the same settings (see Section 7).

## 7. Step 5: Gradient-Noise Results

We retrained two reference models with the Step 4 settings (SGD lr 0.01 and AdamW lr 0.001, batch size 128, 10 epochs) because the original checkpoints were unavailable. At three sets of fixed weights (untrained, SGD-trained, AdamW-trained) we computed the exact full gradient over all 45,000 training images and the gradient of 100 random mini-batches at each batch size. Gradient variance is the mean squared distance between the mini-batch gradient and the full gradient.

| Weights | Fitted variance exponent k | 95% CI | Variance at B=32 | Variance at B=512 |
|---|---:|---|---:|---:|
| Untrained | −1.004 | −1.015 to −0.992 | 84.39 | 5.27 |
| SGD-trained | −0.972 | −1.012 to −0.936 | 123.30 | 8.61 |
| AdamW-trained | −0.997 | −1.037 to −0.960 | 16.38 | 1.04 |

Theory predicts k = −1. The reference models reached 82.49% (SGD) and 83.63% (AdamW) test accuracy on the 10,000 test images.

![Gradient variance and standard deviation at fixed weights](graphs/step5_gradient_noise.png)

[Gradient-noise results](results/gradient_noise_results.csv) · [Fitted exponents](results/gradient_noise_fit.csv) · [Reference training](results/step5_reference_training.csv) · [Test accuracy](results/step5_test_accuracy.csv) · [Method](docs/step5_gradient_noise_method.md)

## 8. Step 6: GPU Memory Results

We measured two quantities in **MiB** (`1 MiB = 1,048,576 bytes`):

- **Optimizer-state memory** is the GPU memory used by tensors that the optimizer keeps between updates. SGD stores a momentum buffer. AdamW stores two running estimates per parameter.
- **Peak training memory** is the highest GPU tensor memory allocated by PyTorch during the measured training update. It already includes optimizer-state memory.

| Batch size | SGD state (MiB) | AdamW state (MiB) | SGD peak (MiB) | AdamW peak (MiB) |
|---:|---:|---:|---:|---:|
| 32 | 42.63 | 85.25 | 288.37 | 328.24 |
| 64 | 42.63 | 85.25 | 426.87 | 471.62 |
| 128 | 42.63 | 85.25 | 710.87 | 755.12 |
| 256 | 42.63 | 85.25 | 1293.62 | 1337.12 |
| 512 | 42.63 | 85.25 | 2464.62 | 2509.12 |

All **10 configurations** completed on the 4 GB GPU. Optimizer-state memory stayed constant across batch sizes because the number of model parameters stayed the same. AdamW used about **twice the optimizer-state memory** of SGD with momentum.

Peak training memory increased with batch size for both optimizers. At batch size 512, SGD peaked at **2464.62 MiB** and AdamW peaked at **2509.12 MiB**, a difference of **44.50 MiB**.

![Optimizer-state and peak training memory across five batch sizes](graphs/step6_memory_comparison.png)

[View the memory results CSV](results/memory_results.csv) · [Read the measurement method](docs/step6_memory_measurement.md)

## 9. Step 7: Combined Analysis

The [combined table](results/final_comparison_table.csv) joins, for each optimizer and batch size, the best learning rate from Step 4, the gradient noise at that optimizer's trained weights from Step 5 and the memory from Step 6. All three hypotheses were supported under decision rules fixed before the results were read ([hypothesis summary](results/step7_hypothesis_summary.csv)).

![Summary of Steps 4–6](graphs/step7_summary_dashboard.png)

[Written analysis](docs/step7_results_analysis.md) · [Training performance plot](graphs/step7_training_performance.png) · [Noise vs accuracy plot](graphs/step7_noise_and_accuracy.png)

## 10. Step 8: Final Technical Report

The [final technical report](docs/final_technical_report.pdf) follows the IEEE conference format. Its LaTeX source is in [docs/final_technical_report_source/](docs/final_technical_report_source/).

## 11. Repository Guide

| File or folder | What it contains |
|---|---|
| [Experiment configuration](configs/experiment_config.json) | Settings used in the training experiments |
| [Initial training notebook](notebooks/01_training_setup.ipynb) | Dataset preparation, model setup, optimizer checks, pilot runs, and initial training runs |
| [Continued training notebook](notebooks/01_training_setup_Backup.ipynb) | Training recovery, remaining configurations, and verification of all 30 runs |
| [Step 5 gradient-noise notebook](notebooks/gradient_noise.ipynb) | Reference training, gradient-noise measurement, plots, method note and test-set evaluation |
| [Step 6 memory notebook](notebooks/step6_memory_measurement_.ipynb) | GPU setup, measurement code, results table, and plots |
| [Step 7 analysis notebook](notebooks/combined_analysis.ipynb) | Combined table, hypothesis tests, final plots and written analysis |
| [Theory and methodology](docs/step3_theory_and_methodology.md) | Research hypotheses and experiment design |
| [Step 4 experiment summary](docs/step4_experiment_summary.md) | Summary of the completed training experiments |
| [Step 5 measurement method](docs/step5_gradient_noise_method.md) | Checkpoints, sampling, estimator and limitations of the gradient-noise measurement |
| [Step 6 measurement method](docs/step6_memory_measurement.md) | Hardware, software, and definitions of the two memory measurements |
| [Step 7 results analysis](docs/step7_results_analysis.md) | Combined results, hypothesis verdicts, unexpected findings and limitations |
| [Final technical report](docs/final_technical_report.pdf) | IEEE-format report (source in `docs/final_technical_report_source/`) |
| [Results](results/) | Final training results, earlier training logs, and Step 6 memory measurements |
| [Graphs](graphs/) | Saved figures, including the Step 6 memory comparison |
| [Evidence](evidence/) | Screenshots of the setup, experiment outputs, and plots |

## 12. Reproducing the Experiments

### Step 5: Gradient noise

Open [`notebooks/gradient_noise.ipynb`](notebooks/gradient_noise.ipynb) with a PyTorch kernel (CUDA, Apple Silicon MPS or CPU). Set `QUICK_TEST = True` for a five-minute check run, then `False` for the full run (about 45 minutes on an Apple Silicon GPU). CIFAR-10 downloads into `data/` and checkpoints save to `checkpoints/`; both are excluded by `.gitignore`.

### Step 6: GPU memory

1. Open [`notebooks/step6_memory_measurement_.ipynb`](notebooks/step6_memory_measurement_.ipynb) inside the extracted project folder.
2. Select a Python kernel with CUDA-enabled PyTorch and run the cells in order. The first cell locates the project using `results/final_experiment_results.csv` and prints the GPU details.
3. The notebook loads CIFAR-10, selects the same images for both optimizers, and initializes a fresh ResNet-18 for each configuration. No trained checkpoint is required for this measurement.
4. The first training update creates the optimizer state. The notebook counts its GPU tensors, clears the gradients, and resets the peak-memory counter before the second update.
5. The notebook saves the measurements to `results/memory_results.csv`, the graph to `graphs/step6_memory_comparison.png`, and the method note to `docs/step6_memory_measurement.md`.

The reported peak covers GPU tensor memory allocated by PyTorch during one update after warm-up. It excludes unused allocator cache and GPU memory used outside PyTorch.

### Step 7: Combined analysis

Open [`notebooks/combined_analysis.ipynb`](notebooks/combined_analysis.ipynb) and run all cells. It reads the saved CSVs only and runs on the CPU in under a minute.
