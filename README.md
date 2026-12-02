# SGD vs. AdamW: Understanding the Effect of Batch Size on Gradient Noise, Optimization, and Memory Usage

## 1. About the Project

We use CIFAR-10 and ResNet-18 to study how batch size affects training with two optimizers: SGD with momentum and AdamW.

Our main research question is:

**How does batch size affect gradient noise, and do SGD with momentum and AdamW respond differently to changes in batch size?**

We have completed the training experiments and GPU memory measurements. Direct gradient-noise measurement is still pending.

## 2. Project Objectives

- Compare training loss, validation loss, and accuracy across batch sizes and learning rates.
- Measure how mini-batch gradient variance and standard deviation change as batch size increases.
- Compare the GPU memory used by SGD with momentum and AdamW during a training update.

## 3. Experimental Setup

| Setting | Step 4: Training experiments | Step 6: GPU memory measurement |
|---|---|---|
| Dataset | CIFAR-10 | CIFAR-10 |
| Model | ResNet-18 adapted for 32 × 32 images | Same architecture |
| Framework | PyTorch | PyTorch 2.6.0+cu124 |
| Environment | Google Colab | NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB, CUDA build 12.4 |
| Batch sizes | 32, 64, 128, 256, 512 | 32, 64, 128, 256, 512 |
| SGD settings | Learning rates: 0.001, 0.01, 0.1 | Learning rate: 0.01; momentum: 0.9 |
| AdamW settings | Learning rates: 0.0001, 0.001, 0.01 | Learning rate: 0.001; weight decay: 0.01 |
| Work per configuration | 10 training epochs | One warm-up update and one measured update |
| Random seed | 42 | 42 |

## 4. Research Hypotheses

**H1 — Effect of batch size on gradient noise.** At fixed model weights, we expect gradient variance to decrease approximately as `1/B`, where `B` is the batch size. We expect gradient standard deviation to decrease approximately as `1/√B`. Step 5 will test this hypothesis.

**H2 — Differences between optimizers.** We expect SGD with momentum and AdamW to respond differently to changes in gradient noise. The training results are available, but we still need direct gradient measurements to examine this relationship.

**H3 — Memory requirements.** We expect AdamW to use more optimizer-state memory because it stores running estimates of both the gradients and their squared values. The Step 6 measurements support this hypothesis for our model and settings.

## 5. Project Roadmap

| Step | Work | Status |
|---|---|---|
| 1 | Set up CIFAR-10, ResNet-18, and the training loop | Completed |
| 2 | Verify that SGD with momentum and AdamW both work | Completed |
| 3 | Document the theory, hypotheses, metrics, and methodology | Completed |
| 4 | Run the batch-size and learning-rate experiments | Completed |
| 5 | Measure gradient noise at fixed trained weights | Pending |
| 6 | Measure optimizer-state and peak training memory | Completed |
| 7 | Analyze and compare the training, gradient-noise, and memory results | Pending |
| 8 | Prepare the final report and presentation | Pending |

## 6. Step 4: Training Results

We completed **30 training configurations**: 2 optimizers × 5 batch sizes × 3 learning rates. Each configuration ran for 10 epochs, giving **300 epoch records** in the [final training results](results/final_experiment_results.csv).

We used 45,000 images for training and 5,000 for validation. The CSV records training loss, training accuracy, validation loss, validation accuracy, and time per epoch. We used validation accuracy to compare configurations and kept the test set separate from learning-rate selection.

All 30 checkpoints were verified during the original training run. The checkpoint files were excluded from GitHub and are currently unavailable to the team. Step 5 requires fixed trained weights to calculate gradients. The saved CSV contains the training metrics only.

## 7. Step 6: GPU Memory Results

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

## 8. Repository Guide

| File or folder | What it contains |
|---|---|
| [Experiment configuration](configs/experiment_config.json) | Settings used in the training experiments |
| [Initial training notebook](notebooks/01_training_setup.ipynb) | Dataset preparation, model setup, optimizer checks, pilot runs, and initial training runs |
| [Continued training notebook](notebooks/01_training_setup_Backup.ipynb) | Training recovery, remaining configurations, and verification of all 30 runs |
| [Step 6 memory notebook](notebooks/step6_memory_measurement.ipynb) | GPU setup, measurement code, results table, and plots |
| [Theory and methodology](docs/step3_theory_and_methodology.md) | Research hypotheses and experiment design |
| [Step 4 experiment summary](docs/step4_experiment_summary.md) | Summary of the completed training experiments |
| [Step 6 measurement method](docs/step6_memory_measurement.md) | Hardware, software, and definitions of the two memory measurements |
| [Results](results/) | Final training results, earlier training logs, and Step 6 memory measurements |
| [Graphs](graphs/) | Saved figures, including the Step 6 memory comparison |
| [Evidence](evidence/) | Screenshots of the setup, experiment outputs, and plots |

## 9. Reproducing Step 6

1. Open [`notebooks/step6_memory_measurement.ipynb`](notebooks/step6_memory_measurement.ipynb) inside the extracted project folder.
2. Select a Python kernel with CUDA-enabled PyTorch and run the cells in order. The first cell locates the project using `results/final_experiment_results.csv` and prints the GPU details.
3. The notebook loads CIFAR-10, selects the same images for both optimizers, and initializes a fresh ResNet-18 for each configuration. No trained checkpoint is required for this measurement.
4. The first training update creates the optimizer state. The notebook counts its GPU tensors, clears the gradients, and resets the peak-memory counter before the second update.
5. The notebook saves the measurements to `results/memory_results.csv`, the graph to `graphs/step6_memory_comparison.png`, and the method note to `docs/step6_memory_measurement.md`.

The reported peak covers GPU tensor memory allocated by PyTorch during one update after warm-up. It excludes unused allocator cache and GPU memory used outside PyTorch.

## 10. Remaining Work

1. **Step 5:** Obtain or recreate trained checkpoints, document their origin, and measure gradient variance and standard deviation across the five batch sizes.
2. **Step 7:** Compare the gradient-noise measurements with training performance and GPU memory usage. Explain which hypotheses the results support and where the measurements have limitations.
3. **Step 8:** Prepare the technical report and final presentation using the completed analyses.
