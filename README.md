# SGD vs. AdamW: Understanding the Effect of Batch Size on Gradient Noise, Optimization, and Memory Usage

## 1. About the Project

In this project, we are exploring how batch size affects the training process of deep learning models. We want to understand how changing the batch size influences gradient noise, optimization, and memory usage, and whether two commonly used optimizers, SGD with momentum and AdamW, behave differently under these conditions.

Our main research question is:

**How does batch size affect gradient noise, and do SGD with momentum and AdamW respond differently to changes in batch size?**

## 2. What We Want to Explore

Through this project, we aim to:

- Understand how batch size affects the variance of mini-batch gradients.
- Compare the performance of SGD with momentum and AdamW under the same experimental conditions.
- Observe differences in training loss, validation accuracy, and convergence.
- Measure gradient noise and see how it changes with batch size.
- Compare the memory requirements of both optimizers during training.

## 3. Experimental Setup

For our experiments, we are using the CIFAR-10 dataset and a ResNet-18 model. We train the model using two different optimizers and test how they perform with different batch sizes and learning rates.

| Component | Configuration |
|---|---|
| Dataset | CIFAR-10 |
| Model | ResNet-18 |
| Framework | PyTorch |
| Optimizers | SGD with momentum and AdamW |
| Batch sizes | 32, 64, 128, 256, 512 |
| SGD learning rates | 0.001, 0.01, 0.1 |
| AdamW learning rates | 0.0001, 0.001, 0.01 |
| Epochs | 10 per configuration |
| Random seed | 42 |
| Execution environment | Google Colab |

We completed 30 experimental configurations:

**2 optimizers × 5 batch sizes × 3 learning rates = 30 configurations.**

Each configuration was trained for 10 epochs, resulting in 300 training epochs in total.

## 4. Research Hypotheses

Before running the experiments, we identified a few expectations that we wanted to investigate.

**H1 — Effect of batch size**

We expect gradient variance to decrease as batch size increases. Under comparable sampling conditions, the variance is expected to scale approximately as 1/B, while the standard deviation is expected to scale as 1/√B.

**H2 — Differences between optimizers**

We expect SGD with momentum and AdamW to respond differently to changes in gradient noise. The experiments will help us understand whether one optimizer is more affected by batch-size changes than the other.

**H3 — Memory requirements**

We expect AdamW to require more optimizer-state memory than SGD with momentum because it maintains additional estimates of the gradients and their squared values.

These are our initial hypotheses. We will use the experimental measurements to determine whether they are supported.

## 5. Project Roadmap and Current Progress

We divided the project into different stages so that we could first build and verify the training setup, then move on to the analysis.

| Step | Work | Current Status |
|---|---|---|
| 1 | Set up CIFAR-10 and ResNet-18 for training | Completed |
| 2 | Verify that both optimizers work correctly | Completed |
| 3 | Document the theory, hypotheses, metrics, and methodology | Completed |
| 4 | Run experiments across batch sizes and learning rates | Completed |
| 5 | Measure gradient noise | Pending |
| 6 | Measure memory usage | Pending |
| 7 | Analyze and compare the results | Pending |
| 8 | Prepare the final report and presentation | Pending |

### Training Progress and Verification

The complete training sweep has now been executed.

- All 30 experimental configurations have been completed.
- Each configuration contains 10 epochs.
- The final results CSV contains 300 records.
- All 30 model checkpoints were verified successfully.
- No missing checkpoints or incorrect epoch counts were found.

The final experiment results are available in:

`results/final_experiment_results.csv`

We have also preserved the earlier experiment records:

- `results/final_experiment_results_before_merge.csv`
- `results/full_experiment_results.csv`

These files are retained to keep a record of the earlier experiment stages.

## 6. Metrics We Will Use

To compare the optimizers and understand their behavior, we track or plan to measure the following metrics:

- Training loss
- Validation loss
- Training accuracy
- Validation accuracy
- Time taken per epoch
- Gradient variance and standard deviation
- Optimizer-state memory usage
- Peak training memory usage

The training results provide the basis for comparing the configurations. Direct gradient-noise and memory measurements are still part of the remaining project work.

The validation set is used to compare configurations and select learning rates. The test set should remain separate and should not be used for tuning.

## 7. Project Folder Structure

The repository is organized into separate folders so that the notebooks, configurations, documentation, results, and supporting files are easy to find.

```text
SGD-vs-AdamW-Gradient-Noise/
│
├── configs/
│   └── experiment_config.json
│
├── docs/
│   ├── step3_theory_and_methodology.md
│   └── step4_experiment_summary.md
│
├── evidence/
│   └── experiment screenshots
│
├── graphs/
│
├── notebooks/
│   ├── 01_training_setup.ipynb
│   └── 01_training_setup_Backup.ipynb
│
├── results/
│   ├── final_experiment_results.csv
│   ├── final_experiment_results_before_merge.csv
│   └── full_experiment_results.csv
│
├── .gitignore
└── README.md
```

The model checkpoints and downloaded CIFAR-10 dataset are large files and are excluded from the normal Git repository through `.gitignore`. They are not included in this folder listing.
### Notebook Guide

We have included two Jupyter notebooks in the `notebooks/` folder because the experiment development and execution work was carried out in multiple stages.

**1. `01_training_setup.ipynb` – Initial Setup and Experiment Development**

This is our original notebook. It contains the initial project setup, CIFAR-10 dataset preparation, ResNet-18 model setup, data preprocessing, training pipeline development, and initial testing of SGD with momentum and AdamW.

It also includes the development of the experiment runner, pilot experiments, validation-based learning-rate selection, and the initial stages of the full experiment execution.

**2. `01_training_setup_Backup.ipynb` – Continued Experiment Execution and Final Verification**

This notebook contains the continued and updated experiment workflow. It includes the setup needed to restore the training environment, dataset and checkpoint recovery, experiment execution, and verification of the remaining configurations.

It also documents the completion checks for all 30 configurations, including the final results CSV and checkpoint verification.

**Why are there two notebooks?**

During the project, the experiment workflow was developed and executed over multiple stages. We kept both notebooks to preserve the original development work as well as the later execution and recovery work, rather than combining or overwriting the earlier notebook.

Both notebooks are part of the project's experiment history and should be referred to when reviewing the complete training workflow.

## 8. Reproducibility and Experimental Controls

An important part of this project is keeping the experiments as consistent as possible. We aim to use the same dataset split, model architecture, preprocessing steps, and training procedure across the different configurations.

We also maintain a fixed random seed and record the experiment settings, training logs, and results. This helps us compare the optimizers fairly and makes it easier to reproduce the experiments.

The final CSV files and experiment configuration are included in the repository. The CIFAR-10 dataset can be obtained separately, and model checkpoints need to be shared separately if the next stage requires access to the saved model weights.

## 9. What Comes Next?

The initial training and documentation stages are complete. The remaining work focuses on measuring and analyzing gradient noise and memory usage.

The next steps are:

1. Measure gradient noise at fixed model weights for different batch sizes.
2. Compare how gradient noise behaves for SGD with momentum and AdamW.
3. Measure optimizer-state memory and peak training memory.
4. Analyze the results and check whether the initial hypotheses are supported.
5. Combine the findings and prepare the final report and presentation.

## 10. Current Project Status

**Steps 1–4 have been completed. Steps 5–8 remain pending.**

The CIFAR-10 and ResNet-18 training setup has been prepared and tested with both optimizers. The complete batch-size and learning-rate experiment sweep has been executed, and the results have been verified.

The theory, methodology, and experiment summary are documented in the `docs/` folder. The final training results and supporting evidence are also being organized for the next stage.

The next stage of the project will focus on direct gradient-noise measurements, memory analysis, and combining the findings into the final report and presentation.

We will continue updating this repository as the project progresses.