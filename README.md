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

For our experiments, we are using the CIFAR-10 dataset and a ResNet-18 model. We will train the model using two different optimizers and test how they perform with different batch sizes and learning rates.

| Component | Configuration |
|---|---|
| Dataset | CIFAR-10 |
| Model | ResNet-18 |
| Framework | PyTorch |
| Optimizers | SGD with momentum and AdamW |
| Batch sizes | 32, 64, 128, 256, 512 |
| Learning rates | Three settings per optimizer |
| Epochs | 10 per configuration |
| Random seed | 42 |
| Execution environment | Google Colab |

We have planned 30 different experimental configurations:

**2 optimizers × 5 batch sizes × 3 learning rates = 30 configurations.**

Each configuration will be trained for 10 epochs, giving us a total of 300 planned training epochs.

## 4. Research Hypotheses

Before running the complete experiments, we have identified a few expectations that we want to investigate.

**H1 — Effect of batch size**

We expect gradient variance to decrease as batch size increases. Under comparable sampling conditions, the variance is expected to scale approximately as 1/B, while the standard deviation is expected to scale as 1/√B.

**H2 — Differences between optimizers**

We expect SGD with momentum and AdamW to respond differently to changes in gradient noise. The experiments will help us understand whether one optimizer is more affected by batch-size changes than the other.

**H3 — Memory requirements**

We expect AdamW to require more optimizer-state memory than SGD with momentum because it maintains additional estimates of the gradients and their squared values.

These are our initial hypotheses. We will use the experimental results to determine whether they are supported.

## 5. Project Roadmap and Current Progress

We have divided the project into different stages so that we can build the training setup first and then move on to the analysis.

| Step | Work | Current Status |
|---|---|---|
| 1 | Set up CIFAR-10 and ResNet-18 for training | Implemented |
| 2 | Verify that both optimizers work correctly | Initial experiments completed |
| 3 | Document the theory, hypotheses, metrics, and methodology | Documentation prepared |
| 4 | Run experiments across batch sizes and learning rates | In progress |
| 5 | Measure gradient noise | Planned |
| 6 | Measure memory usage | Planned |
| 7 | Analyze and compare the results | Planned |
| 8 | Prepare the final report and presentation | Planned |

### Training Progress So Far

At our latest verified checkpoint:

- We have completed 7 out of the planned 30 configurations.
- This represents 70 out of 300 planned training epochs.
- Our earlier backup contains the results and checkpoints for the first 5 configurations (50 epochs).
- The latest notebook shows the completion of Configuration 7.

The updated CSV containing all 70 completed epochs, along with the latest checkpoints, still needs to be recovered and added to the repository.

The full training experiment is therefore still in progress.

## 6. Metrics We Will Use

To compare the optimizers and understand their behavior, we plan to track the following metrics:

- Training loss
- Validation loss
- Training accuracy
- Validation accuracy
- Time taken per epoch
- Gradient variance and standard deviation
- Optimizer-state memory usage
- Peak training memory usage

We will use the validation set to compare configurations and select learning rates. The test set will be kept separate and will not be used for tuning.

## 7. Project Folder Structure

We are keeping the project organized into separate folders so that the notebooks, configurations, documentation, results, and supporting files are easy to find.

```text
SGD_vs_AdamW/
│
├── configs/
│   └── experiment_config.json
│
├── docs/
│   └── step3_theory_and_methodology.md
│
├── evidence/
│   └── screenshots of implementation and experiments
│
├── graphs/
│
├── notebooks/
│   └── 01_training_setup.ipynb
│
├── report/
│
├── results/
│
├── src/
│
└── README.md
```

## 8. Reproducibility and Experimental Controls

An important part of this project is keeping the experiments as consistent as possible. We aim to use the same dataset split, model architecture, preprocessing steps, and training procedure across the different configurations.

We are also maintaining a fixed random seed and recording the experiment settings, training logs, and results. This will help us compare the optimizers fairly and make it easier to reproduce the experiments.

## 9. What Comes Next?

Our next steps are:

1. Complete the remaining training configurations.
2. Recover and organize the complete training results.
3. Measure gradient noise at fixed model weights for different batch sizes.
4. Compare optimizer-state memory and peak training memory.
5. Analyze the results and check whether our initial hypotheses are supported.
6. Combine the findings and prepare the final report and presentation.

## 10. Current Project Status

**This project is currently a work in progress.**

The initial setup, optimizer checks, and methodology documentation have been prepared. We are now working through the full training experiments.

Once the remaining experiments and analysis are complete, we will be able to draw conclusions based on our actual measurements rather than relying only on theoretical expectations.

We will continue updating this repository as the project progresses.