# Step 3: Theory and Experimental Methodology

## 1. Project Overview

In this project, we are trying to understand how batch size affects gradient noise and model training when using two optimizers: SGD with momentum and AdamW.

For our experiments, we are using the ResNet-18 model with the CIFAR-10 dataset. We will compare both optimizers using different batch sizes and learning rates.

**Research Question:**

Does gradient noise decrease when we increase the batch size, as theory suggests? Also, do SGD with momentum and AdamW behave differently when the amount of gradient noise changes?

## 2. Theoretical Background

### 2.1 Mini-Batch Gradient and Batch Size

During model training, we calculate gradients using a small group of training examples called a mini-batch. These gradients help the model decide how to update its parameters.

Let's understand a few terms:

- B = number of examples in a mini-batch
- g_i = gradient calculated from one training example
- g_B = average gradient calculated from the mini-batch

The mini-batch gradient is calculated as:

**g_B = (1/B) × sum of the gradients of all B examples**

When we increase the batch size, the gradient is calculated using more examples. Because of this, the gradient estimate generally becomes more stable.

According to the theory, under similar and approximately independent sampling conditions:

**Gradient Variance: Var(g_B) ≈ σ² / B**

The standard deviation follows:

**Gradient Standard Deviation: Std(g_B) ≈ σ / √B**

In simple words, larger batch sizes are expected to produce less variation in gradients. This is one of the main ideas we want to study in our project.

### 2.2 SGD with Momentum

SGD stands for Stochastic Gradient Descent. It is an optimization algorithm that updates the model parameters using the calculated gradients.

Its basic update rule is:

**θ(t+1) = θ(t) - η × g(t)**

Here:

- θ represents the model parameters.
- η is the learning rate.
- g(t) is the gradient at the current step.

SGD with momentum also considers previous gradients instead of depending only on the current gradient.

Its update rules are:

**v(t) = β × v(t-1) + g(t)**

**θ(t+1) = θ(t) - η × v(t)**

Here, β is the momentum value.

The main advantage of momentum is that it helps make the updates smoother and reduces unnecessary changes in direction during training.

### 2.3 AdamW Optimizer

AdamW is another optimization algorithm. Unlike basic SGD, it keeps track of both the average of previous gradients and the average of their squared values.

The two calculations are:

**m(t) = β1 × m(t-1) + (1 - β1) × g(t)**

**v(t) = β2 × v(t-1) + (1 - β2) × [g(t)]²**

AdamW uses these values, along with bias correction, to adjust the learning rate for different model parameters. It also handles weight decay separately from the gradient update.

This makes AdamW different from SGD with momentum. In our project, we want to compare how these two optimizers perform when we change the batch size and learning rate.

## 3. Research Hypotheses

Before running the experiments, we identified a few things that we wanted to investigate. These are our expectations based on the theory, and the actual results will help us understand whether they hold.

**H1 — Effect of Batch Size**

When batch size increases, gradient variance is expected to decrease approximately in proportion to 1/B. The standard deviation is expected to decrease approximately in proportion to 1/√B.

**H2 — Difference Between Optimizers**

We expect SGD with momentum and AdamW to respond differently to changes in gradient noise. We will compare their training performance across different batch sizes.

**H3 — Memory Usage**

We expect AdamW to require more optimizer-state memory than SGD with momentum because it stores additional information about gradients. This will need to be checked through separate memory measurements.

## 4. Experimental Setup

For the experiments, we used the following setup:

| Component | Our Setup |
|---|---|
| Dataset | CIFAR-10 |
| Model | ResNet-18 |
| Optimizers | SGD with momentum and AdamW |
| Batch sizes | 32, 64, 128, 256, 512 |
| SGD learning rates | 0.001, 0.01, 0.1 |
| AdamW learning rates | 0.0001, 0.001, 0.01 |
| Epochs | 10 for each configuration |
| Random seed | 42 |
| Framework | PyTorch |
| Platform | Google Colab |

We tested two optimizers, five batch sizes, and three learning rates for each optimizer and batch size.

This gave us:

**2 optimizers × 5 batch sizes × 3 learning rates = 30 configurations.**

Each configuration was trained for 10 epochs.

We used the same model and dataset for both optimizers so that their performance could be compared under similar experimental conditions.

## 5. Evaluation Metrics

During the experiments, we considered different metrics to understand how the model was performing.

1. **Training Loss:** Shows how much error the model makes on the training data.
2. **Validation Loss:** Shows how much error the model makes on the validation data.
3. **Training Accuracy:** Shows the percentage of training examples classified correctly.
4. **Validation Accuracy:** Shows the percentage of validation examples classified correctly.
5. **Epoch Time:** Shows how much time the model takes to complete one epoch.
6. **Gradient Noise:** Helps us understand how much gradients vary when calculated using different mini-batches while keeping the model weights fixed.
7. **Memory Usage:** Helps us compare how much memory is required by each optimizer during training.

The training and validation metrics are recorded in our experiment results. Direct gradient-noise and memory measurements are separate parts of the project that will be handled in the later stages.

We use validation results to compare the different configurations. The test set is not used for selecting learning rates.

## 6. Experimental Methodology

We followed these steps while carrying out the experiments:

1. First, we loaded and prepared the CIFAR-10 dataset.
2. We used ResNet-18 as the model for both optimizers.
3. We kept the training and validation data split consistent.
4. We trained SGD with momentum and AdamW using five different batch sizes.
5. For each optimizer and batch size, we tested three learning rates.
6. We recorded the available training and validation metrics.
7. We saved the experiment results in CSV files so they could be checked and analyzed later.
8. We also saved model checkpoints so that completed experiments could be recovered if needed.
9. Finally, we checked whether all configurations had the expected number of epochs and whether the checkpoints were saved.

We used a fixed random seed and documented the main experimental settings to make it easier for someone else to understand and reproduce the work.

## 7. Completed Experiments and Verification

We have completed the full training sweep for this part of the project.

In total, we ran 30 configurations covering both optimizers, all five batch sizes, and the selected learning rates.

After completing the experiments, we ran verification checks to make sure that the results were properly recorded.

The final verification showed:

| Verification | Result |
|---|---:|
| Total configurations | 30 |
| Total records in final CSV | 300 |
| Epochs for each configuration | 10 |
| Configurations with incorrect epoch counts | 0 |
| Verified checkpoints | 30 |
| Missing checkpoints | 0 |

Our main results file is:

`results/final_experiment_results.csv`

It contains 300 records, with 10 epochs recorded for each of the 30 configurations.

We also checked the checkpoint files and confirmed that all 30 expected checkpoints were present.

These checks helped us confirm that the training runs were completed and their results were saved properly. However, this does not directly prove that gradient noise decreases with batch size. That requires separate gradient-noise measurements.

## 8. Scope and Limitations

For our part of the project, we focused on setting up the experiment, understanding the theory, running the training experiments, and checking the saved results.

The work covered in Steps 1–4 includes:

- Setting up CIFAR-10 and the ResNet-18 model.
- Getting both optimizers working with the same training setup.
- Understanding the theory behind batch size and gradient noise.
- Running all 30 experiment configurations.
- Checking the results and saved checkpoints.

There are still some parts of the overall project that need separate work. These include directly measuring gradient noise, comparing optimizer memory usage, and combining all the findings into the final analysis.

The experiments can also be affected by available hardware, GPU limitations, and interruptions during training. These points should be considered when discussing the final results.

## 9. Expected Outcome and Handover

After completing our training experiments, we now have a set of results that can be used to compare SGD with momentum and AdamW across different batch sizes and learning rates.

We have also saved the experiment configurations, CSV results, and model checkpoints so that the remaining project work can continue using the same setup.

The next stages can focus on directly measuring gradient noise, comparing memory usage, and understanding the overall findings.

Our final conclusions should be based on the actual measurements and results rather than only on what the theory predicts.

**Current Status:** Steps 1–4, including the training experiments and verification, are completed. Steps 5–8 are left for the next stages of the project.
