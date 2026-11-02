# Step 3: Theory and Experimental Methodology

## 1. Project Overview

This project investigates how batch size affects gradient noise and optimization performance when using Stochastic Gradient Descent (SGD) with momentum and AdamW.

We use ResNet-18 on the CIFAR-10 dataset to compare both optimizers under controlled experimental conditions.

**Research Question:**

Does gradient noise decrease as batch size increases, as theory predicts, and do SGD with momentum and AdamW respond to that noise differently?

## 2. Theoretical Background

### 2.1 Mini-Batch Gradient and Batch Size

In deep learning, the gradient calculated using a mini-batch is an estimate of the gradient calculated over the entire dataset.

Let:

- B = mini-batch size
- g_i = gradient calculated from an individual training example
- g_B = average gradient calculated from a mini-batch

The mini-batch gradient is:

g_B = (1/B) * sum(g_i)

As batch size increases, the gradient estimate generally becomes more stable because it averages information from more training examples.

Under comparable and approximately independent sampling assumptions:

Var(g_B) ≈ σ²/B

The standard deviation therefore follows:

Std(g_B) ≈ σ/√B

This means that larger batches are theoretically expected to have lower gradient variance and lower gradient-noise standard deviation.

### 2.2 SGD with Momentum

Stochastic Gradient Descent updates model parameters using the gradient of the loss function.

The basic update rule is:

θ_(t+1) = θ_t - ηg_t

Where:

- θ = model parameters
- η = learning rate
- g_t = gradient at iteration t

Momentum improves SGD by maintaining a moving accumulation of previous gradients.

v_t = βv_(t-1) + g_t

θ_(t+1) = θ_t - ηv_t

Here, β represents the momentum coefficient.

Momentum helps smooth updates and can reduce oscillations during optimization.

### 2.3 AdamW Optimizer

AdamW is an adaptive optimization algorithm that maintains moving averages of gradients and squared gradients.

Its update uses:

m_t = β1 m_(t-1) + (1-β1)g_t

v_t = β2 v_(t-1) + (1-β2)g_t²

AdamW uses these estimates to adapt the learning rate for individual parameters. It also applies weight decay separately from the gradient-based update.

This makes AdamW different from SGD with momentum in how it adjusts model parameters during training.

## 3. Research Hypotheses

The following hypotheses will be evaluated through experiments. They are expectations, not established results.

**H1 — Batch-Size Effect**

As batch size increases, mini-batch gradient variance is expected to decrease approximately in proportion to 1/B, while gradient-noise standard deviation is expected to decrease approximately in proportion to 1/√B.

**H2 — Optimizer Response**

SGD with momentum and AdamW may respond differently to changes in gradient noise. Their optimization performance will be compared across different batch sizes.

**H3 — Memory Usage**

AdamW is expected to use more optimizer-state memory than SGD with momentum because it maintains additional moment estimates. Actual memory usage will be measured separately.

## 4. Experimental Setup

| Component | Experimental Choice |
|---|---|
| Dataset | CIFAR-10 |
| Model | ResNet-18 |
| Optimizers | SGD with momentum and AdamW |
| Batch sizes | 32, 64, 128, 256, 512 |
| Learning rates | Three settings per optimizer and batch size |
| Epochs | 10 per configuration |
| Random seed | 42 |
| Framework | PyTorch |
| Execution platform | Google Colab |

The experiment design includes:

2 optimizers × 5 batch sizes × 3 learning rates = 30 configurations.

Each configuration will be trained for 10 epochs.

## 5. Evaluation Metrics

The following metrics will be recorded and analyzed:

1. **Training Loss:** Measures the model's prediction error on the training data.
2. **Validation Loss:** Measures prediction error on the validation data.
3. **Training Accuracy:** Measures the percentage of correctly classified training examples.
4. **Validation Accuracy:** Measures the percentage of correctly classified validation examples.
5. **Epoch Time:** Measures the time required to complete one training epoch.
6. **Gradient Noise:** Measures variation among gradients calculated from different mini-batches at fixed model weights.
7. **Memory Usage:** Measures optimizer-state memory and peak training memory where available.

Validation data will be used for model and learning-rate comparisons. The test set will not be used for learning-rate tuning.

## 6. Experimental Methodology

The experiments will follow a controlled comparison protocol:

1. Load and preprocess the CIFAR-10 dataset.
2. Use the same ResNet-18 architecture for both optimizers.
3. Apply a consistent training and validation data split.
4. Train both SGD with momentum and AdamW across the selected batch sizes.
5. Evaluate the specified learning-rate settings.
6. Record training loss, validation loss, accuracy, and epoch time.
7. Save experiment configurations and results in structured CSV files.
8. Compare optimizer performance across batch sizes.

The random seed, dataset split, preprocessing, model architecture, and evaluation procedure will be documented to support reproducibility.

## 7. Scope and Limitations

This project focuses on comparing SGD with momentum and AdamW using ResNet-18 on CIFAR-10.

The full training sweep, direct gradient-noise measurements, and memory measurements are separate experimental activities.

The results may be affected by hardware availability, GPU limitations, runtime interruptions, and training time. These limitations will be documented when interpreting the findings.

## 8. Expected Outcome

The experiments are intended to investigate the relationship between batch size, gradient noise, optimizer behavior, and memory usage.

The final conclusions will be based on measured experimental results rather than theoretical expectations alone.