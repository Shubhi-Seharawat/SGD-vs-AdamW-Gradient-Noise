# Step 5: Gradient-noise measurement at fixed weights

Device: Apple Silicon GPU (MPS).
Software: PyTorch 2.15.0.
Notebook: `notebooks/gradient_noise.ipynb`.

## Fixed model weights

The original Step 4 checkpoints were not stored in GitHub and were unavailable,
so two reference checkpoints were retrained with the Step 4 code settings
(same architecture, stratified 45,000/5,000 split with random_state=42,
augmentation, optimizer settings and seed):

- SGD: learning rate 0.01, batch size 128, 10 epochs, final validation accuracy 82.80%
- AdamW: learning rate 0.001, batch size 128, 10 epochs, final validation accuracy 83.84%

A third set of weights is the untrained model (seed 42). Its BatchNorm
statistics were estimated from 20,000 training images with no weight updates.

## Data and sampling

- Population: the 45,000 Step 4 training images, without augmentation.
- Batch sizes: 32, 64, 128, 256, 512.
- 100 mini-batches per batch size, sampled uniformly (without
  replacement within a batch) with a fixed seed per batch size, so all three
  sets of weights see the same mini-batches.
- The model is in evaluation mode, so BatchNorm uses stored statistics and each
  mini-batch gradient is an exact average of per-image gradients.

## Estimator

G is the full gradient of the mean cross-entropy loss over all 45,000 images.
For each mini-batch gradient g_B, the squared deviation ||g_B - G||^2 is summed
over all model parameters. The mean over the 100 mini-batches estimates
the total gradient variance tr Cov(g_B); its square root is the gradient standard
deviation. Standard errors use the spread of the 100 values.

Theory (sampling without replacement): tr Cov(g_B) = sigma^2 / B * (N - B)/(N - 1).
The exponent k in variance ~ B^k is fitted by least squares on log-log axes;
95% intervals come from 2,000 bootstrap resamples. Theory predicts k = -1 for the
variance and -0.5 for the standard deviation.

## Results

| Weights | Variance exponent k | 95% CI | Std exponent | R^2 (log-log) | Variance ratio B=32 / B=512 |
|---|---:|---|---:|---:|---:|
| Initial weights | -1.004 | -1.015 to -0.992 | -0.502 | 0.9999 | 16.02 |
| SGD-trained | -0.972 | -1.012 to -0.936 | -0.486 | 0.9992 | 14.33 |
| AdamW-trained | -0.997 | -1.037 to -0.960 | -0.498 | 0.9983 | 15.69 |

Theory predicts a variance ratio of about 16.17 between B=32 and B=512.

Full results: `results/gradient_noise_results.csv`, `results/gradient_noise_fit.csv`.
Plot: `graphs/step5_gradient_noise.png`.

## Limitations

- Checkpoints were retrained, not the original Step 4 checkpoints. Final
  validation accuracy is compared with Step 4 in the notebook.
- Only batch size 128 was used to train the reference models; noise is measured
  at those weights for all five batch sizes.
- Gradient noise is measured in evaluation mode. During real training,
  BatchNorm uses each mini-batch's own statistics, which adds a further
  batch-dependent effect that this measurement excludes.
- Training images are used without augmentation, so augmentation noise is excluded.
- 100 mini-batches per batch size give an estimate with sampling error,
  reported as standard errors and bootstrap intervals.
