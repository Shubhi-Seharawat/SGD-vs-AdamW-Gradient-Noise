# Step 4: Experiment Execution and Results Summary

## 1. Introduction

In this step, we completed the main training experiments for our project, **SGD vs AdamW – Gradient Noise**.

The main purpose was to compare SGD with momentum and AdamW using different batch sizes and learning rates. We wanted to make sure that both optimizers could train the same ResNet-18 model on the CIFAR-10 dataset under the planned experimental settings.

We also saved the training results and model checkpoints so that the remaining project work could continue without having to run all the experiments again.

## 2. Experiment Configuration

We tested both optimizers using five different batch sizes:

- 32
- 64
- 128
- 256
- 512

For each batch size, we tested three learning rates for each optimizer.

| Optimizer | Learning Rates |
|---|---|
| SGD with Momentum | 0.001, 0.01, 0.1 |
| AdamW | 0.0001, 0.001, 0.01 |

The other settings remained the same:

| Component | Configuration |
|---|---|
| Dataset | CIFAR-10 |
| Model | ResNet-18 |
| Epochs | 10 per configuration |
| Random seed | 42 |
| Framework | PyTorch |
| Platform | Google Colab |

This gave us a total of 30 different configurations.

**Total configurations = 2 optimisers × 5 batch sizes × 3 learning rates = 30**

Each configuration was trained for 10 epochs.

## 3. Experiment Execution

We ran the experiments across all the planned combinations of optimisers, batch sizes, and learning rates.

During training, we recorded the available metrics for each epoch. These results were saved in CSV files so that they could be used later for comparison and analysis.

We also saved model checkpoints during the experiments. This was important because training can take time, and having checkpoints makes it easier to recover completed work if a session is interrupted.

The experiments were organized so that each configuration could be identified using its optimiser, batch size, and learning rate.

## 4. Results Storage

We organised the output files into separate folders to make the project easier to understand and continue.

The main files and folders are:

| File or Folder | Purpose |
|---|---|
| `results/` | Stores experiment results in CSV format |
| `checkpoints/` | Stores saved model checkpoints |
| `configs/` | Contains experiment configuration settings |
| `graphs/` | Stores graphs and visual outputs |
| `evidence/` | Contains screenshots showing experiment progress and verification |
| `notebooks/` | Contains the training notebook |
| `docs/` | Contains project documentation |

The main CSV file containing the complete experiment results is:

`results/final_experiment_results.csv`

We kept the intermediate CSV files as well, so the earlier experiment records are still available.

## 5. Verification of Experiment Results

After completing the training runs, we performed verification checks to make sure that all configurations were recorded correctly.

The final CSV verification gave us the following results:

| Verification | Result |
|---|---:|
| Total configurations | 30 |
| Total records | 300 |
| Expected epochs per configuration | 10 |
| Configurations with incorrect epoch counts | 0 |

We also checked the distribution of records across the different optimisers, batch sizes, and learning rates.

Every configuration had exactly 10 recorded epochs. No configuration was found with an incorrect epoch count.

This confirmed that the final results CSV contained the expected number of records for the complete experiment sweep.

## 6. Checkpoint Verification

Along with the CSV files, we also checked the saved model checkpoints.

The verification results were:

| Checkpoint Verification | Result |
|---|---:|
| Expected configurations | 30 |
| Checkpoints verified | 30 |
| Missing checkpoints | 0 |

All 30 expected checkpoints were verified.

These checkpoints preserve the saved model states from the experiments and can be useful for continuing the work or performing further analysis.

The checkpoint files are stored separately from the main GitHub source files because of their large size.

## 7. Final Experiment Summary

At the end of this step, we successfully completed the planned training sweep.

The main outcomes were:

- Both optimisers were included in the experiment.
- All five planned batch sizes were tested.
- Three learning rates were tested for each optimiser and batch size.
- All 30 configurations were completed.
- Each configuration had 10 recorded epochs.
- The final results CSV contained 300 records.
- All 30 expected checkpoints were verified.
- The results and supporting files were organised into project folders.

These checks confirm that the training runs and saved records are complete according to our planned configuration matrix.

However, completing the training sweep does not by itself tell us whether gradient noise decreases as batch size increases or which optimiser performs better. Those questions require further analysis.

## 8. What Still Needs to Be Done

Although the training experiments are complete, there are still important parts of the overall project that need to be handled in the next stages.

The remaining work includes:

1. Directly measuring gradient noise at different batch sizes.
2. Comparing the measured gradient noise between SGD with momentum and AdamW.
3. Measuring and comparing optimiser memory usage.
4. Studying the relationship between the theoretical expectations and actual experimental results.
5. Combining the findings into the final project analysis and presentation.

These activities will help us answer the original research question using actual measurements rather than relying only on theory.

## 9. Handover to the Next Project Stage

We have completed the experiment setup, theoretical documentation, and the full training sweep covered in our assigned work.

The main results are available in `results/final_experiment_results.csv`, and the checkpoint verification confirms that all 30 expected checkpoint files are present in the local project folder.

The next team members can use the saved results, experiment configurations, notebook, and documentation to continue with direct gradient-noise measurements and memory analysis.

**Current Status: Steps 1–4 are completed. The project is ready for the next stages of analysis, covering Steps 5–8.**