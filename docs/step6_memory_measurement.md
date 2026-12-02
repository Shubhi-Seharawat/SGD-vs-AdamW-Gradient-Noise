# Step 6: GPU memory measurement

Device: NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB.
Software: PyTorch 2.6.0+cu124, CUDA build 12.4.

We used the project's CIFAR-10 ResNet-18 architecture in training mode
with float32 tensors. Each configuration started from seed 42 with a fresh
model. Both optimizers used the same images at each batch size.

We tested batch sizes 32, 64, 128, 256, and 512. SGD used learning rate
0.01 and momentum 0.9. AdamW used learning rate 0.001 and weight decay
0.01. Both optimizers used foreach=False.

The first training update initialized the optimizer state. We counted the
bytes in its GPU tensors, cleared the gradients, and reset the peak-memory
counter. We then ran a second forward pass, backward pass, and optimizer
update. Peak training memory is the maximum GPU tensor memory allocated
by PyTorch during that update. It includes the optimizer state. Both
metrics are reported in MiB (1 MiB = 1,048,576 bytes).

These measurements describe one full training update after warm-up on
this device. GPU memory reserved by the caching allocator and memory used
outside PyTorch are excluded. No trained checkpoint was required.

Out-of-memory configurations: None.
