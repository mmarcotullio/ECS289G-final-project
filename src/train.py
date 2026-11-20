# ==============================================================================
# Training Loop
# ==============================================================================
# 1. Quality-Masked Loss Function (MaskedAlbedoLoss):
#    - Compute Huber / MSE loss on the 14x14 grid, masked by MCD43A2 quality flags.
#
# 2. Optimizer & Scheduler Setup:
#    - Differential learning rates for backbone vs. decoder (via model.trainable_parameter_groups()).
#    - Cosine learning-rate schedule with linear warmup (config.training.lr_scheduler, warmup_epochs).
#
# 3. Training Loop:
#    - Track train loss and validation masked RMSE/MAE for Black-Sky albedo.
#    - Checkpointing and metric logging.
