# ==============================================================================
# Model Architectures: Prithvi-EO-2.0 Regression Head & Baselines
# ==============================================================================
# 1. PrithviAlbedoRegressor(nn.Module):
#    - Load pretrained Prithvi-EO-2.0-300M-TL backbone via TerraTorch.
#    - Spatial Aggregation Decoder: Map 224x224 patch embeddings to a 14x14 Black-Sky albedo grid.
#    - Constructor takes `fine_tune_mode` (from config.model.fine_tune_mode), which selects
#      which parameters receive gradients. The architecture is identical across modes so that
#      the frozen baseline and the fine-tuned model share the same decoder head and differ
#      only in backbone training:
#        * "frozen": backbone weights frozen (requires_grad=False); only the decoder head trains.
#                    -> Baseline B2: frozen Prithvi + linear/conv probe.
#        * "lora":   LoRA adapters injected into the attention/MLP projections of the top
#                    transformer blocks; base weights frozen, adapters + decoder train.
#                    -> Fine-tuned Prithvi (default).
#        * "full":   top-N transformer blocks unfrozen alongside the decoder.
#                    -> Fine-tuned Prithvi (if VRAM permits).
#    - Expose `trainable_parameter_groups()` returning backbone vs. decoder parameter groups
#      so train.py can apply differential learning rates.
#
# 2. Baseline B1 — TabularMLBaseline:
#    - Scikit-learn RandomForestRegressor trained on summary statistics and vegetation indices.
#    - This is the reference baseline for the hypothesis falsification criterion
#      (fine-tuned Prithvi must reduce RMSE by >= 10% over this model).
#
# 3. Baseline B2 — Frozen Prithvi Probe:
#    - Instantiated as PrithviAlbedoRegressor(fine_tune_mode="frozen"); see section 1.
#    - Trained as a separate run with its own checkpoint, so the comparison against the
#      fine-tuned model isolates the contribution of backbone adaptation.
#
# 4. build_model(config) factory:
#    - Return the requested model given config.model.name in {"prithvi", "tabular_rf"}
#      and config.model.fine_tune_mode.
