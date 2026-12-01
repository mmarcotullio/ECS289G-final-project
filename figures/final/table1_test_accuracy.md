| Model | RMSE [95% CI] | R² | Bias | RMSE reduction vs B1 (%) | RMSE reduction vs B2 (%) |
|---|---|---|---|---|---|
| Train-set mean | 0.0584 [0.0449, 0.0716] | -0.024 | -0.0089 | – | – |
| Linear on 6 bands | 0.0143 [0.0128, 0.0158] | 0.939 | +0.0007 | – | – |
| B1 random forest | 0.0129 [0.0116, 0.0143] | 0.950 | +0.0006 | – | – |
| Seasonal random forest | 0.0123 [0.0111, 0.0136] | 0.954 | +0.0002 | +4.7 [+1.6, +8.0] | – |
| B2 frozen Prithvi | 0.0073 [0.0065, 0.0083] | 0.984 | -0.0006 | +43.2 [+37.5, +49.2] | – |
| Original LoRA | 0.0073 [0.0065, 0.0081] | 0.984 | -0.0005 | +43.5 [+38.3, +49.3] | +0.6 [-1.4, +2.8] |
| Fine-tuned (final) | 0.0071 [0.0063, 0.0079] | 0.985 | -0.0004 | +44.9 [+39.7, +50.9] | +3.0 [+0.9, +5.1] |

Test accuracy on 35,290 good-quality 500 m cells. Intervals are 95% cluster bootstraps over spatial cells. B2 frozen Prithvi is the mean over 3 seeds (per-seed RMSE 0.00731, 0.00729, 0.00744; SD 0.00008). Fine-tuned (final) is the mean over 3 seeds (per-seed RMSE 0.00716, 0.00712, 0.00709; SD 0.00003). The 10% RMSE reduction over B1 is met.
