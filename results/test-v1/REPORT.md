# Held-out pulsar reconstruction results

The three CPU training runs completed with seed 42. MLP stopped after 13 epochs, CNN after 14, and CNN without a mask in its learned layers after 25. Their lowest validation MSEs were 0.96864, 1.12521 and 1.11895, respectively. The test used the saved validation-selected checkpoints and 399 prepared profiles from eight pulsars excluded from fitting and validation.

Each method received the same fixed mask for each profile and condition. The evaluator first computes RMSE over each profile’s hidden bins, then averages the profile scores within each pulsar and gives all eight pulsars equal weight. Values are in uncalibrated digitized units.

| Mask | Missing | Linear | Cubic spline | MLP | CNN | CNN without mask |
|---|---:|---:|---:|---:|---:|---:|
| Random | 10% | 0.02225 | **0.02136** | 0.02355 | 0.02363 | 0.02257 |
| Random | 30% | 0.02641 | **0.02637** | 0.02720 | 0.02758 | 0.02648 |
| Random | 50% | 0.03203 | 0.03553 | 0.03293 | 0.03274 | **0.03188** |
| Block | 10% | 0.05296 | 0.14808 | **0.05153** | 0.05225 | 0.05338 |
| Block | 30% | 0.06813 | 0.34868 | **0.06618** | 0.07136 | 0.07230 |
| Block | 50% | 0.08431 | 0.57898 | **0.07597** | 0.08169 | 0.08203 |

MLP had the lowest RMSE for all three contiguous gaps. At 50% missing, it reduced RMSE from 0.08431 to 0.07597 relative to linear interpolation (9.9%) and reduced RMSE on seven of eight pulsars. In that condition, its absolute peak error was 0.06335 versus 0.06455 for linear interpolation, and its absolute mean intensity error was 0.01863 versus 0.02450. Cubic spline led at 10% and 30% random masking, while CNN without a mask led narrowly at 50% random masking. CNN with a mask had lower RMSE than CNN without a mask in each contiguous-gap condition, while the ordering reversed for random masking.

The estimates reflect one training seed, one fixed mask per profile and condition, and eight held-out pulsars. Screening retained 3,836 of 6,000 candidate segments. The comparison concerns gaps in resampled observed profiles. Mean intensity is measured in digitized units and does not estimate calibrated fluence.

See `metrics.csv` for all three error measures, `rmse.png` for the condition curves, and `block50_paired_rmse.csv` for per-pulsar differences. Each model subdirectory contains its per-profile scores and summary.
