# Expanded training on PTD II

The training set grew from 2,872 profiles from 35 pulsars to **8,923 profiles from 55 pulsars**. Total dataset size is 9,887. All original profiles were retained in order. The 565 validation and 399 test profiles were unchanged. New profiles were randomly sampled per pulsar and screened using the same decoder, channel cuts and valid-window rules. Segment IDs are unique. Among additional candidates, 6,051 passed and 4,380 failed screening.

Each architecture was refit from initialization with training seeds 42–44 and the prior optimizer and early-stopping settings. The nine fits used 219.9 seconds of elapsed training time in total on the local Mac CPU, under the shared 55-minute wall-clock limit. The three test mask seeds and original test identities were fixed. Linear and spline baseline results matched exactly.

At 50% contiguous missingness, MLP's test RMSE changed from **0.07727 to 0.07073**. The signed reduction was +8.5%; the expanded model improved in 9/9 paired seed/mask comparisons and on 8/8 pulsars when averaging masks and training seeds. The table uses concealed-bin RMSE averaged within each pulsar, then across pulsars and runs. Positive reductions favor expanded training.

| Mask | Missing | Model | Original | Expanded | RMSE reduction | Improved runs |
|---|---:|---|---:|---:|---:|---:|
| Random | 10% | MLP | 0.02332 | 0.02322 | +0.5% | 6/9 |
| Random | 10% | CNN | 0.02286 | 0.01848 | +19.1% | 9/9 |
| Random | 10% | CNN without mask | 0.02258 | 0.01981 | +12.2% | 9/9 |
| Random | 30% | MLP | 0.02738 | 0.02711 | +1.0% | 7/9 |
| Random | 30% | CNN | 0.02719 | 0.02383 | +12.3% | 9/9 |
| Random | 30% | CNN without mask | 0.02651 | 0.02451 | +7.5% | 9/9 |
| Random | 50% | MLP | 0.03282 | 0.03233 | +1.5% | 9/9 |
| Random | 50% | CNN | 0.03236 | 0.03003 | +7.2% | 9/9 |
| Random | 50% | CNN without mask | 0.03182 | 0.03044 | +4.3% | 9/9 |
| Block | 10% | MLP | 0.05222 | 0.05145 | +1.5% | 8/9 |
| Block | 10% | CNN | 0.05296 | 0.05069 | +4.3% | 9/9 |
| Block | 10% | CNN without mask | 0.05341 | 0.05151 | +3.6% | 9/9 |
| Block | 30% | MLP | 0.06766 | 0.06397 | +5.4% | 9/9 |
| Block | 30% | CNN | 0.07300 | 0.07355 | -0.8% | 3/9 |
| Block | 30% | CNN without mask | 0.07339 | 0.07192 | +2.0% | 9/9 |
| Block | 50% | MLP | 0.07727 | 0.07073 | +8.5% | 9/9 |
| Block | 50% | CNN | 0.08137 | 0.08182 | -0.6% | 1/9 |
| Block | 50% | CNN without mask | 0.08139 | 0.08120 | +0.2% | 7/9 |

This comparison changes the number of profiles, number of source pulsars and number of gradient updates per epoch together. It assesses the expanded training protocol as a whole. Both datasets are drawn from the same survey. All evaluated models export scores for the original test set. The eight sources tested in the separate alternate-split experiment are excluded from new additions, but their old training profiles remain in this experiment as part of the original training cohort.

## Reproduce

From the project root after creating v1 and the alternate split metadata, and after running the original robustness comparison:

```sh
.venv/bin/python scripts/expand_training_data.py
.venv/bin/python scripts/train_expanded.py
.venv/bin/python scripts/report_expansion.py
```

[All expanded metrics](metrics.csv) · [Paired expansion comparisons](vs_original.csv) · [RMSE changes](vs_original.png) · [Per-pulsar MLP RMSE](block50_mlp_by_pulsar.csv)
