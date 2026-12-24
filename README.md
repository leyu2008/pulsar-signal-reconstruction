# Masked Pulsar Signal Reconstruction with Lightweight Neural Networks

**Le-Yu Tang**

This project follows up on [PTD II](https://arxiv.org/abs/2508.14403), which I
co-authored. It asks a question the archive makes possible: if a gap hides part
of a recorded pulse, how much can a model recover from the visible samples?
I scoped the study to a Mac M3 with a one-hour CPU training budget and compared
small models against interpolation on pulsars held out by source.

**Expanded training:** The latest dataset contains 9,887 profiles, including 8,923
training profiles. On the original fixed test set at 50% contiguous missingness,
expanded MLP reduced RMSE by 8.5% relative to the original MLP and 15.8% relative
to linear interpolation. CNN had the lowest mean RMSE in all three random-mask
conditions. [Expanded study and paired results](results/expanded/REPORT.md)

| Held-out test before data expansion | Pulsars | Profiles | 50% contiguous-gap RMSE, linear → MLP | Reduction |
|---|---:|---:|---:|---:|
| Original split, three training and three mask seeds | 8 | 399 | 0.08401 → 0.07727 | 8.0% |
| Alternate split, one training seed and three mask seeds | 8 | 650 | 0.07977 → 0.06600 | 17.3% |

When the gap hid the reference maximum, MLP reduced masked-bin RMSE by **18.9%**
on the original split and **19.8%** on the alternate split. Absolute peak error
fell by 3.6% and 2.6%, respectively. Under random masking, interpolation remained competitive.

[Final research report (PDF)](output/pdf/final_report.pdf) ·
[中文项目总结](output/项目总结.md) ·
[Peak-visibility follow-up](results/extension/REPORT.md) ·
[Full results](results/robustness/metrics.csv)

## What the models miss when the peak is hidden

![Two test profiles with a hidden peak and opposite RMSE outcomes](results/extension/peak_examples.png)

The panels use a 50% contiguous gap and show examples at the 10th and 90th
percentiles of the MLP's RMSE gain. In the lower panel (catalog pulsar ID 475),
the MLP follows the broader shape better than linear interpolation. The hidden-bin
RMSE falls from **0.09443 to 0.04994**, while both methods have a peak error of
**0.06073**. In the upper panel (ID 316), MLP increases the RMSE from **0.07787
to 0.08184**, and the peak error remains **0.11796** for both methods. This is
why the study reports peak error alongside gap RMSE.

## Contributions and AI assistance

Le-Yu Tang chose the research question and scope, set the Mac CPU budget, and
obtained the PTD II archive used for this project. ChatGPT/Codex assisted with
experiment design, implementation, local experiment runs, analysis, and drafting
the documentation and report. The linked metrics and scripts provide the basis
for checking the results and reproducing the case selection.

## Current dataset

The first 6,000 randomly sampled catalog single-pulse segments from 50 randomly selected
eligible pulsars yielded 3,836 usable profiles. The minimum eligibility was 120 catalog
single-pulse segments per pulsar; this is not a population-representative sample.

| Split | Pulsars | Profiles |
|---|---:|---:|
| Train | 35 | 2,872 |
| Validation | 7 | 565 |
| Test | 8 | 399 |

Pulsar identities are disjoint. Selection/split seed: 20261221. Segment IDs, native durations,
channel rejection counts and exclusions are in `data/processed/v1/manifest.json`.
The raw database is queried read-only. It is not distributed with this project.

## Reproduce preprocessing

Data: [PTD II paper](https://arxiv.org/abs/2508.14403),
[database](https://github.com/Astroyx/Pulsar_collection/blob/main/Pulsar_fits_database_v1.zip),
[official reader](https://github.com/Astroyx/Pulsar_collection/blob/main/get_pulsar_pub.py).
Extract the database to `data/raw/Pulsar_fits_database_v1.db`.

```sh
/opt/anaconda3/bin/python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python src/prepare.py
.venv/bin/python -m pytest -q
```

Preparation refuses to overwrite an existing output directory. Use `--out` for a new version.
The local environment inherits existing Anaconda scientific packages; `requirements.txt`
records the actual versions. PyTorch was installed in `.venv`, without modifying Anaconda.

## Start training

From a normal Mac Terminal in this project directory:

```sh
sh scripts/train_all.sh
```

This runs MLP, residual CNN and CNN without a mask in its learned branch. All have fewer than
100,000 parameters. CPU, four threads, batch size 64, Adam at 0.001, up to 30 epochs,
patience 5, seed 42. Each run saves configuration, dataset checksum, history and best checkpoint.
Existing output directories are never overwritten. Test evaluation is not part of this script.

Individual example:

```sh
.venv/bin/python src/train.py --model cnn --epochs 30 --out results/training/cnn
```

The restricted execution sandbox on this machine crashes during PyTorch ARM initialization
(`Xbyak::Error`); ordinary local execution passed tests and smoke training.

## Protocol

- Iterative 3-sigma channel mean/std clipping, with constant channels removed. Require at
  least eight usable channels and at least half the original channels. This is a documented
  adaptation of the official frequency RFI strategy, not full-reader equivalence or verified
  elimination of all RFI. DAT_WTS/flux calibration are not applied.
- Cold-plasma integer delays; crop to the common valid interval without circular wrapping.
  Require at least 64 valid samples and nondegenerate variance.
- Map each complete valid window to 256 normalized-time bins with linear interpolation.
  No peak alignment. This changes native resolution and can smooth or upsample data.
  Claims must concern these resampled profiles, not reconstruction of native raw samples.
- Channel screening and resampling precede artificial masking: this experiment models
  missing bins in a prepared profile, not missing raw frequency/time observations.
- Random or contiguous masks, 10%, 30%, 50%. Amplitude center and scale use only visible
  bins. Hidden values cannot influence the model inputs or normalization. Standard deviation
  has a 0.01 floor in digitized units. Only missing bins contribute to training loss.
- Networks predict corrections to linear interpolation; visible bins are copied unchanged.
  The no-mask ablation omits the mask from learned layers, but uses it for this same copy rule.
- Early stopping uses equal-weight average over the six fixed validation conditions.
  Training masks change each epoch. Test targets are not used for fitting or selection.
- `evaluate.py` uses identical masks for every method, linear and natural cubic spline
  baselines, constant endpoint continuation, and equal-weight averaging over pulsars.
  Metrics: concealed-bin RMSE, absolute peak error, absolute mean intensity error in
  uncalibrated digitized units. Mean intensity is not calibrated fluence.

Validation example (after full training):

```sh
.venv/bin/python src/evaluate.py --checkpoint results/training/cnn/best.pt --out results/validation/cnn
```

After fixing the protocol and training decisions, final evaluation can use `--split test`
and a new output path. Record results from all prespecified models, including negative results.
Do not tune against test outcomes.

## Verified so far and limitations

- Initial reader audit: 100/100 real segments agree with official bit unpacking, polarization
  mean and rounded delay indices; not an audit of all preprocessing.
- Six tests passed: decoding/dedispersion, schema selection, hidden-target independence,
  reproducible masks, finite gradients and unchanged visible samples.
- All three model variants completed two-epoch smoke training on 256 training and 128
  validation profiles; these are software checks, not evidence of model superiority.
- Dataset excludes 2,164 candidates, primarily short valid intervals. Some pulsars retain
  very few examples. Report selection bias and uncertainty; the observations remain noisy.
- The six original test conditions were reproduced exactly for seed 42 and mask base 19100. The repeated comparison covers seeds 42–44 and mask bases 19100, 19200, and 19300 on the same source-disjoint split.

See `PROGRESS.md`, `results/training_preview.png`, `results/data_checks.json` and
`data/processed/v1/summary.json` for local records.


## Reproduce the repeated comparison

From the project directory after preprocessing:

```sh
sh scripts/train_all.sh  # Seed 42. Skip if all three runs already exist.
sh scripts/robustness.sh # Seeds 43–44 and all three test mask bases.
.venv/bin/python scripts/plot_examples.py
```

The repeated comparison can also be run after training just the three seed-42 model checkpoints. It reuses completed outputs. If an output directory contains an interrupted run without a completion file, move that directory aside before retrying.

The aggregate metrics give equal weight to each test pulsar within each run. The minimum and maximum show observed seed sensitivity on one fixed split. MLP was best on average for every contiguous gap rate. At 50% contiguous missingness, its RMSE was 0.07727 versus 0.08401 for linear interpolation, an 8.0% reduction. Linear and spline interpolation remain competitive under random masking.

Editable report sources are in `report/`. To rebuild the PDF, run `pdflatex research_report.tex` twice from that directory with the aggregate and example figures already generated.


## Reproduce the peak follow-up

After the original runs are available:

```sh
.venv/bin/python scripts/alternate_split.py
.venv/bin/python scripts/summarize_extension.py
.venv/bin/python scripts/plot_examples.py --peak-cases
```

This runs one additional CPU MLP fit with a 55-minute timeout. The two test groups
contain different pulsars, and their training groups overlap. The alternate fit
uses one training seed. The follow-up report gives the full protocol and paired results.

## Expanded training cohort

The v2 dataset adds 6,051 PTD II profiles to training. The expanded set contains
8,923 training profiles from 55 pulsars and 9,887 profiles overall. The original
565 validation and 399 test profiles are preserved byte for byte. Refits use
the same three training seeds, model settings and test mask seeds as v1.
The time budget across all nine fits is 55 minutes.

```sh
.venv/bin/python scripts/expand_training_data.py
.venv/bin/python scripts/train_expanded.py
.venv/bin/python scripts/report_expansion.py
```

These commands use the original decoded dataset, alternate split manifest and
original robustness results. Start from the project root. An interrupted run
with an existing output directory can be retried after moving that incomplete
directory aside. The runner records training time across retries.

[Expanded data report](results/expanded/REPORT.md) ·
[Matched scores](results/expanded/vs_original.csv) ·
[Training cohort summary](data/processed/v2/summary.json)

## Rebuild the complete study

With the PTD II database extracted and the Python environment installed, run these
commands from the project root in a fresh copy. The archive includes completed
tables and reports. These commands regenerate the underlying experiments.

```sh
.venv/bin/python src/prepare.py
sh scripts/train_all.sh
sh scripts/robustness.sh
MPLBACKEND=Agg .venv/bin/python scripts/plot_examples.py
.venv/bin/python scripts/alternate_split.py
.venv/bin/python scripts/summarize_extension.py
.venv/bin/python scripts/plot_examples.py --peak-cases
.venv/bin/python scripts/expand_training_data.py
.venv/bin/python scripts/train_expanded.py
.venv/bin/python scripts/report_expansion.py
.venv/bin/python -m pytest -q
```

If using the archive, it includes the published v1 and v2 provenance snapshots
under `data/processed/`. Move those snapshot directories aside before rebuilding
the datasets. Both preprocessors refuse to overwrite them. Move `results/expanded/` aside too,
as the archive includes its training logs and completion records without the
checkpoint weights. Use a separate working copy if retaining the release outputs. The final English report source
is `report/final_report.tex`. To rebuild the PDF from its existing figures and table,
run `pdflatex final_report.tex` twice from `report/`.

The GitHub snapshot stores both provenance manifests as `manifest.json.gz`.
Use `gzip -dk data/processed/v1/manifest.json.gz` (and the same command for v2)
to inspect the full JSON snapshots. A fresh preprocessing run regenerates them.
