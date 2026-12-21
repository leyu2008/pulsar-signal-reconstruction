# Peak visibility and a second held-out pulsar split

The original experiment found that MLP reduced masked-bin RMSE by 8.0% at 50% contiguous missingness. This follow-up asks how much of the gain persists when the peak is hidden and when the held-out pulsars change.

## Peak visibility

A profile is in the hidden-peak subgroup when every bin tied for its reference maximum falls inside the gap. The complete reference determines subgroup membership only after predictions have been made. The analysis reuses the same masks for linear interpolation and MLP. Each subgroup score first averages profiles within a pulsar, then gives equal weight to pulsars represented in the subgroup. Mask draws can place the same profile in different subgroups.

| Test split and subgroup, 50% gap | Masked RMSE, linear | Masked RMSE, MLP | Relative RMSE reduction | Peak error, linear | Peak error, MLP |
|---|---:|---:|---:|---:|---:|
| Original, all profiles | 0.08401 | 0.07727 | 8.0% | 0.06849 | 0.06613 |
| Original, peak hidden | 0.09149 | 0.07420 | 18.9% | 0.10929 | 0.10531 |
| Original, peak visible | 0.07136 | 0.07665 | −7.4% | 0.00000 | 0.00035 |
| Alternate, all profiles | 0.07977 | 0.06600 | 17.3% | 0.07212 | 0.07025 |
| Alternate, peak hidden | 0.08146 | 0.06536 | 19.8% | 0.09012 | 0.08777 |
| Alternate, peak visible | 0.07306 | 0.06701 | 8.3% | 0.00000 | 0.00018 |

The hidden-peak RMSE gain was positive in every paired seed/mask comparison. It included 294–300 profiles per mask on the original split and 491–507 on the alternate split. The original hidden subgroup had as few as seven represented pulsars; the alternate subgroup had eight. The gain in absolute peak error was smaller, at 3.6% and 2.6% on the respective splits. With the peak visible, linear interpolation retains the reference maximum. An MLP prediction above that observed maximum can still incur peak error. The change in the visible-peak RMSE ordering across splits also shows sensitivity to the held-out sources.

[Subgroup comparisons](peak_visibility.png) · [Illustrative hidden-peak cases](peak_examples.png) · [All subgroup metrics](metrics.csv) · [Paired runs](paired_runs.csv)

## Alternate held-out split

Using split seed 20261222, eight pulsars sampled from the original training groups exchanged places with the original eight test pulsars. The seven validation pulsars stayed fixed. The alternate split contains 2,621 training, 565 validation, and 650 test profiles. The two test groups share no pulsars. The new MLP was trained from initialization with training seed 42 and the original protocol. It stopped after 22 epochs and took about six seconds on the local Mac CPU. The runner caps training at 55 minutes.

On the alternate split, MLP reduced the mean masked-bin RMSE relative to linear interpolation by 2.4%, 7.7%, and 17.3% at 10%, 30%, and 50% contiguous missingness, respectively, with improvement on each of three mask draws. This is a follow-up on two splits of one survey. The model and subgroup were selected based on the initial study, and the two training sets overlap. The results offer a sensitivity check across held-out pulsars rather than a survey-independent estimate. The reference peak is the maximum of a noisy, resampled profile in digitized units.

## Reproduce

From the project root after the original robustness evaluation:

```sh
.venv/bin/python scripts/alternate_split.py
.venv/bin/python scripts/summarize_extension.py
.venv/bin/python scripts/plot_examples.py --peak-cases
```
