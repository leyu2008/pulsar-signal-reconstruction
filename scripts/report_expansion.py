"""Write the expanded-data study report using the recorded run outputs."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics

ROOT = Path("results/expanded")
DATA = Path("data/processed/v2")
LABELS = dict(mlp="MLP", cnn="CNN", **{"cnn-no-mask": "CNN without mask"})


def read_rows(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def group_comparison():
    """Pair the priority block-50 MLP predictions by held-out pulsar."""
    old_scores, new_scores = defaultdict(list), defaultdict(list)
    for seed in (42, 43, 44):
        for mask_seed in (19100, 19200, 19300):
            subpath = Path("test") / str(seed) / "mlp" / str(mask_seed) / "per_sample.csv"
            key_sets = []
            for root, output in ((Path("results/robustness"), old_scores), (ROOT, new_scores)):
                scores = [r for r in read_rows(root / subpath)
                          if (r["method"], r["kind"], r["ratio"]) == ("model", "block", "0.5")]
                key_sets.append([(r["index"], r["pulsar_id"]) for r in scores])
                for row in scores:
                    output[row["pulsar_id"]].append(float(row["rmse"]))
            assert key_sets[0] == key_sets[1] and len(key_sets[0]) == 399
    with (ROOT / "block50_mlp_by_pulsar.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["pulsar_id", "original_rmse", "expanded_rmse"])
        writer.writerows((pid, statistics.mean(old_scores[pid]), statistics.mean(new_scores[pid]))
                         for pid in sorted(old_scores, key=int))
    return sum(statistics.mean(new_scores[pid]) < statistics.mean(old_scores[pid]) for pid in old_scores)


def main():
    data = json.loads((DATA / "summary.json").read_text())
    timing = json.loads((ROOT / "timing.json").read_text())
    rows = [r for r in read_rows(ROOT / "vs_original.csv") if r["metric"] == "rmse"]
    wins = group_comparison()
    table = [
        "| Mask | Missing | Model | Original | Expanded | RMSE reduction | Improved runs |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        table.append(f'| {row["kind"].capitalize()} | {float(row["ratio"]):.0%} | {LABELS[row["method"]]} '
                     f'| {float(row["original"]):.5f} | {float(row["expanded"]):.5f} '
                     f'| {float(row["relative_reduction"]):+.1%} | {row["expanded_wins"]}/9 |')
    mlp = next(r for r in rows if (r["kind"], r["ratio"], r["method"]) == ("block", "0.5", "mlp"))
    report = f"""# Expanded training on PTD II

The training set grew from 2,872 profiles from 35 pulsars to **{data['splits']['train']:,} profiles from {data['pulsars']['train']} pulsars**. Total dataset size is {data['samples']:,}. All original profiles were retained in order. The 565 validation and 399 test profiles were unchanged. New profiles were randomly sampled per pulsar and screened using the same decoder, channel cuts and valid-window rules. Segment IDs are unique. Among additional candidates, {data['added']:,} passed and {data['rejected_additions']:,} failed screening.

Each architecture was refit from initialization with training seeds 42–44 and the prior optimizer and early-stopping settings. The nine fits used {timing['training_seconds']:.1f} seconds of elapsed training time in total on the local Mac CPU, under the shared 55-minute wall-clock limit. The three test mask seeds and original test identities were fixed. Linear and spline baseline results matched exactly.

At 50% contiguous missingness, MLP's test RMSE changed from **{float(mlp['original']):.5f} to {float(mlp['expanded']):.5f}**. The signed reduction was {float(mlp['relative_reduction']):+.1%}; the expanded model improved in {mlp['expanded_wins']}/9 paired seed/mask comparisons and on {wins}/8 pulsars when averaging masks and training seeds. The table uses concealed-bin RMSE averaged within each pulsar, then across pulsars and runs. Positive reductions favor expanded training.

{chr(10).join(table)}

This comparison changes the number of profiles, number of source pulsars and number of gradient updates per epoch together. It assesses the expanded training protocol as a whole. Both datasets are drawn from the same survey. All evaluated models export scores for the original test set. The eight sources tested in the separate alternate-split experiment are excluded from new additions, but their old training profiles remain in this experiment as part of the original training cohort.

## Reproduce

From the project root after creating v1 and the alternate split metadata, and after running the original robustness comparison:

```sh
.venv/bin/python scripts/expand_training_data.py
.venv/bin/python scripts/train_expanded.py
.venv/bin/python scripts/report_expansion.py
```

[All expanded metrics](metrics.csv) · [Paired expansion comparisons](vs_original.csv) · [RMSE changes](vs_original.png) · [Per-pulsar MLP RMSE](block50_mlp_by_pulsar.csv)
"""
    (ROOT / "REPORT.md").write_text(report)


if __name__ == "__main__":
    main()
