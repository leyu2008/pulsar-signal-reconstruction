"""Aggregate matched seed/mask runs and plot the range across those runs."""
import argparse
from pathlib import Path
from collections import defaultdict
import csv
import json

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("results/robustness")
MODELS = ("mlp", "cnn", "cnn-no-mask")
TRAIN_SEEDS = (42, 43, 44)
MASK_SEEDS = (19100, 19200, 19300)
LABELS = {"linear": "Linear", "spline": "Cubic spline", "mlp": "MLP",
          "cnn": "CNN", "cnn-no-mask": "CNN without mask"}
METRICS = ("rmse", "peak_absolute_error", "mean_intensity_absolute_error")


def write_rows(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(root):
    rows = []
    baseline = {}
    for seed in TRAIN_SEEDS:
        for model in MODELS:
            for mask_seed in MASK_SEEDS:
                path = root / "test" / str(seed) / model / str(mask_seed) / "summary.json"
                run = json.loads(path.read_text())
                assert run["split"] == "test" and run["mask_seed"] == mask_seed
                for rec in run["metrics"]:
                    condition = (rec["kind"], rec["ratio"])
                    method = rec["method"]
                    if method != "model":
                        key = (mask_seed, *condition, method)
                        if key in baseline:
                            assert baseline[key] == rec
                            continue
                        baseline[key] = rec
                    rows.append(dict(rec, method=model if method == "model" else method,
                                     train_seed=seed if method == "model" else "", mask_seed=mask_seed))
    write_rows(root / "runs.csv", rows)
    groups = defaultdict(list)
    for record in rows:
        groups[record["kind"], record["ratio"], record["method"]].append(record)
    aggregate = []
    for (kind, ratio, method), runs in sorted(groups.items()):
        assert len(runs) == (9 if method in MODELS else 3)
        record = dict(kind=kind, ratio=ratio, method=method, runs=len(runs))
        for metric in METRICS:
            values = [run[metric] for run in runs]
            record.update({f"{metric}_mean": np.mean(values), f"{metric}_min": min(values),
                           f"{metric}_max": max(values)})
        aggregate.append(record)
    write_rows(root / "metrics.csv", aggregate)

    lookup = {(r["kind"], r["ratio"], r["method"]): r for r in aggregate}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.35), layout="constrained")
    ratios = (.1, .3, .5)
    for axis, kind in zip(axes, ("random", "block")):
        for method, label in LABELS.items():
            records = [lookup[kind, ratio, method] for ratio in ratios]
            mean, low, high = (np.array([r[f"rmse_{stat}"] for r in records])
                               for stat in ("mean", "min", "max"))
            axis.errorbar([10, 30, 50], mean, yerr=[mean-low, high-mean],
                          marker="o", capsize=3, label=label)
        axis.set(title=f"{kind.capitalize()} masking", xlabel="Missing bins (%)",
                 ylabel="Masked-bin RMSE", xticks=[10, 30, 50], yscale="log")
        axis.grid(alpha=.25, which="both")
    axes[0].legend(fontsize=8)
    fig.savefig(root / "rmse.pdf")
    fig.savefig(root / "rmse.png", dpi=180)

    pairs = []
    for run in rows:
        if run["method"] in MODELS:
            key = (run["mask_seed"], run["kind"], run["ratio"], "linear")
            linear = baseline[key]["rmse"]
            pairs.append(dict(kind=run["kind"], ratio=run["ratio"], method=run["method"],
                              train_seed=run["train_seed"], mask_seed=run["mask_seed"],
                              rmse=run["rmse"], linear_rmse=linear,
                              relative_reduction=1-run["rmse"]/linear))
    write_rows(root / "paired_vs_linear.csv", pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    main(parser.parse_args().root)
