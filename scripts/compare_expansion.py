"""Compare original and expanded runs on exactly matched test masks and seeds."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OLD = Path("results/robustness")
NEW = Path("results/expanded")
METRICS = ("rmse", "peak_absolute_error", "mean_intensity_absolute_error")
KEYS = ("kind", "ratio", "method", "train_seed", "mask_seed")


def read(root):
    with (root / "runs.csv").open() as file:
        return {tuple(row[k] for k in KEYS): row for row in csv.DictReader(file)}


def main():
    old, new = read(OLD), read(NEW)
    assert old.keys() == new.keys()
    models = ("mlp", "cnn", "cnn-no-mask")
    labels = {"mlp": "MLP", "cnn": "CNN", "cnn-no-mask": "CNN without mask"}
    conditions = [(kind, ratio) for kind in ("random", "block") for ratio in ("0.1", "0.3", "0.5")]
    for key in old:
        if key[2] not in models:
            assert old[key] == new[key], f"baseline changed: {key}"

    rows = []
    for kind, ratio in conditions:
        for model in models:
            keys = [key for key in old if key[:3] == (kind, ratio, model)]
            assert len(keys) == 9
            for metric in METRICS:
                a = np.array([float(old[key][metric]) for key in keys])
                b = np.array([float(new[key][metric]) for key in keys])
                rows.append(dict(kind=kind, ratio=ratio, method=model, metric=metric,
                                 original=a.mean(), expanded=b.mean(),
                                 relative_reduction=1-b.mean()/a.mean() if a.mean() else "",
                                 expanded_wins=int(np.sum(b<a)), pairs=len(keys)))
    with (NEW / "vs_original.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained", sharey=True)
    for axis, kind in zip(axes, ("random", "block")):
        for model in models:
            scores = [r for r in rows if (r["kind"], r["method"], r["metric"]) == (kind, model, "rmse")]
            axis.plot([100*float(r["ratio"]) for r in scores],
                      [100*r["relative_reduction"] for r in scores], marker="o", label=labels[model])
        axis.axhline(0, color="0.4", linewidth=.8)
        axis.set(title=f"{kind.capitalize()} masking", xlabel="Missing bins (%)", xticks=[10, 30, 50])
        axis.grid(alpha=.25)
    axes[0].set_ylabel("RMSE reduction with expanded training (%)")
    axes[0].legend(fontsize=8)
    fig.savefig(NEW / "vs_original.png", dpi=180)


if __name__ == "__main__":
    main()
