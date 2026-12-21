"""Compare linear and MLP on paired peak subgroups and a second pulsar split."""
from collections import Counter, defaultdict
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dataset import CONDITIONS, load, make_mask

ROOT = Path("results/extension")
MASK_SEEDS = (19100, 19200, 19300)
METRICS = ("rmse", "peak_absolute_error", "mean_intensity_absolute_error")
SETTINGS = (
    ("original", Path("data/processed/v1/profiles.npz"), (42, 43, 44)),
    ("alternate", ROOT / "alternate/profiles.npz", (42,)),
)


def macro_mean(rows, metric):
    by_pulsar = defaultdict(list)
    for row in rows:
        by_pulsar[row["pulsar_id"]].append(float(row[metric]))
    return float(np.mean([np.mean(values) for values in by_pulsar.values()]))


def scores(split_name, path, training_seeds):
    profiles, split, groups = load(path)
    ids = np.flatnonzero(split == "test")
    for mask_seed in MASK_SEEDS:
        for condition_index, (kind, ratio) in enumerate(CONDITIONS):
            if kind != "block":
                continue
            rng = np.random.default_rng(mask_seed + condition_index)
            peak_hidden = {}
            for idx in ids:
                profile = profiles[idx]
                observed = make_mask(len(profile), kind, ratio, rng)
                # With tied maxima, a visible maximum still reveals the peak amplitude.
                peak_hidden[idx] = bool(profile[observed].max() < profile.max())
            for seed in training_seeds:
                source = (Path("results/robustness/test") / str(seed) / "mlp" / str(mask_seed)
                          if split_name == "original" else ROOT / "alternate/test" / str(mask_seed))
                methods = defaultdict(dict)
                with (source / "per_sample.csv").open() as file:
                    for row in csv.DictReader(file):
                        idx = int(row["index"])
                        if (row["kind"], float(row["ratio"])) == (kind, ratio) and row["method"] in ("linear", "model"):
                            assert idx not in methods[row["method"]]
                            assert int(row["pulsar_id"]) == groups[idx]
                            methods[row["method"]][idx] = row
                for method in ("linear", "model"):
                    assert set(methods[method]) == set(ids)
                for label in ("all", "peak hidden", "peak visible"):
                    selected = [idx for idx in ids if label == "all" or peak_hidden[idx] == (label == "peak hidden")]
                    if not selected:
                        continue
                    pair = {method: [methods[method][idx] for idx in selected] for method in methods}
                    for metric in METRICS:
                        linear = macro_mean(pair["linear"], metric)
                        mlp = macro_mean(pair["model"], metric)
                        yield dict(split=split_name, training_seed=seed, mask_seed=mask_seed,
                                   ratio=ratio, subgroup=label, metric=metric, profiles=len(selected),
                                   pulsars=len(set(groups[selected])), linear=linear, mlp=mlp,
                                   relative_reduction=1-mlp/linear if linear > 0 else "")


def write(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    runs = [row for settings in SETTINGS for row in scores(*settings)]
    write(ROOT / "paired_runs.csv", runs)
    by_condition = defaultdict(list)
    for row in runs:
        key = tuple(row[k] for k in ("split", "ratio", "subgroup", "metric"))
        by_condition[key].append(row)
    summary = []
    for (split, ratio, subgroup, metric), records in sorted(by_condition.items()):
        means = {method: float(np.mean([r[method] for r in records])) for method in ("linear", "mlp")}
        summary.append(dict(split=split, ratio=ratio, subgroup=subgroup, metric=metric,
                            runs=len(records), min_profiles=min(r["profiles"] for r in records),
                            max_profiles=max(r["profiles"] for r in records),
                            min_pulsars=min(r["pulsars"] for r in records), **means,
                            reduction_of_means=1-means["mlp"]/means["linear"] if means["linear"] else "",
                            mlp_wins=sum(r["mlp"] < r["linear"] for r in records)))
    write(ROOT / "metrics.csv", summary)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.45), layout="constrained")
    for axis, metric, title in zip(axes, METRICS, ("Masked-bin RMSE", "Absolute peak error")):
        keys = [(name, .5, group, metric) for name in ("original", "alternate")
                for group in ("peak hidden", "peak visible")]
        labels = ["Original\nhidden", "Original\nvisible", "Alternate\nhidden", "Alternate\nvisible"]
        for offset, method, color in ((-.14, "linear", "#167287"), (.14, "mlp", "#b4422c")):
            for index, key in enumerate(keys):
                vals = [r[method] for r in by_condition[key]]
                center = np.mean(vals)
                axis.errorbar(index+offset, center, yerr=[[center-min(vals)], [max(vals)-center]],
                              fmt="o", capsize=3, color=color, label=method.upper() if index == 0 else None)
        axis.set(title=title, xticks=range(4), xticklabels=labels, ylabel="Digitized units")
        axis.grid(axis="y", alpha=.25)
    axes[0].legend()
    fig.suptitle("50% contiguous gaps, grouped by visibility of the reference peak")
    fig.savefig(ROOT / "peak_visibility.png", dpi=180)


if __name__ == "__main__":
    main()
