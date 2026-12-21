"""Plot lower-quartile, median, and upper-quartile paired test examples."""
import argparse
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dataset import load, make_mask, inputs
from evaluate import interpolate
from models import Reconstructor

torch.set_num_threads(4)
parser = argparse.ArgumentParser()
parser.add_argument("--peak-cases", action="store_true")
args = parser.parse_args()
root = Path("results/robustness")
profiles, split, groups = load("data/processed/v1/profiles.npz")
mlp = Reconstructor("mlp")
checkpoint = torch.load("results/training/mlp/best.pt", map_location="cpu", weights_only=True)
mlp.load_state_dict(checkpoint["state_dict"])
mlp.eval()
paired = {}
with (root / "test/42/mlp/19100/per_sample.csv").open() as file:
    for row in csv.DictReader(file):
        if row["kind"] == "block" and float(row["ratio"]) == .5 and row["method"] in ("linear", "model"):
            paired.setdefault(int(row["index"]), {})[row["method"]] = float(row["rmse"])
order = sorted(paired, key=lambda i: (paired[i]["linear"] - paired[i]["model"], i))
rng = np.random.default_rng(19105)
masks = {i: make_mask(256, "block", .5, rng) for i in np.flatnonzero(split == "test")}
if args.peak_cases:
    order = [i for i in order if profiles[i][masks[i]].max() < profiles[i].max()]
    examples = {order[round(q*(len(order)-1))]: label for q, label in
                [(.10, "10th percentile"), (.90, "90th percentile")]}
    root = Path("results/extension")
else:
    examples = {order[round(q*(len(order)-1))]: label for q, label in
                [(.25, "Lower quartile"), (.5, "Median"), (.75, "Upper quartile")]}
fig, axes = plt.subplots(len(examples), 1, figsize=(8, 2*len(examples)), layout="constrained")
for ax, (i, label) in zip(axes, examples.items()):
    y = profiles[i]
    mask = masks[i]
    x, center, scale = inputs(y, mask)
    linear = interpolate(y, mask, "linear")
    with torch.no_grad():
        prediction = mlp(torch.from_numpy(x[None]))[0].numpy()*scale+center
    prediction[mask] = y[mask]
    for method, values in (("linear", linear), ("model", prediction)):
        np.testing.assert_allclose(np.sqrt(np.mean((values[~mask]-y[~mask])**2)),
                                   paired[i][method], rtol=1e-6)
    hidden = np.flatnonzero(~mask)
    ax.axvspan(hidden[0]-.5, hidden[-1]+.5, color="0.91", label="Missing")
    ax.plot(y, color="0.2", lw=1, label="Reference")
    ax.plot(hidden, linear[hidden], color="#167287", lw=1.3, label="Linear")
    ax.plot(hidden, prediction[hidden], color="#b4422c", lw=1.3, label="MLP")
    delta = paired[i]["linear"]-paired[i]["model"]
    ax.set(title=f"{label} of paired improvement (PSR ID {groups[i]}, RMSE reduction {delta:+.3f})",
           ylabel="Digitized mean", xlim=(-.5, 255.5))
axes[0].legend(ncol=4, fontsize=8, loc="best")
axes[-1].set_xlabel("Normalized time bin")
stem = "peak_examples" if args.peak_cases else "examples"
fig.savefig(root / f"{stem}.pdf")
fig.savefig(root / f"{stem}.png", dpi=180)
