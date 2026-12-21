"""Repeat MLP training on a second pulsar split under a wall-clock budget."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

SOURCE = Path("data/processed/v1/profiles.npz")
ROOT = Path("results/extension/alternate")
SPLIT_SEED = 20261222
MASK_SEEDS = (19100, 19200, 19300)
TRAIN_TIMEOUT_SECONDS = 55 * 60


def prepare():
    with np.load(SOURCE, allow_pickle=False) as source:
        profiles, split, pulsars = (source[key] for key in ("profiles", "split", "pulsar_id"))
    original_test = np.unique(pulsars[split == "test"])
    original_train = np.unique(pulsars[split == "train"])
    new_test = np.sort(np.random.default_rng(SPLIT_SEED).choice(
        original_train, size=len(original_test), replace=False))
    revised = split.copy()
    revised[np.isin(pulsars, original_test)] = "train"
    revised[np.isin(pulsars, new_test)] = "test"
    groups = {name: np.unique(pulsars[revised == name]).tolist()
              for name in ("train", "validation", "test")}
    assert set(groups["test"]).isdisjoint(original_test)
    assert len(set().union(*map(set, groups.values()))) == sum(map(len, groups.values()))
    summary = dict(split_seed=SPLIT_SEED, original_test_pulsars=original_test.tolist(),
                   samples=dict(Counter(revised.tolist())), pulsars=groups)
    data = ROOT / "profiles.npz"
    if data.exists():
        with np.load(data, allow_pickle=False) as prior:
            for key, value in (("profiles", profiles), ("split", revised), ("pulsar_id", pulsars)):
                np.testing.assert_array_equal(prior[key], value)
    else:
        np.savez_compressed(data, profiles=profiles, split=revised, pulsar_id=pulsars)
    (ROOT / "split.json").write_text(json.dumps(summary, indent=2) + "\n")
    return data


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    data = prepare()
    train = ROOT / "train"
    if not (train / "complete.json").is_file():
        start = time.monotonic()
        subprocess.run([sys.executable, "-u", "src/train.py", "--model", "mlp",
                        "--seed", "42", "--data", str(data), "--out", str(train)],
                       check=True, timeout=TRAIN_TIMEOUT_SECONDS)
        (ROOT / "timing.json").write_text(json.dumps(
            dict(training_seconds=round(time.monotonic()-start, 2),
                 training_timeout_seconds=TRAIN_TIMEOUT_SECONDS), indent=2) + "\n")
    for mask_seed in MASK_SEEDS:
        output = ROOT / "test" / str(mask_seed)
        if not (output / "summary.json").is_file():
            subprocess.run([sys.executable, "src/evaluate.py", "--data", str(data),
                            "--split", "test", "--mask-seed", str(mask_seed),
                            "--checkpoint", str(train / "best.pt"), "--out", str(output)],
                           check=True)


if __name__ == "__main__":
    main()
