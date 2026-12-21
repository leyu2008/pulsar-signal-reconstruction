"""Run matched expanded-data training with a shared 55-minute CPU time budget."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

DATA = Path("data/processed/v2/profiles.npz")
ROOT = Path("results/expanded")
VARIANTS = {"mlp": ["--model", "mlp"], "cnn": ["--model", "cnn"],
            "cnn-no-mask": ["--model", "cnn", "--no-mask"]}
TRAIN_SEEDS = (42, 43, 44)
MASK_SEEDS = (19100, 19200, 19300)
TRAIN_BUDGET = 55 * 60


def run(*args, timeout=None):
    subprocess.run([sys.executable, *map(str, args)], check=True, timeout=timeout,
                   env={**os.environ, "MPLBACKEND": "Agg"})


def main():
    if not DATA.is_file():
        raise FileNotFoundError(DATA)
    ROOT.mkdir(parents=True, exist_ok=True)
    timing = ROOT / "timing.json"
    elapsed = json.loads(timing.read_text())["training_seconds"] if timing.exists() else 0.0
    for seed in TRAIN_SEEDS:
        for model, args in VARIANTS.items():
            out = ROOT / "train" / str(seed) / model
            if (out / "complete.json").is_file():
                continue
            remaining = TRAIN_BUDGET - elapsed
            if remaining <= 0:
                raise TimeoutError("Expanded training exhausted its total CPU run budget")
            start = time.monotonic()
            try:
                run("-u", "src/train.py", *args, "--seed", seed, "--data", DATA,
                    "--out", out, timeout=remaining)
            finally:
                elapsed += time.monotonic() - start
                timing.write_text(json.dumps(dict(training_seconds=round(elapsed, 2),
                                                  training_budget_seconds=TRAIN_BUDGET), indent=2) + "\n")
    for seed in TRAIN_SEEDS:
        for model in VARIANTS:
            checkpoint = ROOT / "train" / str(seed) / model / "best.pt"
            for mask_seed in MASK_SEEDS:
                out = ROOT / "test" / str(seed) / model / str(mask_seed)
                if not (out / "summary.json").is_file():
                    run("src/evaluate.py", "--split", "test", "--data", DATA,
                        "--checkpoint", checkpoint, "--mask-seed", mask_seed, "--out", out)
    run("scripts/summarize_robustness.py", "--root", ROOT)
    run("scripts/compare_expansion.py")


if __name__ == "__main__":
    main()
