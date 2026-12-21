#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
.venv/bin/python src/train.py --model mlp --epochs 30 --out results/training/mlp
.venv/bin/python src/train.py --model cnn --epochs 30 --out results/training/cnn
.venv/bin/python src/train.py --model cnn --no-mask --epochs 30 --out results/training/cnn-no-mask
.venv/bin/python src/evaluate.py --checkpoint results/training/mlp/best.pt --out results/validation/mlp
.venv/bin/python src/evaluate.py --checkpoint results/training/cnn/best.pt --out results/validation/cnn
.venv/bin/python src/evaluate.py --checkpoint results/training/cnn-no-mask/best.pt --out results/validation/cnn-no-mask
