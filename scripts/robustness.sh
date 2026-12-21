#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
for seed in 42 43 44; do
    for model in mlp cnn cnn-no-mask; do
        train="results/robustness/train/$seed/$model"
        if [ "$seed" = 42 ]; then
            train="results/training/$model"
        elif [ ! -f "$train/complete.json" ]; then
            case "$model" in
                cnn-no-mask) set -- --model cnn --no-mask ;;
                *) set -- --model "$model" ;;
            esac
            .venv/bin/python src/train.py "$@" --seed "$seed" --out "$train"
        fi
        for mask_seed in 19100 19200 19300; do
            out="results/robustness/test/$seed/$model/$mask_seed"
            if [ ! -f "$out/summary.json" ]; then
                .venv/bin/python src/evaluate.py --split test --checkpoint "$train/best.pt" --mask-seed "$mask_seed" --out "$out"
            fi
        done
    done
done
MPLBACKEND=Agg .venv/bin/python scripts/summarize_robustness.py
