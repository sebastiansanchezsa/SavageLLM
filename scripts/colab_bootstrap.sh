#!/usr/bin/env bash
set -euo pipefail

python -m pip install -r requirements.txt

# Build high-quality mixed corpus (general + code + science + optional local files)
python scripts/prepare_web_mix.py --config configs/web_free_data_mix.yaml

# Train and auto-resume from runs/savage_web_free_colab/checkpoints/last.pt
python scripts/train_resume.py --config configs/savage_web_free_colab.yaml

