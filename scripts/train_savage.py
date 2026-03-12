from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from savage_llm.config import load_run_config
from savage_llm.train import train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Savage AI LLM from scratch.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_run_config(args.config)
    train(cfg)


if __name__ == "__main__":
    main()

