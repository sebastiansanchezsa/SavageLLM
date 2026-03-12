from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from savage_llm.mixed_corpus import build_mixed_corpus


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a high-quality mixed corpus (web+code+science+files) for Savage AI LLM."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/web_free_data_mix.yaml",
        help="YAML config for mixed corpus.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = build_mixed_corpus(args.config)
    print(f"[mix] done: {metadata['files']['train']}")
    print(f"[mix] vocab={metadata['vocab_size']}")
    print(f"[mix] train_tokens={metadata['train_tokens']:,} val_tokens={metadata['val_tokens']:,}")
    print(f"[mix] source_tokens={metadata['source_tokens']}")


if __name__ == "__main__":
    main()

