from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from savage_llm.data_prep import build_and_save_corpus, collect_texts_from_hf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare corpus and tokenizer for Savage AI LLM.")
    parser.add_argument("--dataset-name", type=str, required=True, help="HF dataset name, e.g. wikitext")
    parser.add_argument("--dataset-config", type=str, default=None, help="HF dataset config name")
    parser.add_argument("--text-field", type=str, default="text", help="Field containing raw text")
    parser.add_argument("--train-split", type=str, default="train", help="Train split")
    parser.add_argument("--val-split", type=str, default="validation", help="Validation split")
    parser.add_argument("--max-train-examples", type=int, default=None, help="Optional cap for train rows")
    parser.add_argument("--max-val-examples", type=int, default=None, help="Optional cap for val rows")
    parser.add_argument("--vocab-size", type=int, default=32000, help="BPE vocabulary size")
    parser.add_argument("--min-frequency", type=int, default=2, help="BPE min frequency")
    parser.add_argument("--out-dir", type=str, default="data/corpus", help="Output folder")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("[prepare] loading train split...")
    train_texts = collect_texts_from_hf(
        dataset_name=args.dataset_name,
        dataset_config=args.dataset_config,
        split=args.train_split,
        text_field=args.text_field,
        max_examples=args.max_train_examples,
    )
    print("[prepare] loading val split...")
    val_texts = collect_texts_from_hf(
        dataset_name=args.dataset_name,
        dataset_config=args.dataset_config,
        split=args.val_split,
        text_field=args.text_field,
        max_examples=args.max_val_examples,
    )
    print(f"[prepare] train_texts={len(train_texts):,} val_texts={len(val_texts):,}")

    metadata = build_and_save_corpus(
        train_texts=train_texts,
        val_texts=val_texts,
        out_dir=args.out_dir,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
    )
    print(f"[prepare] done: {args.out_dir}")
    print(f"[prepare] vocab={metadata['vocab_size']} train_tokens={metadata['train_tokens']:,}")
    print(f"[prepare] val_tokens={metadata['val_tokens']:,}")


if __name__ == "__main__":
    main()

