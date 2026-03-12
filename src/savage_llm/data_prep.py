from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel as ByteLevelPreTokenizer
from tokenizers.trainers import BpeTrainer

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]


def collect_texts_from_hf(
    dataset_name: str,
    dataset_config: str | None,
    split: str,
    text_field: str,
    max_examples: int | None = None,
) -> list[str]:
    dataset = load_dataset(dataset_name, dataset_config, split=split)
    texts: list[str] = []
    for row in dataset:
        text = row.get(text_field)
        if not isinstance(text, str):
            continue
        text = text.strip()
        if not text:
            continue
        texts.append(text)
        if max_examples is not None and len(texts) >= max_examples:
            break
    return texts


def train_bpe_tokenizer(
    texts: Iterable[str],
    vocab_size: int = 32000,
    min_frequency: int = 2,
) -> Tokenizer:
    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = ByteLevelPreTokenizer(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    return tokenizer


def encode_texts(tokenizer: Tokenizer, texts: Iterable[str]) -> np.ndarray:
    eos_id = tokenizer.token_to_id("<eos>")
    if eos_id is None:
        raise ValueError("Tokenizer is missing <eos> token.")

    ids: list[int] = []
    for text in texts:
        encoded = tokenizer.encode(text).ids
        if not encoded:
            continue
        ids.extend(encoded)
        ids.append(eos_id)
    return np.asarray(ids, dtype=np.uint32)


def build_and_save_corpus(
    train_texts: list[str],
    val_texts: list[str],
    out_dir: str | Path,
    vocab_size: int,
    min_frequency: int,
) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    tokenizer = train_bpe_tokenizer(train_texts, vocab_size=vocab_size, min_frequency=min_frequency)
    tokenizer_path = out / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))

    train_tokens = encode_texts(tokenizer, train_texts)
    val_tokens = encode_texts(tokenizer, val_texts)

    train_path = out / "train.bin"
    val_path = out / "val.bin"
    train_tokens.tofile(train_path)
    val_tokens.tofile(val_path)

    metadata = {
        "vocab_size": tokenizer.get_vocab_size(),
        "special_tokens": {token: tokenizer.token_to_id(token) for token in SPECIAL_TOKENS},
        "train_tokens": int(train_tokens.shape[0]),
        "val_tokens": int(val_tokens.shape[0]),
        "dtype": "uint32",
        "files": {
            "tokenizer": str(tokenizer_path),
            "train": str(train_path),
            "val": str(val_path),
        },
    }
    metadata_path = out / "metadata.json"
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=True)

    return metadata
