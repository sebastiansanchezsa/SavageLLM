from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import yaml
from datasets import IterableDataset, load_dataset
from tokenizers import Tokenizer

from .data_prep import SPECIAL_TOKENS, train_bpe_tokenizer


@dataclass
class SourceSpec:
    name: str
    kind: str
    target_tokens: int
    tokenizer_examples: int
    min_chars: int
    max_chars: int

    dataset: str | None = None
    config: str | None = None
    split: str | None = None
    text_field: str | list[str] | None = None
    streaming: bool = False
    max_examples: int | None = None
    hf_kwargs: dict[str, Any] | None = None
    filters: dict[str, list[str]] | None = None
    shuffle_buffer: int = 10000

    path: str | None = None
    patterns: list[str] | None = None
    max_files: int | None = None
    encoding: str = "utf-8"
    required: bool = True


def load_mix_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _coerce_spec(raw: dict[str, Any], defaults: dict[str, Any]) -> SourceSpec:
    return SourceSpec(
        name=raw["name"],
        kind=raw.get("kind", "hf"),
        target_tokens=int(raw.get("target_tokens", defaults.get("target_tokens", 2_000_000))),
        tokenizer_examples=int(raw.get("tokenizer_examples", defaults.get("tokenizer_examples", 10_000))),
        min_chars=int(raw.get("min_chars", defaults.get("min_chars", 60))),
        max_chars=int(raw.get("max_chars", defaults.get("max_chars", 12_000))),
        dataset=raw.get("dataset"),
        config=raw.get("config"),
        split=raw.get("split", "train"),
        text_field=raw.get("text_field", "text"),
        streaming=bool(raw.get("streaming", False)),
        max_examples=raw.get("max_examples"),
        hf_kwargs=raw.get("hf_kwargs", {}),
        filters=raw.get("filters"),
        shuffle_buffer=int(raw.get("shuffle_buffer", defaults.get("shuffle_buffer", 10_000))),
        path=raw.get("path"),
        patterns=raw.get("patterns"),
        max_files=raw.get("max_files"),
        encoding=raw.get("encoding", "utf-8"),
        required=bool(raw.get("required", True)),
    )


def _safe_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = [v for v in value if isinstance(v, str)]
        return "".join(parts)
    return ""


def _extract_text(row: dict[str, Any], text_field: str | list[str] | None) -> str:
    if isinstance(text_field, list):
        parts = []
        for field in text_field:
            value = _safe_text(row.get(field))
            if value:
                parts.append(value)
        return "\n\n".join(parts)
    return _safe_text(row.get(text_field or "text"))


def _passes_filters(row: dict[str, Any], spec: SourceSpec) -> bool:
    if not spec.filters:
        return True
    for field, allowed_values in spec.filters.items():
        allowed = {str(v).lower() for v in allowed_values}
        value = row.get(field)
        if isinstance(value, list):
            row_values = {str(v).lower() for v in value}
            if not row_values.intersection(allowed):
                return False
        else:
            if str(value).lower() not in allowed:
                return False
    return True


def _clean_text(text: str, min_chars: int, max_chars: int) -> str:
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n").strip()
    if len(text) < min_chars:
        return ""
    if len(text) > max_chars:
        text = text[:max_chars]
    printable = sum(ch.isprintable() or ch in "\n\t" for ch in text)
    if printable / max(1, len(text)) < 0.9:
        return ""
    # Remove repeated blank lines while preserving structure for code/docs.
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _iter_hf_texts(spec: SourceSpec, seed: int) -> Iterator[str]:
    if not spec.dataset:
        raise ValueError(f"[{spec.name}] missing 'dataset' for HF source.")
    split = spec.split or "train"
    hf_kwargs = spec.hf_kwargs or {}
    ds = load_dataset(
        spec.dataset,
        spec.config,
        split=split,
        streaming=spec.streaming,
        **hf_kwargs,
    )

    if isinstance(ds, IterableDataset):
        ds = ds.shuffle(seed=seed, buffer_size=spec.shuffle_buffer)
        count = 0
        for row in ds:
            if not _passes_filters(row, spec):
                continue
            text = _extract_text(row, spec.text_field)
            text = _clean_text(text, spec.min_chars, spec.max_chars)
            if not text:
                continue
            yield text
            count += 1
            if spec.max_examples is not None and count >= spec.max_examples:
                break
        return

    if hasattr(ds, "shuffle"):
        ds = ds.shuffle(seed=seed)
    if spec.max_examples is not None:
        cap = min(len(ds), int(spec.max_examples))
        ds = ds.select(range(cap))

    for row in ds:
        if not _passes_filters(row, spec):
            continue
        text = _extract_text(row, spec.text_field)
        text = _clean_text(text, spec.min_chars, spec.max_chars)
        if text:
            yield text


def _extract_ipynb_text(path: Path) -> str:
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        data = json.load(f)
    parts: list[str] = []
    for cell in data.get("cells", []):
        src = cell.get("source", [])
        text = _safe_text(src)
        if text:
            parts.append(text)
    return "\n\n".join(parts)


def _iter_local_file_texts(spec: SourceSpec, seed: int) -> Iterator[str]:
    if not spec.path:
        raise ValueError(f"[{spec.name}] missing 'path' for local_files source.")
    base = Path(spec.path)
    patterns = spec.patterns or ["**/*.txt", "**/*.md", "**/*.py", "**/*.json", "**/*.ipynb", "**/*.csv"]

    files: list[Path] = []
    for pattern in patterns:
        files.extend(base.glob(pattern))
    files = [p for p in files if p.is_file()]
    rng = random.Random(seed)
    rng.shuffle(files)
    if spec.max_files is not None:
        files = files[: int(spec.max_files)]

    for file_path in files:
        try:
            if file_path.suffix.lower() == ".ipynb":
                text = _extract_ipynb_text(file_path)
            else:
                text = file_path.read_text(encoding=spec.encoding, errors="ignore")
            text = _clean_text(text, spec.min_chars, spec.max_chars)
            if text:
                yield text
        except Exception:
            continue


def iter_source_texts(spec: SourceSpec, seed: int) -> Iterator[str]:
    if spec.kind == "hf":
        yield from _iter_hf_texts(spec, seed=seed)
        return
    if spec.kind == "local_files":
        yield from _iter_local_file_texts(spec, seed=seed)
        return
    raise ValueError(f"Unsupported source kind: {spec.kind}")


def build_mixed_corpus(config_path: str | Path) -> dict[str, Any]:
    raw = load_mix_config(config_path)
    seed = int(raw.get("seed", 1337))
    rng = random.Random(seed)

    out_dir = Path(raw.get("out_dir", "data/web_mix"))
    out_dir.mkdir(parents=True, exist_ok=True)

    vocab_size = int(raw.get("vocab_size", 32_000))
    min_frequency = int(raw.get("min_frequency", 2))
    val_ratio = float(raw.get("val_ratio", 0.01))
    defaults = raw.get("defaults", {})

    raw_sources = raw.get("sources", [])
    if not raw_sources:
        raise ValueError("No sources configured.")
    specs = [_coerce_spec(src, defaults) for src in raw_sources]

    tokenizer_corpus: list[str] = []
    tokenizer_stats: dict[str, int] = {}
    for i, spec in enumerate(specs):
        collected = 0
        for text in iter_source_texts(spec, seed=seed + i):
            tokenizer_corpus.append(text)
            collected += 1
            if collected >= spec.tokenizer_examples:
                break
        tokenizer_stats[spec.name] = collected
        if collected == 0:
            if spec.required:
                raise RuntimeError(f"Source '{spec.name}' produced zero tokenizer samples.")
            print(f"[mix] optional source skipped at tokenizer stage: {spec.name}")
            continue

    tokenizer = train_bpe_tokenizer(tokenizer_corpus, vocab_size=vocab_size, min_frequency=min_frequency)
    tokenizer_path = out_dir / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))

    eos_id = tokenizer.token_to_id("<eos>")
    if eos_id is None:
        raise RuntimeError("Tokenizer missing <eos> token.")

    train_path = out_dir / "train.bin"
    val_path = out_dir / "val.bin"
    train_tokens = 0
    val_tokens = 0
    source_token_totals: dict[str, int] = {}
    source_doc_totals: dict[str, int] = {}

    with train_path.open("wb") as train_f, val_path.open("wb") as val_f:
        for i, spec in enumerate(specs):
            source_tokens = 0
            source_docs = 0
            for text in iter_source_texts(spec, seed=seed + 1000 + i):
                ids = tokenizer.encode(text).ids
                if not ids:
                    continue
                token_arr = np.asarray(ids + [eos_id], dtype=np.uint32)
                if rng.random() < val_ratio:
                    token_arr.tofile(val_f)
                    val_tokens += int(token_arr.size)
                else:
                    token_arr.tofile(train_f)
                    train_tokens += int(token_arr.size)
                source_tokens += int(token_arr.size)
                source_docs += 1
                if source_tokens >= spec.target_tokens:
                    break
            source_token_totals[spec.name] = source_tokens
            source_doc_totals[spec.name] = source_docs
            if source_docs == 0:
                if spec.required:
                    raise RuntimeError(f"Source '{spec.name}' produced zero documents after filtering.")
                print(f"[mix] optional source skipped at token writing stage: {spec.name}")

    metadata = {
        "seed": seed,
        "vocab_size": tokenizer.get_vocab_size(),
        "special_tokens": {token: tokenizer.token_to_id(token) for token in SPECIAL_TOKENS},
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "dtype": "uint32",
        "files": {
            "tokenizer": str(tokenizer_path),
            "train": str(train_path),
            "val": str(val_path),
        },
        "tokenizer_samples": tokenizer_stats,
        "source_tokens": source_token_totals,
        "source_docs": source_doc_totals,
        "sources": [spec.__dict__ for spec in specs],
    }
    metadata_path = out_dir / "metadata.json"
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=True)
    return metadata
