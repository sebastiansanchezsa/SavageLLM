from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    vocab_size: int | None = None
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    ffn_mult: int = 4
    dropout: float = 0.1
    max_seq_len: int = 512
    bias: bool = False
    tie_weights: bool = True


@dataclass
class TrainingConfig:
    total_steps: int = 20000
    batch_size: int = 8
    grad_accum_steps: int = 8
    seq_len: int = 512
    lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 1000
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    eval_interval: int = 500
    eval_batches: int = 50
    save_interval: int = 500
    log_interval: int = 20
    amp_dtype: str = "bfloat16"
    compile: bool = False


@dataclass
class RunConfig:
    seed: int = 1337
    device: str = "auto"
    resume_from: str | None = None

    tokenizer_path: str = "data/tokenizer.json"
    train_tokens_path: str = "data/train.bin"
    val_tokens_path: str = "data/val.bin"
    out_dir: str = "runs/savage"

    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _load_dataclass(cls: type[Any], values: dict[str, Any]) -> Any:
    valid = {f.name for f in fields(cls)}
    filtered = {k: v for k, v in values.items() if k in valid}
    return cls(**filtered)


def load_run_config(path: str | Path) -> RunConfig:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    cfg = RunConfig(
        seed=raw.get("seed", 1337),
        device=raw.get("device", "auto"),
        resume_from=raw.get("resume_from"),
        tokenizer_path=raw.get("tokenizer_path", "data/tokenizer.json"),
        train_tokens_path=raw.get("train_tokens_path", "data/train.bin"),
        val_tokens_path=raw.get("val_tokens_path", "data/val.bin"),
        out_dir=raw.get("out_dir", "runs/savage"),
        model=_load_dataclass(ModelConfig, raw.get("model", {})),
        training=_load_dataclass(TrainingConfig, raw.get("training", {})),
    )
    return cfg
