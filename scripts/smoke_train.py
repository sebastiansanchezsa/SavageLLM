from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from savage_llm.config import ModelConfig, RunConfig, TrainingConfig
from savage_llm.data_prep import build_and_save_corpus
from savage_llm.train import train


def main() -> None:
    out_data = ROOT / "smoke_run" / "data"
    out_run = ROOT / "smoke_run" / "runs"

    train_texts = [
        "Savage AI LLM aprende rapido y genera texto coherente.",
        "Los transformers causales predicen el siguiente token en una secuencia.",
        "Entrenar desde cero requiere datos, compute y buenas practicas.",
        "Este smoke test valida el pipeline completo de tokenizacion y entrenamiento.",
        "La calidad final depende del corpus y del presupuesto de entrenamiento.",
    ] * 300
    val_texts = [
        "Savage AI LLM genera texto de prueba.",
        "La perplexity baja cuando el modelo aprende patrones utiles.",
    ] * 80

    metadata = build_and_save_corpus(
        train_texts=train_texts,
        val_texts=val_texts,
        out_dir=out_data,
        vocab_size=1000,
        min_frequency=1,
    )
    print(f"[smoke] prepared vocab={metadata['vocab_size']}")

    cfg = RunConfig(
        seed=123,
        device="auto",
        tokenizer_path=str(out_data / "tokenizer.json"),
        train_tokens_path=str(out_data / "train.bin"),
        val_tokens_path=str(out_data / "val.bin"),
        out_dir=str(out_run),
        model=ModelConfig(
            d_model=128,
            n_layers=4,
            n_heads=4,
            ffn_mult=4,
            dropout=0.0,
            max_seq_len=64,
            tie_weights=True,
        ),
        training=TrainingConfig(
            total_steps=40,
            batch_size=8,
            grad_accum_steps=2,
            seq_len=64,
            lr=5e-4,
            min_lr=1e-4,
            warmup_steps=5,
            eval_interval=20,
            eval_batches=10,
            save_interval=20,
            log_interval=10,
            amp_dtype="bfloat16",
            compile=False,
        ),
    )
    train(cfg)
    print("[smoke] training completed")


if __name__ == "__main__":
    main()

