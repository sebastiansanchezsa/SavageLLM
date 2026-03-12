from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from savage_llm.config import ModelConfig
from savage_llm.model import SavageGPT
from savage_llm.train import estimate_val_loss
from savage_llm.utils import select_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Savage AI LLM checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint path")
    parser.add_argument("--val-bin", type=str, required=True, help="Validation .bin file")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--eval-batches", type=int, default=100)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = select_device(args.device)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg_dict = ckpt.get("config", {})
    model_cfg = ModelConfig(**cfg_dict.get("model", {}))
    model = SavageGPT(model_cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    val_tokens = np.memmap(args.val_bin, dtype=np.uint32, mode="r")

    val_loss = estimate_val_loss(
        model=model,
        val_tokens=val_tokens,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        eval_batches=args.eval_batches,
        device=device,
        use_amp=device.type == "cuda",
        amp_dtype=torch.bfloat16,
    )
    ppl = math.exp(min(20.0, val_loss))
    print(f"val_loss={val_loss:.4f}")
    print(f"perplexity={ppl:.2f}")


if __name__ == "__main__":
    main()
