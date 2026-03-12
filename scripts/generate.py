from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from savage_llm.config import ModelConfig
from savage_llm.model import SavageGPT
from savage_llm.tokenizer import SavageTokenizer
from savage_llm.utils import select_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate text with Savage AI LLM checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--tokenizer", type=str, required=True)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def sample_next_token(
    logits: torch.Tensor,
    temperature: float,
    top_k: int,
    top_p: float,
) -> torch.Tensor:
    if temperature <= 0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    logits = logits / temperature

    if top_k > 0:
        k = min(top_k, logits.shape[-1])
        v, _ = torch.topk(logits, k=k)
        logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))

    probs = F.softmax(logits, dim=-1)

    if top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cdf = torch.cumsum(sorted_probs, dim=-1)
        remove = cdf > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
        sampled = torch.multinomial(sorted_probs, num_samples=1)
        return sorted_idx.gather(-1, sampled)

    return torch.multinomial(probs, num_samples=1)


@torch.no_grad()
def generate_text(
    model: SavageGPT,
    prompt_ids: list[int],
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    device: torch.device,
) -> list[int]:
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    for _ in range(max_new_tokens):
        idx_cond = ids[:, -model.cfg.max_seq_len :]
        logits, _ = model(idx_cond)
        next_logits = logits[:, -1, :]
        next_id = sample_next_token(next_logits, temperature=temperature, top_k=top_k, top_p=top_p)
        ids = torch.cat([ids, next_id], dim=1)
    return ids[0].tolist()


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    tokenizer = SavageTokenizer.load(args.tokenizer)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg_dict = ckpt.get("config", {})
    model_cfg = ModelConfig(**cfg_dict.get("model", {}))
    model = SavageGPT(model_cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    prompt_ids = tokenizer.encode(args.prompt, add_bos=False, add_eos=False)
    if not prompt_ids:
        bos_id = tokenizer.token_to_id("<bos>")
        eos_id = tokenizer.token_to_id("<eos>")
        fallback_id = bos_id if bos_id is not None else eos_id
        if fallback_id is None:
            raise ValueError("Prompt produced no tokens and tokenizer has no <bos>/<eos>.")
        prompt_ids = [fallback_id]
    all_ids = generate_text(
        model=model,
        prompt_ids=prompt_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        device=device,
    )
    text = tokenizer.decode(all_ids)
    print(text)


if __name__ == "__main__":
    main()
