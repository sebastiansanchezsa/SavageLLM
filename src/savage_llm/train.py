from __future__ import annotations

import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .config import RunConfig
from .model import SavageGPT
from .tokenizer import SavageTokenizer
from .utils import ensure_dir, select_device, set_seed


def load_tokens(path: str | Path) -> np.memmap:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Token file not found: {path}")
    return np.memmap(path, dtype=np.uint32, mode="r")


def sample_batch(
    token_memmap: np.memmap,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = len(token_memmap) - seq_len - 1
    if max_start <= 0:
        raise ValueError(
            f"Not enough tokens ({len(token_memmap)}) for seq_len={seq_len}. "
            "Increase corpus size or reduce sequence length."
        )

    starts = torch.randint(0, max_start, (batch_size,))
    x = torch.empty((batch_size, seq_len), dtype=torch.long)
    y = torch.empty((batch_size, seq_len), dtype=torch.long)

    for i, start in enumerate(starts.tolist()):
        chunk = np.asarray(token_memmap[start : start + seq_len + 1], dtype=np.int64)
        x[i] = torch.from_numpy(chunk[:-1])
        y[i] = torch.from_numpy(chunk[1:])

    pin_memory = device.type == "cuda"
    if pin_memory:
        x = x.pin_memory()
        y = y.pin_memory()
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


def estimate_val_loss(
    model: SavageGPT,
    val_tokens: np.memmap,
    batch_size: int,
    seq_len: int,
    eval_batches: int,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> float:
    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for _ in range(eval_batches):
            xb, yb = sample_batch(val_tokens, batch_size, seq_len, device)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                _, loss = model(xb, yb)
            if loss is None:
                raise RuntimeError("Validation loss came as None.")
            losses.append(float(loss.detach().cpu()))
    model.train()
    return float(np.mean(losses))


def build_optimizer(model: SavageGPT, cfg: RunConfig) -> torch.optim.Optimizer:
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.dim() >= 2 and not name.endswith("bias"):
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    optim_groups = [
        {"params": decay_params, "weight_decay": cfg.training.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(
        optim_groups,
        lr=cfg.training.lr,
        betas=(cfg.training.beta1, cfg.training.beta2),
        fused=torch.cuda.is_available() and next(model.parameters()).is_cuda,
    )
    return optimizer


def get_lr(step: int, cfg: RunConfig) -> float:
    warmup = cfg.training.warmup_steps
    max_lr = cfg.training.lr
    min_lr = cfg.training.min_lr
    total = cfg.training.total_steps

    if step <= warmup:
        return max_lr * step / max(1, warmup)
    if step >= total:
        return min_lr

    progress = (step - warmup) / max(1, total - warmup)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine * (max_lr - min_lr)


def save_checkpoint(
    path: str | Path,
    model: SavageGPT,
    optimizer: torch.optim.Optimizer,
    step: int,
    best_val_loss: float,
    cfg: RunConfig,
) -> None:
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "best_val_loss": best_val_loss,
        "config": asdict(cfg),
    }
    torch.save(payload, path)


def load_checkpoint(
    path: str | Path,
    model: SavageGPT,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[int, float]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    step = int(ckpt.get("step", 0))
    best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
    return step, best_val_loss


def train(cfg: RunConfig) -> Path:
    set_seed(cfg.seed)
    device = select_device(cfg.device)
    out_dir = ensure_dir(cfg.out_dir)
    ckpt_dir = ensure_dir(out_dir / "checkpoints")

    tokenizer = SavageTokenizer.load(cfg.tokenizer_path)
    if cfg.model.vocab_size is None:
        cfg.model.vocab_size = tokenizer.vocab_size

    model = SavageGPT(cfg.model).to(device)
    if cfg.training.compile and hasattr(torch, "compile"):
        model = torch.compile(model)  # type: ignore[assignment]

    optimizer = build_optimizer(model, cfg)

    train_tokens = load_tokens(cfg.train_tokens_path)
    val_tokens = load_tokens(cfg.val_tokens_path)

    amp_dtype_name = cfg.training.amp_dtype.lower()
    amp_map = {"float16": torch.float16, "bfloat16": torch.bfloat16}
    use_amp = device.type == "cuda" and amp_dtype_name in amp_map
    amp_dtype = amp_map.get(amp_dtype_name, torch.bfloat16)
    scaler_enabled = use_amp and amp_dtype == torch.float16
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)

    start_step = 0
    best_val_loss = float("inf")
    if cfg.resume_from:
        start_step, best_val_loss = load_checkpoint(cfg.resume_from, model, optimizer)
        print(f"[resume] loaded checkpoint at step={start_step}")

    print(f"[device] {device}")
    print(f"[model] params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    print(f"[data] train_tokens={len(train_tokens):,} val_tokens={len(val_tokens):,}")

    t0 = time.time()
    for step in range(start_step, cfg.training.total_steps):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0

        for _ in range(cfg.training.grad_accum_steps):
            xb, yb = sample_batch(
                train_tokens,
                cfg.training.batch_size,
                cfg.training.seq_len,
                device,
            )
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                _, loss = model(xb, yb)
                if loss is None:
                    raise RuntimeError("Training loss came as None.")
                loss = loss / cfg.training.grad_accum_steps
            running_loss += float(loss.detach().cpu())
            scaler.scale(loss).backward()

        if cfg.training.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)

        scaler.step(optimizer)
        scaler.update()

        current_step = step + 1
        lr = get_lr(current_step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        if current_step % cfg.training.log_interval == 0:
            elapsed = time.time() - t0
            print(
                f"[train] step={current_step}/{cfg.training.total_steps} "
                f"loss={running_loss:.4f} lr={lr:.6g} time={elapsed:.1f}s"
            )

        need_eval = current_step % cfg.training.eval_interval == 0 or current_step == cfg.training.total_steps
        if need_eval:
            val_loss = estimate_val_loss(
                model,
                val_tokens,
                cfg.training.batch_size,
                cfg.training.seq_len,
                cfg.training.eval_batches,
                device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
            )
            ppl = math.exp(min(20.0, val_loss))
            print(f"[eval] step={current_step} val_loss={val_loss:.4f} ppl={ppl:.2f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_path = ckpt_dir / "best.pt"
                save_checkpoint(best_path, model, optimizer, current_step, best_val_loss, cfg)
                print(f"[ckpt] new best saved: {best_path}")

            last_path = ckpt_dir / "last.pt"
            save_checkpoint(last_path, model, optimizer, current_step, best_val_loss, cfg)

        if current_step % cfg.training.save_interval == 0:
            step_path = ckpt_dir / f"step_{current_step}.pt"
            save_checkpoint(step_path, model, optimizer, current_step, best_val_loss, cfg)
            print(f"[ckpt] saved: {step_path}")

    final_path = ckpt_dir / "last.pt"
    save_checkpoint(final_path, model, optimizer, cfg.training.total_steps, best_val_loss, cfg)
    print(f"[done] final checkpoint: {final_path}")
    return final_path
