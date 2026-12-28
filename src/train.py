"""Train the Nepali GPT-2 model on the tokenized corpus.

Reads random windows of tokens from tokens/train.bin, trains with AdamW
(linear warmup, then cosine decay of the learning rate), checks the loss on
tokens/val.bin from time to time, and saves checkpoints to checkpoints/.

Usage:
    python src/train.py                        # train with the defaults below
    python src/train.py --resume               # continue from checkpoints/last.pt
    python src/train.py --max-iters 20 --eval-interval 10   # quick test
    python src/train.py --train-fraction 0.001 --epochs 10   # 0.1% of the data, 10 epochs

With --epochs, the model is evaluated at the end of every epoch: train and val
loss, a text sample and the model's top predictions are printed. Logs go to
checkpoints/log.csv (each evaluation) and checkpoints/steps.csv (each step), and
checkpoints/loss.png is redrawn after every evaluation.

Default model: 6 blocks, 6 heads, d_model 384, context 256 (about 17M parameters).
Tokens per optimizer step = batch_size * grad_accum * context_length
                          = 32 * 2 * 256 = 16,384 with the defaults.
One pass over the 88M training tokens is about 5,360 steps (~45-60 min on an M5 Mac).

GPT-2 small instead: --n-layers 12 --n-heads 12 --d-model 768 --context-length 1024
--batch-size 4 --grad-accum 16 --lr 6e-4 --min-lr 6e-5
"""

import argparse
import csv
import json
import math
import signal
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch

from evaluate import evaluate_model
from generate import generate_text, show_predictions
from model import GPT, GPTConfig
from plot_loss import plot_losses

ROOT = Path(__file__).resolve().parent.parent
TOKENS = ROOT / "tokens"
CKPT_DIR = ROOT / "checkpoints"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Model
    p.add_argument("--n-layers", type=int, default=6)
    p.add_argument("--n-heads", type=int, default=6)
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--context-length", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.0)
    # Batch
    p.add_argument("--batch-size", type=int, default=32, help="sequences per forward pass")
    p.add_argument("--grad-accum", type=int, default=2, help="forward passes per optimizer step")
    # Data
    p.add_argument("--train-fraction", type=float, default=1.0,
                   help="use only the first part of train.bin, e.g. 0.001 for 0.1%%")
    # Optimizer and schedule
    p.add_argument("--max-iters", type=int, default=5360, help="optimizer steps (~1 pass over the data)")
    p.add_argument("--epochs", type=float, default=None,
                   help="train this many passes over the (fraction of the) data; sets --max-iters "
                        "and evaluates at the end of every epoch")
    p.add_argument("--stop-after-epoch", type=float, default=None,
                   help="save and exit at the end of this epoch, keeping the learning-rate schedule of "
                        "--epochs; continue later with --resume (to train in parts, with breaks)")
    p.add_argument("--lr", type=float, default=1e-3, help="peak learning rate (small models take a higher one)")
    p.add_argument("--min-lr", type=float, default=1e-4, help="learning rate at the end of cosine decay")
    p.add_argument("--warmup-iters", type=int, default=200)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    # Evaluation, logging, checkpoints
    p.add_argument("--eval-interval", type=int, default=500)
    p.add_argument("--eval-iters", type=int, default=50, help="batches per split (train and val) at each evaluation")
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--sample-tokens", type=int, default=60, help="tokens to generate at each eval, 0 for none")
    p.add_argument("--sample-prompt", default="नेपाल", help="text the sample at each eval starts from")
    p.add_argument("--show-steps", type=int, default=5,
                   help="at each eval, tokens shown with the model's top predictions, 0 for none")
    p.add_argument("--resume", action="store_true", help="continue from checkpoints/last.pt")
    # System
    p.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    p.add_argument("--dtype", default="auto", help="auto, bfloat16, float16 or float32")
    p.add_argument("--compile", action="store_true", help="use torch.compile (CUDA only)")
    p.add_argument("--seed", type=int, default=1337)
    return p.parse_args()


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype(name: str, device: str) -> torch.dtype:
    if name != "auto":
        return getattr(torch, name)
    if device == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device == "mps":
        return torch.bfloat16
    return torch.float32


class Batches:
    """Random (input, target) windows from a flat uint16 token file."""

    def __init__(self, path: Path, context_length: int, batch_size: int, device: str, fraction: float = 1.0):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        if fraction < 1.0:
            self.data = self.data[: int(len(self.data) * fraction)]
        self.t = context_length
        self.b = batch_size
        self.device = device

    def get(self) -> tuple[torch.Tensor, torch.Tensor]:
        ix = np.random.randint(0, len(self.data) - self.t - 1, size=self.b)
        x = np.stack([self.data[i : i + self.t] for i in ix]).astype(np.int64)
        y = np.stack([self.data[i + 1 : i + 1 + self.t] for i in ix]).astype(np.int64)
        x, y = torch.from_numpy(x), torch.from_numpy(y)
        if self.device == "cuda":
            return x.pin_memory().to(self.device, non_blocking=True), y.pin_memory().to(self.device, non_blocking=True)
        return x.to(self.device), y.to(self.device)


def lr_at(step: int, args: argparse.Namespace) -> float:
    """Linear warmup, then cosine decay from lr to min_lr."""
    if step < args.warmup_iters:
        return args.lr * (step + 1) / args.warmup_iters
    if step >= args.max_iters:
        return args.min_lr
    progress = (step - args.warmup_iters) / max(1, args.max_iters - args.warmup_iters)
    return args.min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (args.lr - args.min_lr)


def make_optimizer(model: GPT, args: argparse.Namespace, device: str) -> torch.optim.AdamW:
    # Weight decay on matrices (linear layers, embeddings), not on biases or layer norm weights.
    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.dim() >= 2]
    no_decay = [p for p in params if p.dim() < 2]
    groups = [
        {"params": decay, "weight_decay": args.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8, fused=(device == "cuda"))


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = pick_device(args.device)
    dtype = pick_dtype(args.dtype, device)
    autocast = nullcontext() if dtype == torch.float32 else torch.autocast(device_type=device, dtype=dtype)
    # float16 needs loss scaling so small gradients do not underflow; bfloat16 does not.
    scaler = torch.amp.GradScaler(device, enabled=(dtype == torch.float16))
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    meta = json.loads((TOKENS / "meta.json").read_text())
    sp = spm.SentencePieceProcessor(model_file=str(ROOT / meta["tokenizer"]))
    train = Batches(TOKENS / "train.bin", args.context_length, args.batch_size, device, args.train_fraction)
    train_data = train.data
    val_data = np.memmap(TOKENS / "val.bin", dtype=np.uint16, mode="r")

    CKPT_DIR.mkdir(exist_ok=True)
    last_path, best_path = CKPT_DIR / "last.pt", CKPT_DIR / "best.pt"
    log_path, steps_path = CKPT_DIR / "log.csv", CKPT_DIR / "steps.csv"

    tokens_per_step = args.batch_size * args.grad_accum * args.context_length
    steps_per_epoch = len(train_data) / tokens_per_step
    if args.epochs is not None:
        args.max_iters = max(1, round(args.epochs * steps_per_epoch))
        # Evaluate at step 0 (untrained) and at the end of every epoch.
        eval_steps = {0} | {round(k * steps_per_epoch) for k in range(1, math.ceil(args.epochs) + 1)}
    else:
        eval_steps = set(range(0, args.max_iters + 1, args.eval_interval))
    eval_steps = {s for s in eval_steps if s < args.max_iters}  # the end of training is always evaluated
    stop_step = args.max_iters
    if args.stop_after_epoch is not None:
        stop_step = min(args.max_iters, max(1, round(args.stop_after_epoch * steps_per_epoch)))

    config = GPTConfig(
        vocab_size=meta["vocab_size"],
        context_length=args.context_length,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_model=args.d_model,
        dropout=args.dropout,
    )
    step, best_val = 0, float("inf")

    if args.resume:
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        config = GPTConfig(**ckpt["config"])
        model = GPT(config).to(device)
        model.load_state_dict(ckpt["model"])
        optimizer = make_optimizer(model, args, device)
        optimizer.load_state_dict(ckpt["optimizer"])
        step, best_val = ckpt["step"], ckpt["best_val"]
        print(f"resumed from {last_path} at step {step} (best val {best_val:.4f})")
        # The checkpoint was saved right after an evaluation; do not repeat it at the same point.
        eval_steps = {s for s in eval_steps if abs(s - step) > 1}
    else:
        model = GPT(config).to(device)
        optimizer = make_optimizer(model, args, device)

    raw_model = model
    if args.compile and device == "cuda":
        model = torch.compile(model)

    print(f"device {device}, dtype {str(dtype).replace('torch.', '')}")
    print(f"model {raw_model.num_params() / 1e6:.1f}M params, {config.n_layers} blocks, "
          f"d_model {config.d_model}, {config.n_heads} heads, context {config.context_length}")
    print(f"{tokens_per_step:,} tokens per step, {args.max_iters} steps "
          f"= {tokens_per_step * args.max_iters / 1e6:.0f}M tokens "
          f"({tokens_per_step * args.max_iters / len(train_data):.2f} epochs)")
    if stop_step < args.max_iters:
        print(f"this run stops at step {stop_step} (epoch {stop_step / steps_per_epoch:.2f}); "
              f"continue with --resume")
    print(f"training data {len(train_data):,} tokens ({args.train_fraction:.2%} of train.bin), "
          f"{steps_per_epoch:.1f} steps per epoch")

    def save(path: Path) -> None:
        torch.save({
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": config.__dict__,
            "step": step,
            "best_val": best_val,
            "args": vars(args),
        }, path)

    new_log = not log_path.exists() or not args.resume
    log_file = open(log_path, "w" if new_log else "a", newline="")
    log = csv.writer(log_file)
    steps_file = open(steps_path, "w" if new_log else "a", newline="")
    steps_log = csv.writer(steps_file)
    if new_log:
        log.writerow(["step", "epoch", "train_loss", "val_loss", "train_perplexity", "val_perplexity",
                      "train_accuracy", "val_accuracy", "lr", "time_s"])
        steps_log.writerow(["step", "epoch", "loss", "lr"])

    def report(final: bool = False) -> None:
        """Evaluate train and val, log and plot the losses, save checkpoints, and show predictions."""
        nonlocal best_val
        epoch = step / steps_per_epoch
        label = f"epoch {epoch:.2f} (step {step}/{args.max_iters})"
        print(f"\n{'=' * 20} {'final, ' if final else ''}{label} {'=' * 20}")

        r = evaluate_model(raw_model, train_data, val_data, config.context_length, args.batch_size,
                           device, autocast, max_batches=args.eval_iters)
        tr, v = r["train"], r["val"]
        print(f"loss       train {tr['loss']:.4f} | val {v['loss']:.4f}")
        print(f"perplexity train {tr['perplexity']:.1f} | val {v['perplexity']:.1f}")
        print(f"accuracy   train {tr['accuracy']:.2%} | val {v['accuracy']:.2%}")
        log.writerow([step, f"{epoch:.4f}", f"{tr['loss']:.4f}", f"{v['loss']:.4f}", f"{tr['perplexity']:.2f}",
                      f"{v['perplexity']:.2f}", f"{tr['accuracy']:.4f}", f"{v['accuracy']:.4f}",
                      f"{lr_at(step, args):.2e}", f"{time.time() - start:.0f}"])
        log_file.flush()
        steps_file.flush()

        if v["loss"] < best_val:
            best_val = v["loss"]
            save(best_path)
            print(f"saved {best_path.name} (best val {best_val:.4f})")
        save(last_path)
        plot = plot_losses(log_path, steps_path, CKPT_DIR / "loss.png")
        if plot:
            print(f"updated {plot.relative_to(ROOT)}")

        if args.sample_tokens > 0:
            text = generate_text(raw_model, sp, args.sample_prompt, args.sample_tokens,
                                 device=device, autocast=autocast)
            print(f"\nsample: {text}")
        if args.show_steps > 0:
            print("\nwhat the model predicts next (most likely token picked at each step):")
            show_predictions(raw_model, sp, args.sample_prompt, args.show_steps, top_n=3, greedy=True,
                             device=device, autocast=autocast)
        print()

    model.train()
    x, y = train.get()
    t0 = time.time()
    start = time.time()
    try:
        # A stop signal (e.g. `kill <pid>`, or the hardware watchdog) ends training after the
        # current step; the model is then saved to last.pt without a final evaluation.
        stop_requested = []
        signal.signal(signal.SIGTERM, lambda *_: stop_requested.append(True))
        while step < stop_step and not stop_requested:
            lr = lr_at(step, args)
            for g in optimizer.param_groups:
                g["lr"] = lr

            # Evaluate, sample and save a checkpoint.
            if step in eval_steps:
                report()
                t0 = time.time()

            # One optimizer step = grad_accum forward/backward passes.
            loss_sum = 0.0
            for _ in range(args.grad_accum):
                with autocast:
                    _, loss = model(x, y)
                    loss = loss / args.grad_accum
                x, y = train.get()  # load the next batch while the GPU works
                scaler.scale(loss).backward()
                loss_sum += loss.item()

            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            steps_log.writerow([step, f"{step / steps_per_epoch:.4f}", f"{loss_sum:.4f}", f"{lr:.2e}"])

            if step % args.log_interval == 0 or step == stop_step:
                n = step % args.log_interval or args.log_interval
                dt = (time.time() - t0) / n
                t0 = time.time()
                eta = dt * (stop_step - step)
                eta_text = f"{eta / 3600:.1f}h" if eta >= 3600 else f"{eta / 60:.0f}min"
                print(f"epoch {step / steps_per_epoch:5.2f} | step {step}/{args.max_iters} "
                      f"({step / args.max_iters:4.0%}) | loss {loss_sum:.4f} | lr {lr:.2e} | "
                      f"grad norm {grad_norm:.2f} | {dt:.2f}s/step, {tokens_per_step / dt:,.0f} tok/s | "
                      f"eta {eta_text}")
    except KeyboardInterrupt:
        print("\nstopped by user")

    if stop_requested:
        save(last_path)
        log_file.close()
        steps_file.close()
        print(f"\nstop signal received: saved {last_path.relative_to(ROOT)} at step {step} "
              f"(epoch {step / steps_per_epoch:.2f}); continue with --resume")
        sys.exit(3)

    # Final evaluation, checkpoint and plot.
    report(final=True)
    log_file.close()
    steps_file.close()
    print(f"done in {(time.time() - start) / 60:.1f} min, best val loss {best_val:.4f}")
    print(f"checkpoints: {last_path.relative_to(ROOT)}, {best_path.relative_to(ROOT)}; "
          f"plot: {(CKPT_DIR / 'loss.png').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
