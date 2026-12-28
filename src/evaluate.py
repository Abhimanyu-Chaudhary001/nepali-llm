"""Evaluate the Nepali GPT model on the training and validation tokens.

evaluate_model() returns results for both splits: {"train": {...}, "val": {...}}.
For each split, the token file is cut into non-overlapping windows of
context_length tokens and these are measured over every predicted token:
    loss        average cross-entropy (lower is better)
    perplexity  exp(loss): roughly how many tokens the model is choosing between
    accuracy    share of positions where the top-scoring token is the correct next token

The windows are fixed, not random, so results from different checkpoints can be
compared directly. max_batches limits each split to that many batches of evenly
spaced windows across the whole file; train.bin is too large to evaluate in full.

A train loss much lower than the val loss means the model is memorizing the
training text (overfitting) rather than learning Nepali in general.

train.py calls evaluate_model() during training. Run this file to evaluate a
saved checkpoint:

    python src/evaluate.py                                  # checkpoints/best.pt, 100 batches per split
    python src/evaluate.py --checkpoint checkpoints/last.pt --max-batches 0   # every window (slow on train)
"""

import argparse
import json
import math
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import GPT, GPTConfig

ROOT = Path(__file__).resolve().parent.parent
TOKENS = ROOT / "tokens"


@torch.no_grad()
def evaluate_model(
    model: GPT,
    train_data: np.ndarray | str | Path,
    val_data: np.ndarray | str | Path,
    context_length: int,
    batch_size: int = 8,
    device: str = "cpu",
    autocast=None,
    max_batches: int | None = 100,
) -> dict:
    """Return {"train": metrics, "val": metrics}, each with loss, perplexity, accuracy and tokens.

    max_batches: batches per split (evenly spaced windows); None evaluates every window.
    """
    was_training = model.training
    model.eval()
    results = {
        "train": evaluate_split(model, train_data, context_length, batch_size, device, autocast, max_batches),
        "val": evaluate_split(model, val_data, context_length, batch_size, device, autocast, max_batches),
    }
    if was_training:
        model.train()
    return results


@torch.no_grad()
def evaluate_split(
    model: GPT,
    data: np.ndarray | str | Path,
    context_length: int,
    batch_size: int = 8,
    device: str = "cpu",
    autocast=None,
    max_batches: int | None = None,
) -> dict:
    """Return loss, perplexity, next-token accuracy and token count on one token file or array."""
    if not isinstance(data, np.ndarray):
        data = np.memmap(data, dtype=np.uint16, mode="r")
    autocast = autocast or nullcontext()

    # Window i covers tokens [s, s + context_length] (inputs and the targets shifted by one).
    starts = np.arange(0, len(data) - context_length - 1, context_length)
    n_batches = math.ceil(len(starts) / batch_size)
    if max_batches is not None and max_batches < n_batches:
        keep = np.linspace(0, len(starts) - 1, max_batches * batch_size).round().astype(int)
        starts = starts[np.unique(keep)]

    total_loss, total_correct, total_tokens = 0.0, 0, 0
    for i in range(0, len(starts), batch_size):
        batch = starts[i : i + batch_size]
        x = np.stack([data[s : s + context_length] for s in batch]).astype(np.int64)
        y = np.stack([data[s + 1 : s + 1 + context_length] for s in batch]).astype(np.int64)
        x, y = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)

        with autocast:
            logits, _ = model(x)
        logits = logits.float().view(-1, logits.size(-1))
        targets = y.view(-1)
        total_loss += F.cross_entropy(logits, targets, reduction="sum").item()
        total_correct += (logits.argmax(dim=-1) == targets).sum().item()
        total_tokens += targets.numel()

    loss = total_loss / total_tokens
    return {
        "loss": loss,
        "perplexity": math.exp(loss),
        "accuracy": total_correct / total_tokens,
        "tokens": total_tokens,
    }


def load_model(path: Path, device: str) -> tuple[GPT, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = GPT(GPTConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    return model, ckpt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "best.pt")
    p.add_argument("--train-data", type=Path, default=TOKENS / "train.bin")
    p.add_argument("--val-data", type=Path, default=TOKENS / "val.bin")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-batches", type=int, default=100,
                   help="batches per split, evenly spaced; 0 evaluates every window")
    p.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    args = p.parse_args()

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    autocast = (torch.autocast(device_type=args.device, dtype=torch.bfloat16)
                if args.device in ("cuda", "mps") else nullcontext())

    model, ckpt = load_model(args.checkpoint, args.device)
    vocab_size = json.loads((TOKENS / "meta.json").read_text())["vocab_size"]
    print(f"checkpoint {args.checkpoint} (step {ckpt['step']})")

    r = evaluate_model(model, args.train_data, args.val_data, model.config.context_length,
                       args.batch_size, args.device, autocast, args.max_batches or None)
    print(f"{'':12}{'train':>12}{'val':>12}  random guessing")
    print(f"{'tokens':12}{r['train']['tokens']:>12,}{r['val']['tokens']:>12,}")
    print(f"{'loss':12}{r['train']['loss']:>12.4f}{r['val']['loss']:>12.4f}  {math.log(vocab_size):.4f}")
    print(f"{'perplexity':12}{r['train']['perplexity']:>12.2f}{r['val']['perplexity']:>12.2f}  {vocab_size:,}")
    print(f"{'accuracy':12}{r['train']['accuracy']:>12.2%}{r['val']['accuracy']:>12.2%}  "
          f"{1 / vocab_size:.4%}")


if __name__ == "__main__":
    main()
