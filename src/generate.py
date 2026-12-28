"""Generate Nepali text with the trained model, and show how it predicts.

generate_text()     continues a prompt and returns the text.
show_predictions()  prints, for each new token, the model's top candidates with
                    their probabilities and the token it picked.

In the training data every document ends with EOS (id 3) and no BOS is used, so
the model knows "a new document starts here" only from EOS. Both functions
therefore put EOS before the prompt.

Usage:
    python src/generate.py --prompt "नेपाल"                      # 3 samples + step-by-step predictions
    python src/generate.py --prompt "काठमाडौं" --num-samples 5 --max-new-tokens 200
    python src/generate.py --show-steps 0                         # samples only, empty prompt
"""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import sentencepiece as spm
import torch
import torch.nn.functional as F

from model import GPT, GPTConfig

ROOT = Path(__file__).resolve().parent.parent
TOKENS = ROOT / "tokens"
EOS_ID = 3


def encode_prompt(sp: spm.SentencePieceProcessor, prompt: str, device: str) -> torch.Tensor:
    ids = [EOS_ID] + (sp.encode(prompt) if prompt else [])
    return torch.tensor([ids], dtype=torch.long, device=device)


@torch.no_grad()
def generate_text(
    model: GPT,
    sp: spm.SentencePieceProcessor,
    prompt: str = "",
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: int | None = 50,
    device: str = "cpu",
    autocast=None,
) -> str:
    """Return prompt followed by the model's continuation (stops early at EOS).

    temperature: below 1 is safer and more repetitive, above 1 more varied and more random.
    top_k: sample only from the k most likely tokens (None for all 16,000).
    """
    was_training = model.training
    model.eval()
    idx = encode_prompt(sp, prompt, device)
    with autocast or nullcontext():
        out = model.generate(idx, max_new_tokens, temperature=temperature, top_k=top_k, eos_id=EOS_ID)
    if was_training:
        model.train()
    ids = [t for t in out[0, 1:].tolist() if t != EOS_ID]
    return sp.decode(ids)


def token_label(sp: spm.SentencePieceProcessor, token_id: int) -> str:
    """Readable form of one token. A token that starts a new word is shown with a leading '▁'."""
    if token_id == EOS_ID:
        return "<end of text>"
    return sp.id_to_piece(token_id)


@torch.no_grad()
def show_predictions(
    model: GPT,
    sp: spm.SentencePieceProcessor,
    prompt: str = "",
    n_steps: int = 10,
    top_n: int = 5,
    temperature: float = 0.8,
    top_k: int | None = 50,
    greedy: bool = False,
    device: str = "cpu",
    autocast=None,
) -> str:
    """Generate n_steps tokens, printing the top_n candidates at each step and which one was picked.

    The probabilities shown are the model's own (temperature 1, all tokens), so they
    show what the model believes. The pick is sampled with temperature and top_k,
    as generate_text() does, or is the most likely token when greedy is True.
    Returns the final text.
    """
    was_training = model.training
    model.eval()
    idx = encode_prompt(sp, prompt, device)
    ctx = model.config.context_length

    print(f"prompt: {prompt!r}")
    for step in range(1, n_steps + 1):
        with autocast or nullcontext():
            logits, _ = model(idx[:, -ctx:])
        logits = logits[0, -1].float()
        probs = F.softmax(logits, dim=-1)

        if greedy:
            next_id = int(probs.argmax())
        else:
            scaled = logits / max(temperature, 1e-8)
            if top_k is not None:
                kth = torch.topk(scaled, min(top_k, scaled.numel())).values[-1]
                scaled[scaled < kth] = -float("inf")
            next_id = int(torch.multinomial(F.softmax(scaled, dim=-1), 1))

        top_p, top_i = torch.topk(probs, top_n)
        text_so_far = sp.decode([t for t in idx[0, 1:].tolist() if t != EOS_ID])
        print(f"\nstep {step}  text so far: {text_so_far[-60:]!r}")
        for rank, (p, i) in enumerate(zip(top_p.tolist(), top_i.tolist()), 1):
            mark = "  <- picked" if i == next_id else ""
            print(f"  {rank}. {token_label(sp, i):<20} {p:7.2%}{mark}")
        if next_id not in top_i.tolist():
            print(f"     {token_label(sp, next_id):<20} {probs[next_id].item():7.2%}  <- picked (outside top {top_n})")

        idx = torch.cat([idx, torch.tensor([[next_id]], device=device)], dim=1)
        if next_id == EOS_ID:
            print("  (model ended the text)")
            break

    if was_training:
        model.train()
    final = sp.decode([t for t in idx[0, 1:].tolist() if t != EOS_ID])
    print(f"\nresult: {final}")
    return final


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "best.pt")
    p.add_argument("--prompt", default="नेपाल")
    p.add_argument("--num-samples", type=int, default=3)
    p.add_argument("--max-new-tokens", type=int, default=100)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50, help="0 to sample from all tokens")
    p.add_argument("--show-steps", type=int, default=10, help="step-by-step predictions to print, 0 for none")
    p.add_argument("--top-n", type=int, default=5, help="candidates shown per step")
    p.add_argument("--greedy", action="store_true", help="step-by-step view picks the most likely token")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    args = p.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    autocast = (torch.autocast(device_type=args.device, dtype=torch.bfloat16)
                if args.device in ("cuda", "mps") else nullcontext())
    top_k = args.top_k or None

    meta = json.loads((TOKENS / "meta.json").read_text())
    sp = spm.SentencePieceProcessor(model_file=str(ROOT / meta["tokenizer"]))
    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    model = GPT(GPTConfig(**ckpt["config"])).to(args.device)
    model.load_state_dict(ckpt["model"])
    print(f"checkpoint {args.checkpoint} (step {ckpt['step']}, best val loss {ckpt['best_val']:.4f})")

    for i in range(1, args.num_samples + 1):
        text = generate_text(model, sp, args.prompt, args.max_new_tokens, args.temperature, top_k,
                             args.device, autocast)
        print(f"\n--- sample {i} ---\n{text}")

    if args.show_steps > 0:
        print("\n=== how the model predicts, token by token ===")
        show_predictions(model, sp, args.prompt, args.show_steps, args.top_n, args.temperature, top_k,
                         args.greedy, args.device, autocast)


if __name__ == "__main__":
    main()
