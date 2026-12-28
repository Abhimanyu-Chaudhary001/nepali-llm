"""Plot training and validation loss from the training logs.

Reads checkpoints/log.csv (losses measured at each evaluation) and
checkpoints/steps.csv (training loss of every step), and saves checkpoints/loss.png.
train.py calls plot_losses() after every evaluation, so the picture stays current
while training runs.

Usage:  python src/plot_loss.py
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write image files only, no window
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT / "checkpoints"

TRAIN_COLOR = "#257de0"
VAL_COLOR = "#f47230"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def plot_losses(log_path: Path = CKPT_DIR / "log.csv", steps_path: Path = CKPT_DIR / "steps.csv",
                out_path: Path = CKPT_DIR / "loss.png") -> Path | None:
    evals = read_csv(log_path)
    steps = read_csv(steps_path)
    if not evals and not steps:
        return None

    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT_2,
                         "xtick.color": TEXT_2, "ytick.color": TEXT_2})
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)

    # Training loss of every step: thin and light, it is noisy.
    if steps:
        ax.plot([float(r["epoch"]) for r in steps], [float(r["loss"]) for r in steps],
                color=TRAIN_COLOR, alpha=0.3, linewidth=1, label="train loss (each step)")

    # Measured train and val loss at each evaluation.
    if evals:
        ep = [float(r["epoch"]) for r in evals]
        tr = [float(r["train_loss"]) for r in evals]
        va = [float(r["val_loss"]) for r in evals]
        ax.plot(ep, tr, color=TRAIN_COLOR, linewidth=2, marker="o", markersize=5, label="train loss")
        ax.plot(ep, va, color=VAL_COLOR, linewidth=2, marker="o", markersize=5, label="validation loss")

        # Direct labels at the line ends; the higher line's label goes above, the lower one's below,
        # so they do not overlap when train and val are close.
        val_on_top = va[-1] >= tr[-1]
        ax.annotate(f"train {tr[-1]:.2f}", (ep[-1], tr[-1]), xytext=(10, -8 if val_on_top else 8),
                    textcoords="offset points", va="center", color=TEXT, fontsize=9)
        ax.annotate(f"val {va[-1]:.2f}", (ep[-1], va[-1]), xytext=(10, 8 if val_on_top else -8),
                    textcoords="offset points", va="center", color=TEXT, fontsize=9)
        best = min(range(len(va)), key=va.__getitem__)
        ax.plot(ep[best], va[best], marker="o", markersize=10, markerfacecolor="none",
                markeredgecolor=TEXT, markeredgewidth=1.5)
        ax.annotate(f"best val {va[best]:.2f}\n(epoch {ep[best]:.1f})", (ep[best], va[best]),
                    xytext=(0, 14), textcoords="offset points", ha="center", va="bottom",
                    color=TEXT, fontsize=9)

    ax.set_xlabel("epoch")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title("Nepali GPT: training and validation loss", loc="left", fontsize=12, color=TEXT)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.margins(x=0.1)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    path = plot_losses()
    print(f"saved {path}" if path else "no logs found in checkpoints/")
