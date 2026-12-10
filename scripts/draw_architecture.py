"""[ASSIGNMENT 4 · report figure]  Draw the MATS-Net layer-by-layer diagram with tensor shapes -> experiments/lab4_architecture.png"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]

BLOCKS = [  # (title, detail, output shape, colour, gap it solves)
    ("Input", "60 frames × 126 standardised MediaPipe values\n(2 hands × 21 landmarks × x, y, z)", "[B, 60, 126]", "#E8E8E8", ""),
    ("Hand-Geometry Normalisation (HGN)", "undo scaler → wrist-centred shape ÷ palm length\n+ wrist trajectory + velocity of both + presence flag",
     "[B, 60, 266]", "#F6D7A7", "G1 cross-device"),
    ("Stem", "1×1 Conv1D 266→128 + BatchNorm + GELU", "[B, 128, 60]", "#DCE6F2", ""),
    ("Multi-Scale Residual SE block ×2", "3 parallel Conv1D k=3, dilation 1 / 2 / 4 (64 ch each)\n→ concat 192 → 1×1 Conv → 128 → Squeeze-Excitation\n→ + residual skip → GELU → Dropout 0.2",
     "[B, 128, 60]", "#C9DDF0", "G3 similar signs\nG4 speed"),
    ("Temporal self-attention", "+ learned positional embedding [1, 60, 128]\nTransformer encoder layer: 4 heads, FFN 256, pre-norm",
     "[B, 60, 128]", "#D5E8D4", "G3 long-range\nmotion"),
    ("Attention pooling", "score = Linear(128→64) → tanh → Linear(64→1)\nsoftmax over 60 frames → weighted sum",
     "[B, 128]\n+ weights [B, 60]", "#B9DDB5", "replaces mean\npooling (XAI)"),
    ("Classifier head", "LayerNorm → Dropout 0.2 → Linear 128→67", "[B, 67] logits", "#E1D5E7", ""),
    ("Training only", "augmentation (rotate ±15°, scale, shift, mirror, time-crop, jitter, time-mask)\n+ label-smoothed cross-entropy (ε = 0.1)",
     "", "#F8CECC", "G2 over-fitting"),
]


def main():
    fig, ax = plt.subplots(figsize=(10, 12.5))
    ax.set_xlim(0, 10); ax.set_ylim(0, len(BLOCKS) * 1.55 + 0.7); ax.axis("off")
    y = len(BLOCKS) * 1.55 - 1.1
    for i, (title, detail, shape, colour, gap) in enumerate(BLOCKS):
        dashed = title == "Training only"
        box = FancyBboxPatch((0.3, y), 6.4, 1.15, boxstyle="round,pad=0.04", fc=colour, ec="#333333",
                             lw=1.2, ls="--" if dashed else "-")
        ax.add_patch(box)
        ax.text(0.5, y + 0.88, title, fontsize=11, weight="bold", va="center")
        ax.text(0.5, y + 0.4, detail, fontsize=8.3, va="center")
        if shape:
            ax.text(7.0, y + 0.58, shape, fontsize=10, family="monospace", va="center", weight="bold", color="#1F3B5C")
        if gap:
            ax.text(9.95, y + 0.58, gap, fontsize=8, va="center", ha="right", color="#A33", style="italic")
        if i < len(BLOCKS) - 2:
            ax.annotate("", xy=(3.5, y - 0.38), xytext=(3.5, y - 0.02), arrowprops=dict(arrowstyle="-|>", lw=1.4))
        y -= 1.55
    ax.text(5, len(BLOCKS) * 1.55 + 0.45, "MATS-Net — Motion-Aware Temporal-Spatial Network (0.40 M parameters)",
            ha="center", fontsize=13, weight="bold")
    ax.text(7.0, len(BLOCKS) * 1.55 - 0.25, "output tensor", fontsize=9, color="#1F3B5C")
    ax.text(9.95, len(BLOCKS) * 1.55 - 0.25, "Lab 3 gap addressed", fontsize=9, color="#A33", ha="right")
    out = ROOT / "experiments" / "lab4_architecture.png"
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(out)


if __name__ == "__main__":
    sys.exit(main())
