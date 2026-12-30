"""
Generate publication-grade diagrams and result figures for the ViT-From-Scratch
presentation and walkthrough guide.

Outputs (saved to outputs/figures/ at 300 DPI):
    01_vit_architecture.png              - End-to-end ViT schematic with tensor shapes
    02_patch_tokenization.png            - Real CIFAR-10 image -> 8x8 patches -> tokens
    03_self_attention_mechanism.png      - Scaled dot-product & multi-head attention
    04_training_curves.png               - Train/Val loss, accuracy, and LR schedule
    05_confusion_matrix.png              - Confusion matrix + per-class F1/accuracy
    06_positional_embedding_similarity.png - Learned 8x8 grid of cosine similarities
    07_attention_maps.png                - Attention rollout & per-head [CLS] attention
    08_sample_predictions.png            - Correct & misclassified test samples
    09_parameter_breakdown.png           - Trainable parameter distribution chart
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import torch
import torch.nn.functional as F

# Cohesive academic palette
NAVY = "#0F172A"
BLUE = "#2563EB"
BLUE_LIGHT = "#DBEAFE"
TEAL = "#0D9488"
TEAL_LIGHT = "#CCFBF1"
AMBER = "#D97706"
AMBER_LIGHT = "#FEF3C7"
PURPLE = "#7C3AED"
PURPLE_LIGHT = "#EDE9FE"
ROSE = "#E11D48"
ROSE_LIGHT = "#FFE4E6"
SLATE = "#334155"
MUTED = "#64748B"
BG_CARD = "#F8FAFC"
BORDER = "#CBD5E1"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": BORDER,
    "axes.linewidth": 0.9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def denormalize(img_tensor: torch.Tensor, mean, std) -> np.ndarray:
    """Convert normalized CHW tensor to float RGB HWC array in [0, 1]."""
    img = img_tensor.clone().cpu().numpy()
    mean_arr = np.array(mean)[:, None, None]
    std_arr = np.array(std)[:, None, None]
    img = img * std_arr + mean_arr
    img = np.clip(img, 0.0, 1.0)
    return np.transpose(img, (1, 2, 0))


def draw_box(ax, x, y, w, h, title, subtitle="", facecolor=BLUE_LIGHT,
             edgecolor=BLUE, title_color=NAVY, fontsize=10, lw=1.6, radius=0.18):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.04,rounding_size={radius}",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=lw, zorder=3
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center",
                fontsize=fontsize - 1.6, color=SLATE, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=title_color, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, label="", label_offset=(0, 0.22), color=SLATE, lw=1.6, fontsize=8.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>",
        mutation_scale=12,
        color=color, linewidth=lw, zorder=2
    )
    ax.add_patch(arr)
    if label:
        ax.text((x1 + x2) / 2 + label_offset[0], (y1 + y2) / 2 + label_offset[1],
                label, ha="center", va="center", fontsize=fontsize, color=NAVY,
                fontfamily="DejaVu Sans Mono", zorder=5,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88))


def fig_01_architecture(out_path: Path):
    """End-to-end ViT-Tiny architecture diagram with exact tensor shapes."""
    fig, ax = plt.subplots(figsize=(13.5, 5.4), dpi=300)
    ax.set_xlim(0, 15.5)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    ax.text(7.75, 5.82, "Vision Transformer (ViT-Tiny) Architecture — CIFAR-10 Pipeline",
            ha="center", va="center", fontsize=14.5, fontweight="bold", color=NAVY)
    ax.text(7.75, 5.42, "Pure PyTorch Implementation  |  Patch Size P = 4  |  Embed Dim D = 192  |  Depth L = 6  |  Heads H = 3  |  2.69M Parameters",
            ha="center", va="center", fontsize=9.5, color=MUTED)

    # Main horizontal flow (top row)
    y_main = 2.95
    bh = 1.55

    # Input image representation
    draw_box(ax, 0.25, y_main, 1.50, bh, "Input Image", "RGB 32 x 32\nC = 3",
             facecolor="#F1F5F9", edgecolor=NAVY)
    draw_arrow(ax, 1.79, y_main + bh / 2, 2.38, y_main + bh / 2, "(B,3,32,32)", (0, 0.98), fontsize=7.6)

    # Patchify + Linear Proj
    draw_box(ax, 2.42, y_main, 1.88, bh, "Patch Embedding", "Conv2d (k=4, s=4)\n64 patches (8x8)",
             facecolor=BLUE_LIGHT, edgecolor=BLUE)
    draw_arrow(ax, 4.34, y_main + bh / 2, 4.92, y_main + bh / 2, "(B,64,192)", (0, 0.98), fontsize=7.6)

    # [CLS] + Pos Embed
    draw_box(ax, 4.96, y_main, 1.98, bh, "[CLS] + Pos Emb", "Prepend [CLS] token\n+ 1D Pos (65x192)",
             facecolor=PURPLE_LIGHT, edgecolor=PURPLE)
    draw_arrow(ax, 6.98, y_main + bh / 2, 7.56, y_main + bh / 2, "(B,65,192)", (0, 0.98), fontsize=7.6)

    # Encoder Stack (outer frame)
    enc_frame = FancyBboxPatch(
        (7.60, 2.55), 3.10, 2.35,
        boxstyle="round,pad=0.05,rounding_size=0.2",
        facecolor="#F0FDFA", edgecolor=TEAL, linewidth=2.0, linestyle="--", zorder=1
    )
    ax.add_patch(enc_frame)
    ax.text(9.15, 4.66, "Transformer Encoder  (L = 6x)",
            ha="center", va="center", fontsize=10, fontweight="bold", color=TEAL)

    draw_box(ax, 7.84, 3.72, 2.62, 0.66, "LN → Multi-Head Attn (3 heads)", "",
             facecolor=TEAL_LIGHT, edgecolor=TEAL, fontsize=8.8)
    draw_box(ax, 7.84, 2.74, 2.62, 0.66, "LN → MLP (192 → 768 → 192)", "",
             facecolor=AMBER_LIGHT, edgecolor=AMBER, fontsize=8.8)
    ax.text(9.15, 3.56, "+ Residual", ha="center", va="center", fontsize=7.5, color=TEAL, fontweight="bold")

    draw_arrow(ax, 10.74, y_main + bh / 2, 11.30, y_main + bh / 2, "(B,65,192)", (0, 0.98), fontsize=7.6)

    # Norm + Extract CLS
    draw_box(ax, 11.34, y_main, 1.78, bh, "Final LN +\nSelect [CLS]", "x[:, 0] token\nsummarizes image",
             facecolor=AMBER_LIGHT, edgecolor=AMBER)
    draw_arrow(ax, 13.16, y_main + bh / 2, 13.68, y_main + bh / 2, "(B,192)", (0, 0.98), fontsize=7.6)

    # MLP Head
    draw_box(ax, 13.72, y_main, 1.50, bh, "Linear Head", "192 → 10\nClass Logits",
             facecolor=ROSE_LIGHT, edgecolor=ROSE)

    # Bottom zoom-in panel: Detailed Pre-Norm Encoder Block
    panel = FancyBboxPatch(
        (0.4, 0.25), 14.7, 1.98,
        boxstyle="round,pad=0.05,rounding_size=0.18",
        facecolor=BG_CARD, edgecolor=BORDER, linewidth=1.2, zorder=1
    )
    ax.add_patch(panel)
    ax.text(0.75, 1.98, "Zoom-In: Single Pre-Norm Transformer Encoder Block",
            ha="left", va="center", fontsize=10, fontweight="bold", color=NAVY)
    ax.text(14.8, 1.98, "z' = MHSA(LN(z)) + z    |    z_out = MLP(LN(z')) + z'",
            ha="right", va="center", fontsize=8.6, color=MUTED, fontfamily="DejaVu Sans Mono")

    yy = 0.62
    bh2 = 0.78
    draw_box(ax, 0.75, yy, 1.35, bh2, "Input z_{l-1}", "(B,65,192)", "#F1F5F9", NAVY, fontsize=8.6)
    draw_arrow(ax, 2.13, yy + bh2 / 2, 2.58, yy + bh2 / 2)
    draw_box(ax, 2.62, yy, 1.15, bh2, "LayerNorm", "norm1", "#E2E8F0", SLATE, fontsize=8.6)
    draw_arrow(ax, 3.80, yy + bh2 / 2, 4.25, yy + bh2 / 2)
    draw_box(ax, 4.29, yy, 1.75, bh2, "MHSA (H=3)", "d_k = 64", TEAL_LIGHT, TEAL, fontsize=8.6)
    draw_arrow(ax, 6.07, yy + bh2 / 2, 6.52, yy + bh2 / 2)
    draw_box(ax, 6.56, yy, 0.90, bh2, "+ DropPath", "Residual", "#FFFFFF", TEAL, fontsize=7.8)

    # Clean curved skip arcs using FancyArrowPatch (no giant heads!)
    arc1 = FancyArrowPatch(
        (1.42, yy + bh2 + 0.04), (7.01, yy + bh2 + 0.04),
        connectionstyle="arc3,rad=-0.16",
        arrowstyle="-|>", mutation_scale=11,
        color=TEAL, lw=1.6, zorder=4
    )
    ax.add_patch(arc1)
    ax.text(4.22, 1.69, "Skip Connection 1", ha="center", va="center",
            fontsize=7.8, color=TEAL, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.1", fc=BG_CARD, ec="none"))

    draw_arrow(ax, 7.49, yy + bh2 / 2, 7.98, yy + bh2 / 2)
    draw_box(ax, 8.02, yy, 1.15, bh2, "LayerNorm", "norm2", "#E2E8F0", SLATE, fontsize=8.6)
    draw_arrow(ax, 9.20, yy + bh2 / 2, 9.65, yy + bh2 / 2)
    draw_box(ax, 9.69, yy, 2.00, bh2, "MLP (GELU)", "192 → 768 → 192", AMBER_LIGHT, AMBER, fontsize=8.6)
    draw_arrow(ax, 11.72, yy + bh2 / 2, 12.17, yy + bh2 / 2)
    draw_box(ax, 12.21, yy, 0.90, bh2, "+ DropPath", "Residual", "#FFFFFF", AMBER, fontsize=7.8)
    draw_arrow(ax, 13.14, yy + bh2 / 2, 13.60, yy + bh2 / 2)
    draw_box(ax, 13.64, yy, 1.15, bh2, "Output z_l", "(B,65,192)", "#F1F5F9", NAVY, fontsize=8.6)

    arc2 = FancyArrowPatch(
        (7.01, yy + bh2 + 0.04), (12.66, yy + bh2 + 0.04),
        connectionstyle="arc3,rad=-0.16",
        arrowstyle="-|>", mutation_scale=11,
        color=AMBER, lw=1.6, zorder=4
    )
    ax.add_patch(arc2)
    ax.text(9.84, 1.69, "Skip Connection 2", ha="center", va="center",
            fontsize=7.8, color=AMBER, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.1", fc=BG_CARD, ec="none"))

    plt.tight_layout(pad=0.3)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def fig_02_patch_tokenization(sample_data: dict, out_path: Path):
    """Visualize a real CIFAR-10 image split into 8x8 patches and projected to tokens."""
    img = denormalize(sample_data["images"][0], sample_data["mean"], sample_data["std"])
    cls_name = sample_data["classes"][sample_data["labels"][0].item()]

    fig = plt.figure(figsize=(13.0, 4.6), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.25, 1.45], wspace=0.22)

    # Panel 1: Original Image with 4x4 patch grid overlay
    ax1 = fig.add_subplot(gs[0])
    ax1.imshow(img, interpolation="nearest")
    for k in range(0, 33, 4):
        ax1.axhline(k - 0.5, color="white", lw=0.9, alpha=0.85)
        ax1.axvline(k - 0.5, color="white", lw=0.9, alpha=0.85)
    # Highlight one patch (row 3, col 4)
    rect = mpatches.Rectangle((15.5, 11.5), 4, 4, fill=False, edgecolor="#FACC15", lw=2.6)
    ax1.add_patch(rect)
    ax1.set_title(f"1. Input Image (32×32×3)\nClass: '{cls_name}'  |  8×8 Patch Grid",
                  fontsize=10.5, fontweight="bold", color=NAVY, pad=8)
    ax1.set_xticks([]); ax1.set_yticks([])

    # Panel 2: Grid of separated 4x4 patches
    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor("#F1F5F9")
    canvas_size = 8 * 4 + 7 * 1  # 1px gap between patches
    grid_img = np.ones((canvas_size, canvas_size, 3)) * 0.94
    for r in range(8):
        for c in range(8):
            patch = img[r * 4:(r + 1) * 4, c * 4:(c + 1) * 4]
            y0, x0 = r * 5, c * 5
            grid_img[y0:y0 + 4, x0:x0 + 4] = patch
    ax2.imshow(grid_img, interpolation="nearest")
    rect2 = mpatches.Rectangle((4 * 5 - 0.5, 3 * 5 - 0.5), 4, 4, fill=False, edgecolor="#FACC15", lw=2.4)
    ax2.add_patch(rect2)
    ax2.set_title("2. Non-Overlapping 4×4 Patches\n64 Patches  (each 4×4×3 = 48 values)",
                  fontsize=10.5, fontweight="bold", color=NAVY, pad=8)
    ax2.set_xticks([]); ax2.set_yticks([])

    # Panel 3: Token Sequence Schematic ([CLS] + 64 projected tokens + pos emb)
    ax3 = fig.add_subplot(gs[2])
    ax3.set_xlim(0, 10)
    ax3.set_ylim(0, 6.2)
    ax3.axis("off")
    ax3.set_title("3. Linear Projection + [CLS] + Pos Emb\nFinal Sequence Shape: (B, 65, 192)",
                  fontsize=10.5, fontweight="bold", color=NAVY, pad=8)

    # Row labels and token boxes
    tokens_to_show = [
        ("[CLS]", AMBER_LIGHT, AMBER, "0"),
        ("P_1", BLUE_LIGHT, BLUE, "1"),
        ("P_2", BLUE_LIGHT, BLUE, "2"),
        ("P_3", BLUE_LIGHT, BLUE, "3"),
        ("...", "#F1F5F9", MUTED, "..."),
        ("P_64", BLUE_LIGHT, BLUE, "64"),
    ]
    start_x = 0.25
    bw, gap = 1.38, 0.22
    for i, (lbl, fc, ec, pos_idx) in enumerate(tokens_to_show):
        x = start_x + i * (bw + gap)
        # Patch embedding box
        draw_box(ax3, x, 3.65, bw, 1.05, lbl, "D=192" if lbl != "..." else "",
                 fc, ec, fontsize=9.0, radius=0.14)
        # Plus sign
        if lbl != "...":
            ax3.text(x + bw / 2, 3.15, "+", ha="center", va="center",
                     fontsize=14, fontweight="bold", color=SLATE)
        # Pos emb box
        draw_box(ax3, x, 2.05, bw, 0.80, f"E_pos[{pos_idx}]" if lbl != "..." else "...",
                 "", PURPLE_LIGHT if lbl != "..." else "#F1F5F9",
                 PURPLE if lbl != "..." else MUTED, fontsize=6.6, radius=0.12)
        # Arrow down
        if lbl != "...":
            draw_arrow(ax3, x + bw / 2, 2.00, x + bw / 2, 1.48, color=SLATE, lw=1.2)
        # Final token box
        draw_box(ax3, x, 0.45, bw, 0.95, f"z_0[{pos_idx}]" if lbl != "..." else "...",
                 "192-d" if lbl != "..." else "",
                 TEAL_LIGHT if lbl != "..." else "#F1F5F9",
                 TEAL if lbl != "..." else MUTED, fontsize=8.0, radius=0.12)

    ax3.text(5.0, 5.25, "Conv2d(3, 192, k=4, s=4)  ≡  Flatten(48) → Linear(48, 192)",
             ha="center", va="center", fontsize=8.8, color=BLUE,
             fontfamily="DejaVu Sans Mono",
             bbox=dict(boxstyle="round,pad=0.28", fc=BLUE_LIGHT, ec=BLUE, lw=0.9))

    plt.suptitle("From Image Pixels to Transformer Tokens", fontsize=13.5, fontweight="bold", color=NAVY, y=1.02)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def fig_03_self_attention(out_path: Path):
    """Clean diagram of Scaled Dot-Product & Multi-Head Self-Attention."""
    fig, ax = plt.subplots(figsize=(13.2, 5.0), dpi=300)
    ax.set_xlim(0, 15.0)
    ax.set_ylim(0, 5.8)
    ax.axis("off")

    ax.text(7.5, 5.42, "Inside Multi-Head Self-Attention (MHSA)",
            ha="center", va="center", fontsize=14.5, fontweight="bold", color=NAVY)
    ax.text(7.5, 5.02, "Attention(Q, K, V) = softmax( Q Kᵀ / √d_k ) · V      |      D = 192,  H = 3 heads,  d_k = 64 per head",
            ha="center", va="center", fontsize=9.8, color=MUTED, fontfamily="DejaVu Sans Mono")

    # Left: Input -> QKV split
    draw_box(ax, 0.35, 2.05, 1.85, 1.45, "LayerNorm(x)", "(B, 65, 192)", "#F1F5F9", NAVY, fontsize=9.6)
    draw_arrow(ax, 2.24, 2.775, 2.82, 2.775, "W_qkv", (0, 0.30))
    draw_box(ax, 2.86, 2.05, 1.85, 1.45, "Linear (D→3D)", "192 → 576\nSplit 3 heads", "#E2E8F0", SLATE, fontsize=9.2)

    # Three branches: Q, K, V
    y_q, y_k, y_v = 3.65, 2.38, 1.10
    draw_arrow(ax, 4.75, 3.05, 5.38, y_q + 0.40, color=BLUE)
    draw_arrow(ax, 4.75, 2.78, 5.38, y_k + 0.40, color=TEAL)
    draw_arrow(ax, 4.75, 2.50, 5.38, y_v + 0.40, color=AMBER)

    draw_box(ax, 5.42, y_q, 1.75, 0.80, "Query (Q)", "(B, 3, 65, 64)", BLUE_LIGHT, BLUE, fontsize=9.2)
    draw_box(ax, 5.42, y_k, 1.75, 0.80, "Key (K)", "(B, 3, 65, 64)", TEAL_LIGHT, TEAL, fontsize=9.2)
    draw_box(ax, 5.42, y_v, 1.75, 0.80, "Value (V)", "(B, 3, 65, 64)", AMBER_LIGHT, AMBER, fontsize=9.2)

    # MatMul Q @ K^T
    draw_arrow(ax, 7.21, y_q + 0.40, 7.90, 3.30, color=BLUE)
    draw_arrow(ax, 7.21, y_k + 0.40, 7.90, 3.05, color=TEAL)
    draw_box(ax, 7.94, 2.68, 1.95, 1.10, "Q @ Kᵀ  /  √64", "Scores: (B,3,65,65)\nScale = 1/8 = 0.125", PURPLE_LIGHT, PURPLE, fontsize=8.8)

    # Softmax + Dropout
    draw_arrow(ax, 9.93, 3.23, 10.38, 3.23, color=PURPLE)
    draw_box(ax, 10.42, 2.68, 1.55, 1.10, "Softmax", "Row sum = 1\n+ Attn Drop", ROSE_LIGHT, ROSE, fontsize=9.2)

    # Multiply by V
    draw_arrow(ax, 11.20, 2.64, 11.20, 2.02, color=ROSE)
    draw_arrow(ax, 7.21, y_v + 0.40, 10.22, 1.50, color=AMBER)
    draw_box(ax, 10.26, 1.02, 1.88, 0.96, "Attn @ V", "Weighted sum\n(B, 3, 65, 64)", TEAL_LIGHT, TEAL, fontsize=9.2)

    # Concat heads + Linear proj
    draw_arrow(ax, 12.18, 1.50, 12.66, 2.38, color=SLATE)
    draw_box(ax, 12.70, 2.05, 1.95, 1.45, "Concat Heads\n+ Linear Proj", "(B,65,192)\nMixes all 3 heads", BLUE_LIGHT, BLUE, fontsize=9.0)

    # Explanatory callout bar at bottom
    callout = FancyBboxPatch(
        (0.35, 0.22), 14.3, 0.56,
        boxstyle="round,pad=0.04,rounding_size=0.14",
        facecolor=BG_CARD, edgecolor=BORDER, lw=1.0
    )
    ax.add_patch(callout)
    ax.text(7.5, 0.50,
            "Why divide by √d_k?  Without scaling, dot-product variance grows as d_k (=64), pushing softmax into flat regions with vanishing gradients.",
            ha="center", va="center", fontsize=8.9, color=SLATE, fontweight="bold")

    plt.tight_layout(pad=0.3)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def fig_04_training_curves(history: dict, metrics: dict, out_path: Path):
    """Plot Loss, Accuracy, and Cosine Warmup LR schedule."""
    epochs = history["epoch"]
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2), dpi=300)

    # 1. Loss
    ax = axes[0]
    ax.plot(epochs, history["train_loss"], color=BLUE, lw=2.2, label="Train Loss (smooth=0.1)")
    ax.plot(epochs, history["val_loss"], color=ROSE, lw=2.2, label="Val Loss (standard CE)")
    ax.set_title("Cross-Entropy Loss", fontsize=11.5, fontweight="bold", color=NAVY, pad=8)
    ax.set_xlabel("Epoch", color=SLATE)
    ax.set_ylabel("Loss", color=SLATE)
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(frameon=True, facecolor="white", edgecolor=BORDER, fontsize=8.5)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # 2. Accuracy
    ax = axes[1]
    ax.plot(epochs, history["train_acc"], color=BLUE, lw=2.2, label="Train Accuracy")
    ax.plot(epochs, history["val_acc"], color=TEAL, lw=2.4, label="Val Accuracy")
    best_ep = metrics["best_epoch"]
    best_acc = metrics["best_val_acc"]
    ax.scatter([best_ep], [best_acc], color=AMBER, s=75, zorder=5,
               label=f"Best: {best_acc:.2f}% (Ep {best_ep})")
    ax.axhline(best_acc, color=AMBER, ls=":", lw=1.2, alpha=0.8)
    ax.set_title("Classification Accuracy (%)", fontsize=11.5, fontweight="bold", color=NAVY, pad=8)
    ax.set_xlabel("Epoch", color=SLATE)
    ax.set_ylabel("Accuracy (%)", color=SLATE)
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(frameon=True, facecolor="white", edgecolor=BORDER, fontsize=8.5, loc="lower right")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # 3. LR Schedule
    ax = axes[2]
    ax.plot(epochs, [x * 1e3 for x in history["lr"]], color=PURPLE, lw=2.4)
    ax.fill_between(epochs, 0, [x * 1e3 for x in history["lr"]], color=PURPLE, alpha=0.12)
    ax.set_title("Learning Rate Schedule", fontsize=11.5, fontweight="bold", color=NAVY, pad=8)
    ax.set_xlabel("Epoch", color=SLATE)
    ax.set_ylabel("LR (×10⁻³)", color=SLATE)
    ax.text(0.55, 0.78, "5-epoch Linear Warmup\n+ Cosine Decay",
            transform=ax.transAxes, fontsize=8.8, color=PURPLE, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc=PURPLE_LIGHT, ec=PURPLE, lw=0.8))
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    plt.suptitle(
        f"Training Dynamics — ViT-Tiny From Scratch on CIFAR-10 ({metrics['epochs']} Epochs, {metrics['device']})",
        fontsize=12.8, fontweight="bold", color=NAVY, y=1.03
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def fig_05_confusion_matrix(metrics: dict, out_path: Path):
    """Normalized confusion matrix + per-class F1 score horizontal bar chart."""
    classes = metrics["classes"]
    cm = np.array(metrics["confusion_matrix"], dtype=float)
    cm_norm = cm / cm.sum(axis=1, keepdims=True) * 100.0
    f1s = [metrics["classification_report"][c]["f1-score"] * 100.0 for c in classes]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=300,
                                   gridspec_kw={"width_ratios": [1.45, 1.0]})

    im = ax1.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)
    ax1.set_xticks(range(10)); ax1.set_yticks(range(10))
    ax1.set_xticklabels(classes, rotation=38, ha="right", fontsize=9)
    ax1.set_yticklabels(classes, fontsize=9)
    ax1.set_xlabel("Predicted Class", fontsize=10.5, color=NAVY, fontweight="bold")
    ax1.set_ylabel("True Class", fontsize=10.5, color=NAVY, fontweight="bold")
    ax1.set_title("Normalized Confusion Matrix (%)", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)

    for i in range(10):
        for j in range(10):
            val = cm_norm[i, j]
            if val >= 2.0 or i == j:
                color = "white" if val > 52 else NAVY
                ax1.text(j, i, f"{val:.0f}", ha="center", va="center",
                         fontsize=8.2, color=color, fontweight="bold" if i == j else "normal")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.042, pad=0.03)
    cbar.set_label("Recall (%)", fontsize=9, color=SLATE)

    # Right: per-class F1 score sorted
    order = np.argsort(f1s)
    sorted_cls = [classes[i] for i in order]
    sorted_f1 = [f1s[i] for i in order]
    bar_colors = [ROSE if v < 70 else (AMBER if v < 80 else TEAL) for v in sorted_f1]
    bars = ax2.barh(sorted_cls, sorted_f1, color=bar_colors, edgecolor="none", height=0.68)
    for bar, v in zip(bars, sorted_f1):
        ax2.text(v + 0.8, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%",
                 va="center", fontsize=8.8, fontweight="bold", color=NAVY)
    ax2.axvline(metrics["best_val_acc"], color=BLUE, ls="--", lw=1.4,
                label=f"Overall Acc: {metrics['best_val_acc']:.2f}%")
    ax2.set_xlim(0, 105)
    ax2.set_ylim(-1.15, 9.65)
    ax2.set_xlabel("F1-Score (%)", fontsize=10.5, color=NAVY, fontweight="bold")
    ax2.set_title("Per-Class F1-Score (Test Set, N=10,000)", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax2.grid(axis="x", alpha=0.3, linestyle="--")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=8.8)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def fig_06_positional_embedding(sample_data: dict, out_path: Path):
    """Recreate Figure 7 of Dosovitskiy et al. (2020): 8x8 grid of pos-embed cosine similarities."""
    pos = sample_data["pos_embed"][0, 1:, :]  # (64, D), excluding [CLS] token
    pos_norm = F.normalize(pos.float(), p=2, dim=-1)
    sim = (pos_norm @ pos_norm.T).numpy()     # (64, 64)

    fig, axes = plt.subplots(8, 8, figsize=(6.8, 6.8), dpi=300)
    for r in range(8):
        for c in range(8):
            idx = r * 8 + c
            ax = axes[r, c]
            im = ax.imshow(sim[idx].reshape(8, 8), cmap="viridis", vmin=-0.5, vmax=1.0)
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#E2E8F0")
                spine.set_linewidth(0.5)

    fig.subplots_adjust(wspace=0.06, hspace=0.06, right=0.88, top=0.90)
    cax = fig.add_axes([0.90, 0.14, 0.025, 0.72])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Cosine Similarity", fontsize=10, color=NAVY)
    fig.suptitle(
        "Learned 1D Positional Embedding Similarity (8×8 Patch Grid)\n"
        "Model automatically discovers 2D spatial row/column locality without hardcoding it",
        fontsize=11.0, fontweight="bold", color=NAVY, y=0.975
    )
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def fig_07_attention_maps(sample_data: dict, out_path: Path):
    """Display original images, Attention Rollout overlay, and 3 individual heads from final layer."""
    images = sample_data["images"]
    labels = sample_data["labels"]
    preds = sample_data["preds"]
    probs = sample_data["probs"]
    rollout = sample_data["rollout"]
    last_attn = sample_data["last_layer_attn"]  # (M, H, 65, 65)
    classes = sample_data["classes"]
    mean, std = sample_data["mean"], sample_data["std"]

    # Pick 4 diverse correctly-classified images
    chosen = []
    seen_cls = set()
    for i in range(sample_data["n_balanced"]):
        if preds[i].item() == labels[i].item() and labels[i].item() not in seen_cls:
            chosen.append(i)
            seen_cls.add(labels[i].item())
        if len(chosen) == 4:
            break
    if len(chosen) < 4:
        chosen = [0, 2, 4, 6]

    fig, axes = plt.subplots(4, 5, figsize=(12.0, 9.2), dpi=300)
    col_titles = [
        "Input Image",
        "Attention Rollout\n(All 6 Layers)",
        "Last Layer\nHead 1 ([CLS])",
        "Last Layer\nHead 2 ([CLS])",
        "Last Layer\nHead 3 ([CLS])",
    ]
    for c, title in enumerate(col_titles):
        axes[0, c].set_title(title, fontsize=10.2, fontweight="bold", color=NAVY, pad=8)

    for row, idx in enumerate(chosen):
        img = denormalize(images[idx], mean, std)
        gt = classes[labels[idx].item()]
        pr = classes[preds[idx].item()]
        conf = probs[idx, preds[idx].item()].item() * 100.0

        # Col 0: Raw image
        ax = axes[row, 0]
        ax.imshow(img, interpolation="bicubic")
        ax.set_ylabel(f"GT: {gt}\nPred: {pr} ({conf:.0f}%)",
                      fontsize=9.2, fontweight="bold", color=TEAL if gt == pr else ROSE)
        ax.set_xticks([]); ax.set_yticks([])

        # Col 1: Attention rollout upsampled to 32x32
        rmap = F.interpolate(
            rollout[idx].unsqueeze(0).unsqueeze(0).float(),
            size=(32, 32), mode="bicubic", align_corners=False
        )[0, 0].numpy()
        rmap = np.clip(rmap, 0, 1)
        ax = axes[row, 1]
        ax.imshow(img, interpolation="bicubic")
        ax.imshow(rmap, cmap="inferno", alpha=0.55)
        ax.set_xticks([]); ax.set_yticks([])

        # Cols 2-4: Individual heads in last layer
        for h in range(3):
            hmap = last_attn[idx, h, 0, 1:].reshape(8, 8).float()
            hmap = hmap / (hmap.max() + 1e-8)
            hmap = F.interpolate(
                hmap.unsqueeze(0).unsqueeze(0),
                size=(32, 32), mode="bicubic", align_corners=False
            )[0, 0].numpy()
            ax = axes[row, 2 + h]
            ax.imshow(img, interpolation="bicubic")
            ax.imshow(np.clip(hmap, 0, 1), cmap="jet", alpha=0.52)
            ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle(
        "What Does the Vision Transformer Look At? — [CLS] Self-Attention Visualization",
        fontsize=13.2, fontweight="bold", color=NAVY, y=0.99
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def fig_08_sample_predictions(sample_data: dict, out_path: Path):
    """Show 8 correct + 4 misclassified CIFAR-10 test samples."""
    images = sample_data["images"]
    labels = sample_data["labels"]
    preds = sample_data["preds"]
    probs = sample_data["probs"]
    classes = sample_data["classes"]
    mean, std = sample_data["mean"], sample_data["std"]
    n_bal = sample_data["n_balanced"]

    correct_idxs = [i for i in range(n_bal) if preds[i] == labels[i]][:8]
    wrong_idxs = [i for i in range(n_bal, len(labels)) if preds[i] != labels[i]][:4]
    grid_idxs = correct_idxs + wrong_idxs

    fig, axes = plt.subplots(3, 4, figsize=(10.5, 7.6), dpi=300)
    for k, ax in enumerate(axes.flat):
        if k >= len(grid_idxs):
            ax.axis("off")
            continue
        idx = grid_idxs[k]
        img = denormalize(images[idx], mean, std)
        gt = classes[labels[idx].item()]
        pr = classes[preds[idx].item()]
        conf = probs[idx, preds[idx].item()].item() * 100.0
        ok = gt == pr
        ax.imshow(img, interpolation="bicubic")
        color = TEAL if ok else ROSE
        status = "✓" if ok else "✗"
        ax.set_title(f"{status} Pred: {pr} ({conf:.1f}%)\nTrue: {gt}",
                     fontsize=9.2, fontweight="bold", color=color, pad=5)
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2.4)
        ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle(
        "Qualitative CIFAR-10 Test Predictions  (Top 2 Rows: Correct  |  Bottom Row: Challenging Errors)",
        fontsize=12.0, fontweight="bold", color=NAVY, y=0.985
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def fig_09_parameter_breakdown(metrics: dict, out_path: Path):
    """Parameter distribution across ViT components."""
    pb = {k: v for k, v in metrics["parameter_breakdown"].items() if k != "Total"}
    total = metrics["parameter_breakdown"]["Total"]
    labels = list(pb.keys())
    values = list(pb.values())
    pcts = [v / total * 100.0 for v in values]

    colors = [BLUE, AMBER, PURPLE, TEAL, "#F59E0B", "#64748B", ROSE]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=300,
                                   gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Donut chart of grouped shares
    grouped = {
        "Feed-Forward MLP (×6)": pb["Feed-Forward MLP (x6)"],
        "MHSA (×6)": pb["Multi-Head Self-Attention (x6)"],
        "Embed + Pos + CLS + Norm + Head": (
            pb["Patch Projection"] + pb["CLS Token"]
            + pb["Positional Embeddings"] + pb["Layer Normalization"]
            + pb["Classification Head"]
        ),
    }
    wedges, texts, autotexts = ax1.pie(
        grouped.values(),
        labels=None,
        colors=[AMBER, TEAL, BLUE],
        autopct=lambda p: f"{p:.1f}%" if p >= 5 else "",
        pctdistance=0.76,
        startangle=140,
        wedgeprops=dict(width=0.44, edgecolor="white", linewidth=2),
        textprops=dict(color="white", fontweight="bold", fontsize=10.5),
    )
    ax1.text(0, 0.06, f"{total/1e6:.2f}M", ha="center", va="center",
             fontsize=17, fontweight="bold", color=NAVY)
    ax1.text(0, -0.18, "Parameters", ha="center", va="center", fontsize=9.5, color=MUTED)
    legend_labels = [
        f"{k}  ({v/total*100:.1f}%)" for k, v in grouped.items()
    ]
    ax1.legend(wedges, legend_labels, loc="lower center",
               bbox_to_anchor=(0.5, -0.16), ncol=1, frameon=False, fontsize=9)
    ax1.set_title("Share by Major Component", fontsize=11.5, fontweight="bold", color=NAVY)

    # Exact bar breakdown (log-ish visual clarity via annotations)
    order = np.argsort(values)
    s_labels = [labels[i] for i in order]
    s_vals = [values[i] for i in order]
    s_pcts = [pcts[i] for i in order]
    s_cols = [colors[i] for i in order]

    bars = ax2.barh(s_labels, [v / 1e3 for v in s_vals], color=s_cols, height=0.62)
    for bar, v, p in zip(bars, s_vals, s_pcts):
        ax2.text(bar.get_width() + 30, bar.get_y() + bar.get_height() / 2,
                 f"{v:,d}  ({p:.2f}%)", va="center", fontsize=8.8, color=NAVY, fontweight="bold")
    ax2.set_xlim(0, max(s_vals) / 1e3 * 1.33)
    ax2.set_xlabel("Trainable Parameters (Thousands)", fontsize=10, color=NAVY, fontweight="bold")
    ax2.set_title("Exact Parameter Count Breakdown", fontsize=11.5, fontweight="bold", color=NAVY)
    ax2.grid(axis="x", alpha=0.3, linestyle="--")
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def fig_10_vit_to_vlm_pipeline(out_path: Path):
    """Clean schematic showing how our ViT becomes the 'eyes' inside a VLM (e.g. LLaVA / CLIP)."""
    fig, ax = plt.subplots(figsize=(13.4, 4.9), dpi=300)
    ax.set_xlim(0, 15.2)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    ax.text(7.6, 5.20, "From Vision Transformer (ViT) to Vision-Language Model (VLM)",
            ha="center", va="center", fontsize=14.2, fontweight="bold", color=NAVY)
    ax.text(7.6, 4.78, "Almost every modern VLM (LLaVA, CLIP, Qwen-VL, Gemini) reuses a ViT encoder as its visual backbone",
            ha="center", va="center", fontsize=9.6, color=MUTED)

    # Top row: Vision-only (OUR PROJECT)
    top_frame = FancyBboxPatch(
        (0.35, 3.05), 14.5, 1.38,
        boxstyle="round,pad=0.05,rounding_size=0.16",
        facecolor="#F0FDFA", edgecolor=TEAL, linewidth=1.4, linestyle="--", zorder=1
    )
    ax.add_patch(top_frame)
    ax.text(0.60, 4.22, "A. Pure ViT (Our Project: vit.py)  —  Image Only  →  Class Label",
            ha="left", va="center", fontsize=9.8, fontweight="bold", color=TEAL)

    yt, bh = 3.22, 0.80
    draw_box(ax, 0.70, yt, 1.85, bh, "Image (32×32)", "RGB Pixels", "#F1F5F9", NAVY, fontsize=8.8)
    draw_arrow(ax, 2.59, yt + bh / 2, 3.24, yt + bh / 2)
    draw_box(ax, 3.28, yt, 2.35, bh, "Patchify + Pos Emb", "64 patches + [CLS]", BLUE_LIGHT, BLUE, fontsize=8.8)
    draw_arrow(ax, 5.67, yt + bh / 2, 6.32, yt + bh / 2)
    draw_box(ax, 6.36, yt, 2.75, bh, "ViT Encoder (L=6)", "Self-Attention + MLP", TEAL_LIGHT, TEAL, fontsize=8.8)
    draw_arrow(ax, 9.15, yt + bh / 2, 9.80, yt + bh / 2)
    draw_box(ax, 9.84, yt, 2.00, bh, "[CLS] Token", "(B, 192)", AMBER_LIGHT, AMBER, fontsize=8.8)
    draw_arrow(ax, 11.88, yt + bh / 2, 12.48, yt + bh / 2)
    draw_box(ax, 12.52, yt, 2.05, bh, "Linear Head", "\"cat\" (10 classes)", ROSE_LIGHT, ROSE, fontsize=8.8)

    # Bottom row: VLM (ViT + Projector + LLM)
    bot_frame = FancyBboxPatch(
        (0.35, 0.35), 14.5, 2.40,
        boxstyle="round,pad=0.05,rounding_size=0.16",
        facecolor=BG_CARD, edgecolor=PURPLE, linewidth=1.4, zorder=1
    )
    ax.add_patch(bot_frame)
    ax.text(0.60, 2.52, "B. Vision-Language Model (e.g., LLaVA-style VLM)  —  Image + Text Prompt  →  Natural Language Answer",
            ha="left", va="center", fontsize=9.8, fontweight="bold", color=PURPLE)

    # Vision branch
    yv = 1.50
    draw_box(ax, 0.70, yv, 1.85, bh, "Image (224×224)", "High-Res Photo", "#F1F5F9", NAVY, fontsize=8.8)
    draw_arrow(ax, 2.59, yv + bh / 2, 3.24, yv + bh / 2, color=TEAL)
    draw_box(ax, 3.28, yv, 2.60, bh, "ViT Vision Encoder", "Outputs patch tokens\n(e.g. 196 × D_vis)", TEAL_LIGHT, TEAL, fontsize=8.8)
    draw_arrow(ax, 5.92, yv + bh / 2, 6.46, yv + bh / 2, color=AMBER)
    draw_box(ax, 6.50, yv, 2.20, bh, "Vision Projector", "Linear / MLP aligns\nD_vis → D_llm", AMBER_LIGHT, AMBER, fontsize=8.8)

    # Text branch
    ytx = 0.52
    draw_box(ax, 0.70, ytx, 3.20, 0.74, "User Text Prompt", "\"What animal is sitting here?\"", "#F1F5F9", NAVY, fontsize=8.6)
    draw_arrow(ax, 3.94, ytx + 0.37, 4.65, ytx + 0.37, color=BLUE)
    draw_box(ax, 4.69, ytx, 3.25, 0.74, "Text Tokenizer + Emb", "Text tokens (M × D_llm)", BLUE_LIGHT, BLUE, fontsize=8.6)

    # Concatenate into LLM
    draw_arrow(ax, 8.74, yv + bh / 2, 9.48, 1.58, color=AMBER)
    draw_arrow(ax, 7.98, ytx + 0.37, 9.48, 1.18, color=BLUE)
    draw_box(ax, 9.52, 0.88, 2.48, 1.05, "Decoder-Only LLM\n(Transformer)", "Concat [img, text]\nSelf-Attention over both", PURPLE_LIGHT, PURPLE, fontsize=8.8)
    draw_arrow(ax, 12.04, 1.40, 12.50, 1.40, color=PURPLE)
    draw_box(ax, 12.54, 0.88, 2.04, 1.05, "Text Answer", "\"A tabby cat is\nresting on blue...\"", ROSE_LIGHT, ROSE, fontsize=8.5)

    plt.tight_layout(pad=0.3)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    out_dir = Path("outputs")
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "history.json") as f:
        history = json.load(f)
    with open(out_dir / "eval_metrics.json") as f:
        metrics = json.load(f)
    sample_data = torch.load(out_dir / "sample_predictions.pt", weights_only=False)

    print("Generating figures...")
    fig_01_architecture(fig_dir / "01_vit_architecture.png")
    fig_02_patch_tokenization(sample_data, fig_dir / "02_patch_tokenization.png")
    fig_03_self_attention(fig_dir / "03_self_attention_mechanism.png")
    fig_04_training_curves(history, metrics, fig_dir / "04_training_curves.png")
    fig_05_confusion_matrix(metrics, fig_dir / "05_confusion_matrix.png")
    fig_06_positional_embedding(sample_data, fig_dir / "06_positional_embedding_similarity.png")
    fig_07_attention_maps(sample_data, fig_dir / "07_attention_maps.png")
    fig_08_sample_predictions(sample_data, fig_dir / "08_sample_predictions.png")
    fig_09_parameter_breakdown(metrics, fig_dir / "09_parameter_breakdown.png")
    fig_10_vit_to_vlm_pipeline(fig_dir / "10_vit_to_vlm_pipeline.png")
    print(f"All 10 figures saved to {fig_dir.resolve()}")


if __name__ == "__main__":
    main()
