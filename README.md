# Vision Transformer (ViT) From Scratch in PyTorch

A clean, self-contained **Vision Transformer** (*Dosovitskiy et al., ICLR 2021*) implemented **100% from scratch in PyTorch** — **no `nn.TransformerEncoder`, no `nn.MultiheadAttention`, no `timm`, and no pretrained weights** — trained end-to-end on **CIFAR-10**.

![ViT-Tiny Architecture](outputs/figures/01_vit_architecture.png)

## Highlights

- **Pure explicit PyTorch:** Every component (`PatchEmbedding`, `MultiHeadSelfAttention`, `MLP`, `DropPath`, Pre-Norm `TransformerEncoderBlock`, and **Attention Rollout**) is written line-by-line with exact tensor shape annotations.
- **Numerically verified:** Supports both `Conv2d(k=P, s=P)` and explicit patch-unfold + `nn.Linear` projection — verified identical to **`4.77e-07`** max absolute difference.
- **Fast single-GPU training:** Preloads CIFAR-10 onto GPU memory with vectorized GPU augmentations and AMP (`float16`), reaching **`82.34%`** test accuracy in **22.4 min** on an RTX 3050 Laptop GPU.
- **Rich interpretability:** Recreates the ViT paper's learned 2D positional embedding cosine similarity grid and visualizes `[CLS]` Attention Rollout alongside individual attention heads.

## Results (CIFAR-10, Zero Pretraining)

| Metric | Value |
|---|---|
| Architecture | `ViT-Tiny/4` (`P=4`, `64` patches, `D=192`, `L=6`, `H=3`, `MLP=4×`) |
| Trainable Parameters | **`2,693,578`** (`65.9%` MLP, `33.0%` MHSA, `1.1%` Embed/Norm/Head) |
| Best Test Accuracy | **`82.34%`** (Epoch 60; Train Acc `84.77%`, Val Loss `0.5595`) |
| Macro F1-Score | **`82.21%`** |
| Strongest Classes | `automobile` (`89.8%` F1), `ship` (`89.1%` F1), `truck` (`87.9%` F1) |
| Most Confused Pair | `cat` (`66.3%` F1) ↔ `dog` (`75.8%` F1) |
| Inference Throughput | **`4,299 images/sec`** (`0.23 ms/img` batched, RTX 3050 Laptop GPU) |

### Training Dynamics
![Training Curves](outputs/figures/04_training_curves.png)

### Confusion Matrix & Per-Class F1
![Confusion Matrix](outputs/figures/05_confusion_matrix.png)

### What Did the ViT Learn?
Without any hardcoded 2D coordinates, the randomly initialized 1D positional embeddings spontaneously recover **2D spatial grid locality**, and `[CLS]` Attention Rollout focuses sharply on foreground objects:

| Learned 2D Locality (Positional Embeddings) | `[CLS]` Attention Rollout & Per-Head Focus |
|---|---|
| ![Positional Embedding Similarity](outputs/figures/06_positional_embedding_similarity.png) | ![Attention Maps](outputs/figures/07_attention_maps.png) |

### Sample Predictions & Parameter Breakdown
![Sample Predictions](outputs/figures/08_sample_predictions.png)
![Parameter Breakdown](outputs/figures/09_parameter_breakdown.png)

## Scaling Up: `ViT-Tiny/4` vs. Standard ViT Family

`vit.py` keeps the exact same head dimension (`d_k = 64`) and `4×` MLP expansion ratio as `ViT-Base/16` and `ViT-Large/16`:

| Variant | Image | Patch `P` | Patches `N (+CLS)` | Embed `D` | Layers `L` | Heads `H (d_k)` | MLP Dim | Params |
|---|---|---|---|---|---|---|---|---|
| **ViT-Tiny/4 (Ours)** | `32×32` | `4×4` | `64 (65)` | `192` | `6` | `3 (64)` | `768` | **`2.69M`** |
| `ViT-Base/16` | `224×224` | `16×16` | `196 (197)` | `768` | `12` | `12 (64)` | `3,072` | `~86M` |
| `ViT-Large/16` | `224×224` | `16×16` | `196 (197)` | `1,024` | `24` | `16 (64)` | `4,096` | `~307M` |
| `ViT-Huge/14` | `224×224` | `14×14` | `256 (257)` | `1,280` | `32` | `16 (80)` | `5,120` | `~632M` |

## Repository Structure

```
.
├── vit.py                          # Pure from-scratch ViT architecture + self-test
├── train.py                        # CIFAR-10 training pipeline (GPU AMP, AdamW, Cosine Warmup)
├── generate_visuals.py             # Generates all 10 diagrams, metrics & attention maps
├── CODE_WALKTHROUGH.md             # Line-by-line code guide + 17 conceptual Q&A
├── requirements.txt
└── outputs/
    ├── vit_cifar10_best.pt         # Best trained checkpoint (82.34% test accuracy)
    ├── eval_metrics.json           # Confusion matrix, per-class metrics & throughput
    ├── history.json                # Per-epoch loss, accuracy & learning rate
    ├── sample_predictions.pt       # Saved test samples + attention weights
    └── figures/                    # All 300-DPI PNG visualizations
```

## Quick Start

```bash
pip install -r requirements.txt

# 1. Run self-test (shape trace + Conv2d vs Linear equivalence proof)
python vit.py

# 2. Train from scratch on CIFAR-10 (auto-downloads dataset)
python train.py --epochs 60 --batch-size 128 --lr 1.2e-3

# 3. Regenerate all figures & attention visualizations
python generate_visuals.py
```

### Load the Trained Checkpoint for Inference

```python
import torch
from vit import VisionTransformer, compute_attention_rollout

ckpt = torch.load("outputs/vit_cifar10_best.pt", map_location="cuda", weights_only=True)
model = VisionTransformer(**ckpt["config"]).cuda()
model.load_state_dict(ckpt["state_dict"])
model.eval()

# x: normalized CIFAR-10 tensor (B, 3, 32, 32)
with torch.no_grad():
    logits, attentions = model.forward_with_attention(x)
    probs = torch.softmax(logits, dim=-1)            # (B, 10)
    rollout = compute_attention_rollout(attentions)  # (B, 8, 8)
```

## Reference

- Dosovitskiy et al., *"An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"*, ICLR 2021 ([arXiv:2010.11929](https://arxiv.org/abs/2010.11929)).
- Abnar & Zuidema, *"Quantifying Attention Flow in Transformers"*, ACL 2020 (Attention Rollout).
