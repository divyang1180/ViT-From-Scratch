# Line-by-Line Code Walkthrough & Conceptual Q&A Guide

> **Goal:** Understand *every single line* of [`vit.py`](vit.py) and [`train.py`](train.py) — every formula, tensor shape, and design choice behind building a Vision Transformer from scratch.

---

## 1. Big Picture: Tensor Shape Cheatsheet

Memorize this single line — it answers 80% of architecture questions:

```
Input Image     Patch Proj      + [CLS] + Pos     6× Encoder      Final LN + [CLS]    Linear Head
(B, 3, 32, 32) ─► (B, 64, 192) ─► (B, 65, 192) ─► (B, 65, 192) ─► (B, 192)          ─► (B, 10)
```

- `B` = batch size (e.g., `128` during training)
- `C` = color channels (`3` for RGB)
- `H, W` = image height & width (`32 × 32`)
- `P` = patch size (`4 × 4`) → `grid_size = 32 / 4 = 8` → `N = 8 × 8 = 64` patches
- `T = N + 1 = 65` tokens (64 image patches + 1 learnable `[CLS]` token)
- `D = 192` embedding dimension
- `H_heads = 3` attention heads → `d_k = D / H_heads = 192 / 3 = 64`
- `MLP hidden_dim = 4 × D = 768`

---

## 2. Line-by-Line Walkthrough of `vit.py`

### Module 1: `PatchEmbedding`

| Code | Shape After | Why It Exists |
|---|---|---|
| `self.grid_size = image_size // patch_size` | scalar `8` | Number of patches along height and width. |
| `self.num_patches = self.grid_size ** 2` | scalar `64` | Total sequence length `N` before `[CLS]`. |
| `self.patch_dim = in_channels * patch_size * patch_size` | scalar `48` | Flattened RGB pixel count of one `4×4×3` patch. |
| `self.proj = nn.Conv2d(3, 192, kernel_size=4, stride=4)` | weights `(192, 3, 4, 4)` | Extracts non-overlapping `4×4` patches AND projects each to `192-D` in one fused GPU op. Mathematically identical to `flatten(48) → Linear(48, 192)`. |
| `self.cls_token = nn.Parameter(torch.zeros(1, 1, 192))` | `(1, 1, 192)` | Learnable summary token (from BERT). Attends to all 64 patches at every layer. |
| `self.pos_embed = nn.Parameter(torch.zeros(1, 65, 192))` | `(1, 65, 192)` | Learnable 1D positional vector added to every token so attention knows *where* each patch came from. |
| `x = self.proj(x)` | `(B, 192, 8, 8)` | Projects each patch into a 192-dim vector arranged on an `8×8` grid. |
| `x = x.flatten(2)` | `(B, 192, 64)` | Collapses `(8, 8)` spatial grid into `64` tokens along dim 2. |
| `x = x.transpose(1, 2)` | `(B, 64, 192)` | Transformer convention: `(Batch, Sequence, EmbedDim)`. |
| `cls_tokens = self.cls_token.expand(B, -1, -1)` | `(B, 1, 192)` | Repeats `[CLS]` across the batch **without copying memory** (stride-0 view). |
| `x = torch.cat([cls_tokens, x], dim=1)` | `(B, 65, 192)` | Prepends `[CLS]` at token index `0`. |
| `x = x + self.pos_embed` | `(B, 65, 192)` | Broadcast-adds unique position vector to each of the 65 tokens. |
| `x = self.pos_drop(x)` | `(B, 65, 192)` | Regularizes embeddings during training. |

> **Verification in `vit.py`:** Setting `use_conv_proj=False` performs the explicit `reshape → permute → reshape → nn.Linear(48, 192)` path. Running `python vit.py` proves both produce identical outputs (`max_diff = 4.77e-07` in FP32).

---

### Module 2: `MultiHeadSelfAttention`

Mathematical formula:
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V$$

| Code | Shape After | Why It Exists |
|---|---|---|
| `self.head_dim = embed_dim // num_heads` | `64` | Dimension `d_k` per attention head. |
| `self.scale = self.head_dim ** -0.5` | `0.125` (`1/√64`) | Stabilizes dot-product variance before softmax. |
| `self.qkv = nn.Linear(192, 576, bias=True)` | weights `(576, 192)` | Computes `Q`, `K`, `V` simultaneously (faster than 3 separate GEMMs). |
| `qkv = self.qkv(x)` | `(B, 65, 576)` | Linear projection of every token into concatenated `[Q \| K \| V]`. |
| `qkv = qkv.reshape(B, T, 3, 3, 64)` | `(B, 65, 3, 3, 64)` | Separates `[Q, K, V]` (dim 2) and `H=3` heads (dim 3). |
| `qkv = qkv.permute(2, 0, 3, 1, 4)` | `(3, B, 3, 65, 64)` | Moves `[Q, K, V]` to dim 0 and heads to dim 2 for batched matmul. |
| `q, k, v = qkv.unbind(dim=0)` | each `(B, 3, 65, 64)` | Splits cleanly into three separate tensors. |
| `attn_scores = (q @ k.transpose(-2, -1)) * self.scale` | `(B, 3, 65, 65)` | Pairwise similarity score between every pair of tokens `(i, j)`. |
| `attn_weights = F.softmax(attn_scores, dim=-1)` | `(B, 3, 65, 65)` | Converts scores to probabilities: each row sums to `1.0`. |
| `attn_weights_dropped = self.attn_drop(attn_weights)` | `(B, 3, 65, 65)` | Optional dropout on attention edges. |
| `out = attn_weights_dropped @ v` | `(B, 3, 65, 64)` | Each token becomes a weighted average of all tokens' Values `V`. |
| `out = out.transpose(1, 2).reshape(B, T, D)` | `(B, 65, 192)` | Concatenates all 3 heads back together (`3 × 64 = 192`). |
| `out = self.proj(out)` | `(B, 65, 192)` | **Crucial:** mixes information *across* the 3 attention heads. |
| `out = self.proj_drop(out)` | `(B, 65, 192)` | Regularizes output projection. |

---

### Module 3: `MLP` (Position-Wise Feed-Forward Network)

$$\text{MLP}(x) = \text{Dropout}\big(W_2 \cdot \text{Dropout}(\text{GELU}(W_1 x + b_1)) + b_2\big)$$

- `fc1`: `(B, 65, 192) → (B, 65, 768)` — expands into a 4× higher-dimensional feature space.
- `GELU`: smooth Gaussian-weighted activation `x · Φ(x)`. Unlike ReLU, it has non-zero smooth gradients around 0.
- `fc2`: `(B, 65, 768) → (B, 65, 192)` — projects back to `D=192` so residual addition works.
- **Role vs. Attention:** Attention communicates *across tokens* (spatial mixing); MLP transforms *inside each token* (channel-wise non-linear reasoning). Holds **65.9%** of all trainable parameters!

---

### Module 4: `DropPath` (Stochastic Depth)

- During training (`self.training == True`), creates a binary mask of shape `(B, 1, 1)` where each sample independently drops the entire residual branch with probability `drop_prob`.
- Divides surviving activations by `keep_prob = 1 - drop_prob` (**inverted dropout**) so the expected magnitude matches inference time with no rescaling needed.
- Disabled automatically during `model.eval()`.

---

### Module 5: `TransformerEncoderBlock` (Pre-Norm)

Equations (2) and (3) from Dosovitskiy et al. (2020):
$$z'_\ell = \text{MHSA}(\text{LN}(z_{\ell-1})) + z_{\ell-1}$$
$$z_\ell = \text{MLP}(\text{LN}(z'_\ell)) + z'_\ell$$

- `norm1` & `norm2`: `nn.LayerNorm(192, eps=1e-6)` normalizes across the last dimension (`D=192`) **independently for each token**. Unlike `BatchNorm`, it does not depend on batch size.
- Residual addition `x = x + ...` creates an unobstructed gradient highway from output back to input.

---

### Module 6: `VisionTransformer`

1. `self.patch_embed(x)` → `(B, 65, 192)`
2. `dpr = torch.linspace(0, drop_path_rate, depth).tolist()` → `[0.0, 0.02, 0.04, 0.06, 0.08, 0.10]` (deeper blocks get stronger stochastic depth).
3. Loop through `self.blocks` (6 blocks), keeping shape `(B, 65, 192)`.
4. `self.norm(x)` → final LayerNorm (Eq. 4 of paper).
5. `cls_out = tokens[:, 0]` → slice out `[CLS]` token `(B, 192)`.
6. `logits = self.head(cls_out)` → raw unnormalized class scores `(B, 10)` (passed directly to `nn.CrossEntropyLoss`, which includes `LogSoftmax`).

**Weight Initialization (`_init_weights`):**
- `trunc_normal_(std=0.02)` on `cls_token`, `pos_embed`, and `nn.Linear` weights (prevents extreme initial logits & follows BERT/ViT).
- Fan-out normal init on `Conv2d` patch projection.
- `ones` for LayerNorm weights ($\gamma$), `zeros` for biases ($\beta$).

---

### Module 7: `compute_attention_rollout`

Because each encoder block has a **residual skip connection**, multiplying raw attention matrices $A_L \cdots A_1$ ignores the identity path carrying information forward unchanged!
Rollout fixes this by averaging heads and adding the identity matrix:
$$\hat{A}_\ell = 0.5 \cdot \text{mean}_h(A_\ell) + 0.5 \cdot I, \qquad R = \hat{A}_L \hat{A}_{L-1} \cdots \hat{A}_1$$
Finally, row `0` (`[CLS]`) columns `1:` (the 64 patches) give the effective importance of each image patch to the classification decision.

---

## 3. Key Highlights of `train.py`

- **Why `AdamW` instead of `Adam`?** Decouples weight decay from adaptive gradient scaling, leading to better generalization in Transformers.
- **Why exclude biases, LayerNorm, `cls_token`, and `pos_embed` from weight decay?** Weight decay pulls parameters toward 0. Shrinking LayerNorm $\gamma$ or learned positional embeddings harms spatial coding and normalization stability.
- **Why Linear Warmup + Cosine Decay?** Early random attention weights can produce erratic gradients; warming up over 5 epochs lets LayerNorm/attention stabilize before using the full LR (`1.2e-3`), then cosine decay smoothly settles into a flat minimum.
- **Why `label_smoothing=0.1`?** Replaces hard one-hot targets `[0,0,1,0,...]` with soft targets `[0.01, 0.01, 0.91, ...]`, preventing overconfident logit spikes and improving generalization.
- **Why `AMP (float16)` + `GradScaler`?** Runs matmuls in FP16 on Tensor Cores (nearly 2× faster & half the VRAM on RTX 3050), while scaling loss before `.backward()` prevents FP16 gradient underflow.
- **Why `clip_grad_norm_(1.0)`?** Caps sudden gradient spikes common in self-attention training.

---

## 4. Top 15 Viva / Professor Q&A Questions

1. **Q: Why didn't you use `nn.TransformerEncoder` or `nn.MultiheadAttention`?**
   *A:* Those wrap QKV projection, scaling, softmax, residuals, and norms into opaque calls. Writing them explicitly lets us trace every tensor dimension, inspect raw `(B, H, T, T)` attention maps for rollout, and verify complete understanding of every equation.

2. **Q: Why divide `Q @ K^T` by $\sqrt{d_k}$?**
   *A:* If entries of $q$ and $k$ have mean 0 and variance 1, their dot product $q \cdot k = \sum_{i=1}^{d_k} q_i k_i$ has variance $d_k$ (= 64 here, std = 8). Large inputs push `softmax` into flat saturated regions where gradients vanish toward 0. Dividing by $\sqrt{d_k}$ restores unit variance.

3. **Q: Why is `Conv2d(3, D, kernel_size=P, stride=P)` identical to flattening patches + `Linear(3P², D)`?**
   *A:* Because `stride == kernel_size` means kernels never overlap. Each output channel computes a dot product over the exact `3×P×P` patch pixels plus a bias — which is literally one row of a Linear layer's weight matrix. Our self-test verified the max difference is `4.77e-07`.

4. **Q: Why do ViTs need positional embeddings when CNNs don't?**
   *A:* Convolutions inherently encode position through fixed local sliding windows. Self-attention computes dot products across all pairs of tokens identically regardless of order (permutation-equivariant). Without positional embeddings, a scrambled jigsaw puzzle of patches produces the exact same `[CLS]` output!

5. **Q: How do you know the model actually learned 2D spatial structure from 1D positional embeddings?**
   *A:* By plotting the cosine similarity between all 64 learned positional vectors reshaped onto the `8×8` grid (Slide 14A). Nearby patches in both row *and* column directions spontaneously show the highest similarity!

6. **Q: What is the difference between `LayerNorm` and `BatchNorm`? Why does ViT use `LayerNorm`?**
   *A:* `BatchNorm` normalizes each channel across the batch dimension (depends on batch size & behaves differently at test time via running stats). `LayerNorm` normalizes each token independently across its `D` embedding features — identical behavior in train & eval, and independent of batch size or sequence length.

7. **Q: Why Pre-Norm (`LN → SubLayer → +Residual`) instead of Post-Norm (`SubLayer → +Residual → LN`)?**
   *A:* In Pre-Norm, the residual branch carries an untouched identity path from the input to the output (`x + f(LN(x))`), preventing vanishing/exploding gradients in deeper Transformers and often allowing training with less fragile warmup tuning.

8. **Q: Why use a `[CLS]` token instead of Global Average Pooling (GAP) over the 64 patch tokens?**
   *A:* Both work well! The `[CLS]` token follows BERT and the original ViT paper, providing a dedicated learnable query token free of raw patch bias. (Later works like ViT-GAP and DeiT show GAP can perform similarly or slightly better without the extra token.)

9. **Q: Why does a single patch size `P=4` work on CIFAR-10 instead of `P=16` like ImageNet ViT?**
   *A:* ImageNet images are `224×224`, so `P=16` gives `(224/16)² = 196` tokens. On `32×32` CIFAR-10, `P=16` would give only `2×2 = 4` tokens — far too coarse! Using `P=4` gives `8×8 = 64` patches, preserving fine spatial detail.

10. **Q: What is the time/memory complexity of Self-Attention vs. Convolution?**
    *A:* Self-Attention is $O(N^2 D + N D^2)$, **quadratic** in the number of patches $N$. Standard convolution is $O(K^2 C_{\text{in}} C_{\text{out}} H W)$, **linear** in pixel count. Doubling image resolution quadruples $N$ and increases attention cost by **16×**!

11. **Q: Why do Vision Transformers generally perform worse than CNNs when trained from scratch on small datasets?**
    *A:* They lack CNN inductive biases (locality and translation equivariance). ViTs must *learn* spatial neighborhood patterns from scratch using data, which requires either large-scale pretraining (ImageNet-21k, JFT-300M) or strong data augmentation + regularization.

12. **Q: Where are most of the parameters in your ViT?**
    *A:* In the Feed-Forward MLP blocks (`65.9%`), because each block expands `192 → 768 → 192` (~295k params per block × 6 = 1.78M). Multi-Head Self-Attention holds `33.0%` (~889k), and embeddings/norms/head hold only ~`1.1%`.

13. **Q: What does the output linear projection `self.proj` in MHSA do?**
    *A:* Without `self.proj`, the `H` attention heads remain isolated chunks concatenated side by side. `self.proj` performs a learned linear mixing across all heads so subsequent layers can combine features discovered by different heads.

14. **Q: Why do we NOT apply `Softmax` inside `VisionTransformer.forward()`?**
    *A:* Because `nn.CrossEntropyLoss` internally fuses `LogSoftmax` + `NLLLoss` using the log-sum-exp trick for numerical stability and faster gradients.

15. **Q: How could you improve accuracy from our baseline even further without external data?**
    *A:* Add Mixup / CutMix, RandAugment, Shifted Patch Tokenization (SPT) + Locality Self-Attention (LSA) from Lee et al. (2021), train longer (150–300 epochs), use cosine LR with EMA (Exponential Moving Average of weights), or increase model capacity (`D=256–384`).

16. **Q: How does your `ViT-Tiny/4` compare to the standard `ViT-Base/16` (224×224) architecture?**
    *A:* Same architecture, same head dimension (`d_k = 64`), and same `4×` MLP ratio! `ViT-Base/16` uses `image_size=224, patch_size=16` (`196` patches), `D=768`, `L=12` layers, `H=12` heads (~86M params). Changing those 5 arguments in our `VisionTransformer(...)` instantiates the exact `ViT-Base/16` model.

17. **Q: What is the difference between a ViT and a VLM (Vision-Language Model like CLIP or LLaVA)?**
    *A:* A **ViT** takes **image only** and outputs a class label (e.g., `"cat"`). A **VLM** takes **image + text** and generates text or matches captions. Crucially, VLMs reuse a **ViT as their visual encoder ("eyes")** — passing all patch tokens through a small Linear/MLP projector into an LLM alongside text tokens.

---

## 5. Quick Reference: ViT Family Scaling vs. Our Implementation

| Variant | Image | Patch `P` | Patches `N (+CLS)` | Embed `D` | Layers `L` | Heads `H (d_k)` | MLP Dim | Params |
|---|---|---|---|---|---|---|---|---|
| **ViT-Tiny/4 (Ours)** | `32×32` | `4×4` | `64 (65)` | `192` | `6` | `3 (64)` | `768` | **`2.69M`** |
| **ViT-Base/16** | `224×224` | `16×16` | `196 (197)` | `768` | `12` | `12 (64)` | `3,072` | `~86M` |
| **ViT-Large/16** | `224×224` | `16×16` | `196 (197)` | `1,024` | `24` | `16 (64)` | `4,096` | `~307M` |
| **ViT-Huge/14** | `224×224` | `14×14` | `256 (257)` | `1,280` | `32` | `16 (80)` | `5,120` | `~632M` |
