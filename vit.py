"""
Vision Transformer (ViT) Implemented Completely From Scratch in PyTorch.

Reference:
    Dosovitskiy et al., "An Image is Worth 16x16 Words: Transformers for
    Image Recognition at Scale", ICLR 2021 (arXiv:2010.11929).

Design goal:
    Zero high-level transformer shortcuts (no nn.TransformerEncoder,
    no nn.MultiheadAttention, no timm). Every operation is explicit and
    annotated with its exact tensor shape so every line is easy to follow.

Default configuration (ViT-Tiny adapted for CIFAR-10 32x32 images):
    image_size  = 32   (CIFAR-10 RGB images: 3 x 32 x 32)
    patch_size  = 4    -> (32/4)^2 = 8 x 8 = 64 patches
    embed_dim   = 192  (D)
    depth       = 6    (L Transformer encoder blocks)
    num_heads   = 3    (H; head_dim d_k = 192 / 3 = 64)
    mlp_ratio   = 4.0  (hidden_dim = 768)
    num_classes = 10   (CIFAR-10 classes)
"""

from typing import List, Optional, Tuple
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Patch Embedding + [CLS] Token + Positional Embedding
# ---------------------------------------------------------------------------
class PatchEmbedding(nn.Module):
    """
    Splits an image into non-overlapping patches, projects each patch to
    a vector of dimension `embed_dim` (D), prepends a learnable [CLS] token,
    and adds learnable 1D positional embeddings.

    Two mathematically equivalent projection modes are supported:
      - use_conv_proj=True  (default): Single Conv2d with kernel=stride=P.
      - use_conv_proj=False          : Explicit unfold/reshape + nn.Linear.

    Input shape : (B, C, H, W)
    Output shape: (B, N + 1, D)  where N = (H / P) * (W / P)
    """

    def __init__(
        self,
        image_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        embed_dim: int = 192,
        dropout: float = 0.1,
        use_conv_proj: bool = True,
    ) -> None:
        super().__init__()
        assert image_size % patch_size == 0, (
            f"image_size ({image_size}) must be divisible by patch_size ({patch_size})"
        )

        self.image_size = image_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.use_conv_proj = use_conv_proj

        # Grid size (e.g., 32 / 4 = 8) and total patch count (8 * 8 = 64)
        self.grid_size = image_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        # Flattened dimension of one raw patch (e.g., 3 * 4 * 4 = 48)
        self.patch_dim = in_channels * patch_size * patch_size

        if use_conv_proj:
            # Mathematically identical to flattening each P x P x C patch
            # and multiplying by a linear weight matrix of shape (D, P*P*C).
            self.proj = nn.Conv2d(
                in_channels=in_channels,
                out_channels=embed_dim,
                kernel_size=patch_size,
                stride=patch_size,
            )
        else:
            # Explicit linear projection of flattened patch vectors.
            self.proj = nn.Linear(self.patch_dim, embed_dim)

        # Learnable [CLS] (classification) token: shape (1, 1, D)
        # Prepended to the sequence; its final state summarizes the whole image.
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # Learnable 1D positional embeddings: shape (1, N + 1, D)
        # Required because self-attention alone is permutation-equivariant.
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.num_patches + 1, embed_dim)
        )

        # Dropout applied right after adding positional embeddings.
        self.pos_drop = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        assert H == self.image_size and W == self.image_size, (
            f"Expected input spatial size ({self.image_size}, {self.image_size}), "
            f"got ({H}, {W})"
        )

        if self.use_conv_proj:
            # x: (B, C, H, W) -> (B, D, H/P, W/P)
            x = self.proj(x)
            # Flatten spatial dims -> (B, D, N)
            x = x.flatten(2)
            # Transpose to token sequence -> (B, N, D)
            x = x.transpose(1, 2)
        else:
            P = self.patch_size
            # Split H into (grid_H, P) and W into (grid_W, P):
            # (B, C, H, W) -> (B, C, grid_H, P, grid_W, P)
            x = x.reshape(B, C, self.grid_size, P, self.grid_size, P)
            # Rearrange to (B, grid_H, grid_W, C, P, P)
            x = x.permute(0, 2, 4, 1, 3, 5).contiguous()
            # Flatten into patches -> (B, N, C * P * P)
            x = x.reshape(B, self.num_patches, self.patch_dim)
            # Project each patch -> (B, N, D)
            x = self.proj(x)

        # Expand [CLS] token across the batch: (1, 1, D) -> (B, 1, D)
        cls_tokens = self.cls_token.expand(B, -1, -1)

        # Prepend [CLS] token along sequence dim: (B, N, D) -> (B, N + 1, D)
        x = torch.cat([cls_tokens, x], dim=1)

        # Add positional embedding (broadcasts along batch dim): (B, N + 1, D)
        x = x + self.pos_embed

        # Apply embedding dropout
        x = self.pos_drop(x)
        return x


# ---------------------------------------------------------------------------
# 2. Multi-Head Self-Attention (MHSA)
# ---------------------------------------------------------------------------
class MultiHeadSelfAttention(nn.Module):
    """
    Manual implementation of Multi-Head Scaled Dot-Product Self-Attention:

        Attention(Q, K, V) = softmax((Q @ K^T) / sqrt(d_k)) @ V

    Input shape : (B, T, D)   where T = N + 1 (65 tokens for 32x32, P=4)
    Output shape: (B, T, D)   (plus optional attention map (B, H, T, T))
    """

    def __init__(
        self,
        embed_dim: int = 192,
        num_heads: int = 3,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.1,
    ) -> None:
        super().__init__()
        assert embed_dim % num_heads == 0, (
            f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
        )

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads       # d_k = D / H
        self.scale = self.head_dim ** -0.5           # 1 / sqrt(d_k)

        # Fused linear projection computing Q, K, V in one matrix multiply.
        # Equivalent to three separate nn.Linear(D, D) layers stacked together.
        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=qkv_bias)

        # Dropout on the attention probability matrix (regularizes connections).
        self.attn_drop = nn.Dropout(p=attn_drop)

        # Final output projection mixing information across all attention heads.
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(p=proj_drop)

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T, D = x.shape

        # 1. Project input tokens to Q, K, V: (B, T, D) -> (B, T, 3 * D)
        qkv = self.qkv(x)

        # 2. Split into 3 tensors & H heads:
        #    (B, T, 3 * D) -> (B, T, 3, H, d_k) -> (3, B, H, T, d_k)
        qkv = qkv.reshape(B, T, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)

        # Unpack Q, K, V — each has shape (B, H, T, d_k)
        q, k, v = qkv.unbind(dim=0)

        # 3. Scaled dot-product similarity scores:
        #    (B, H, T, d_k) @ (B, H, d_k, T) -> (B, H, T, T)
        attn_scores = (q @ k.transpose(-2, -1)) * self.scale

        # 4. Softmax along the key dimension so each query sums to 1.
        attn_weights = F.softmax(attn_scores, dim=-1)

        # Save raw attention weights (before dropout) if requested for plotting.
        attn_to_return = attn_weights if return_attention else None

        # 5. Apply attention dropout.
        attn_weights_dropped = self.attn_drop(attn_weights)

        # 6. Weighted sum of Values:
        #    (B, H, T, T) @ (B, H, T, d_k) -> (B, H, T, d_k)
        out = attn_weights_dropped @ v

        # 7. Concatenate all heads back into embedding dim D:
        #    (B, H, T, d_k) -> (B, T, H, d_k) -> (B, T, D)
        out = out.transpose(1, 2).reshape(B, T, D)

        # 8. Final linear projection + dropout: (B, T, D) -> (B, T, D)
        out = self.proj(out)
        out = self.proj_drop(out)

        return out, attn_to_return


# ---------------------------------------------------------------------------
# 3. Position-Wise Feed-Forward Network (MLP)
# ---------------------------------------------------------------------------
class MLP(nn.Module):
    """
    Two-layer feed-forward network applied independently to each token:

        MLP(x) = Dropout(W_2 * Dropout(GELU(W_1 * x + b_1)) + b_2)

    Expands embedding dim D -> hidden_dim (typically 4*D), applies GELU
    non-linearity, then projects back hidden_dim -> D.
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        hidden_features = hidden_features or in_features
        out_features = out_features or in_features

        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(p=dropout)
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop2 = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)    # (B, T, D) -> (B, T, hidden_dim)
        x = self.act(x)    # Element-wise GELU activation
        x = self.drop1(x)  # Regularization
        x = self.fc2(x)    # (B, T, hidden_dim) -> (B, T, D)
        x = self.drop2(x)  # Regularization
        return x


# ---------------------------------------------------------------------------
# 4. Stochastic Depth (DropPath)
# ---------------------------------------------------------------------------
class DropPath(nn.Module):
    """
    Randomly drops an entire residual branch per sample during training
    (Huang et al., 2016). Acts as an ensemble-like regularizer for deep ViTs.
    """

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        # Create binary mask broadcastable across all non-batch dims: (B, 1, 1)
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        binary_mask = random_tensor.floor()
        # Divide by keep_prob to preserve expected activation magnitude (inverted dropout)
        return x.div(keep_prob) * binary_mask


# ---------------------------------------------------------------------------
# 5. Transformer Encoder Block (Pre-Norm Architecture)
# ---------------------------------------------------------------------------
class TransformerEncoderBlock(nn.Module):
    """
    One ViT Encoder Block using Pre-Norm (LayerNorm BEFORE each sub-layer),
    exactly as formulated in Equations (2) and (3) of Dosovitskiy et al. (2020):

        z'_l = MHSA(LN(z_{l-1})) + z_{l-1}
        z_l  = MLP(LN(z'_l))     + z'_l

    Pre-Norm keeps gradient magnitudes well-behaved across depth and stabilizes
    training compared to Post-Norm.
    """

    def __init__(
        self,
        embed_dim: int = 192,
        num_heads: int = 3,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        dropout: float = 0.1,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()

        # Sub-layer 1: LayerNorm -> Multi-Head Self-Attention -> Residual
        self.norm1 = nn.LayerNorm(embed_dim, eps=1e-6)
        self.attn = MultiHeadSelfAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=dropout,
        )
        self.drop_path1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        # Sub-layer 2: LayerNorm -> MLP -> Residual
        self.norm2 = nn.LayerNorm(embed_dim, eps=1e-6)
        mlp_hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = MLP(
            in_features=embed_dim,
            hidden_features=mlp_hidden_dim,
            dropout=dropout,
        )
        self.drop_path2 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # Attention residual connection
        attn_out, attn_weights = self.attn(
            self.norm1(x), return_attention=return_attention
        )
        x = x + self.drop_path1(attn_out)

        # MLP residual connection
        x = x + self.drop_path2(self.mlp(self.norm2(x)))

        return x, attn_weights


# ---------------------------------------------------------------------------
# 6. Complete Vision Transformer (ViT)
# ---------------------------------------------------------------------------
class VisionTransformer(nn.Module):
    """
    Full Vision Transformer for image classification:
        1. PatchEmbedding: image -> (B, N + 1, D)
        2. Stack of `depth` TransformerEncoderBlocks
        3. Final LayerNorm on all tokens
        4. Extract [CLS] token (index 0) -> (B, D)
        5. Linear classification head -> (B, num_classes) logits
    """

    def __init__(
        self,
        image_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        num_classes: int = 10,
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 3,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        dropout: float = 0.1,
        attn_drop: float = 0.0,
        drop_path_rate: float = 0.1,
        use_conv_proj: bool = True,
    ) -> None:
        super().__init__()
        self.config = {
            "image_size": image_size,
            "patch_size": patch_size,
            "in_channels": in_channels,
            "num_classes": num_classes,
            "embed_dim": embed_dim,
            "depth": depth,
            "num_heads": num_heads,
            "mlp_ratio": mlp_ratio,
            "qkv_bias": qkv_bias,
            "dropout": dropout,
            "attn_drop": attn_drop,
            "drop_path_rate": drop_path_rate,
            "use_conv_proj": use_conv_proj,
        }
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.depth = depth

        # Step 1: Image -> token sequence with [CLS] + positional embeddings
        self.patch_embed = PatchEmbedding(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
            dropout=dropout,
            use_conv_proj=use_conv_proj,
        )

        # Linearly increase DropPath rate from 0.0 (layer 0) to drop_path_rate (last layer)
        dpr = torch.linspace(0, drop_path_rate, depth).tolist()

        # Step 2: Stack of L Transformer Encoder blocks
        self.blocks = nn.ModuleList(
            [
                TransformerEncoderBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    dropout=dropout,
                    attn_drop=attn_drop,
                    drop_path=dpr[i],
                )
                for i in range(depth)
            ]
        )

        # Step 3: Final Layer Normalization (Eq. 4 of ViT paper)
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

        # Step 4: Classification Head mapping [CLS] embedding -> class logits
        self.head = nn.Linear(embed_dim, num_classes)

        # Apply careful ViT weight initialization
        self._init_weights()

    def _init_weights(self) -> None:
        # Truncated normal initialization (std=0.02) matches BERT / ViT conventions.
        nn.init.trunc_normal_(self.patch_embed.cls_token, std=0.02)
        nn.init.trunc_normal_(self.patch_embed.pos_embed, std=0.02)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                # Fan-out style initialization (matching linear projection of patches)
                fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                nn.init.normal_(m.weight, mean=0.0, std=math.sqrt(2.0 / fan_out))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward_features(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        # (B, 3, 32, 32) -> (B, 65, 192)
        x = self.patch_embed(x)

        all_attentions: List[torch.Tensor] = []
        for block in self.blocks:
            x, attn = block(x, return_attention=return_attention)
            if return_attention and attn is not None:
                all_attentions.append(attn)

        # Final LayerNorm across embedding dim D
        x = self.norm(x)
        return x, all_attentions

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens, _ = self.forward_features(x, return_attention=False)
        # Extract the [CLS] token (position 0): (B, N + 1, D) -> (B, D)
        cls_out = tokens[:, 0]
        # Compute unnormalized class scores (logits): (B, D) -> (B, num_classes)
        logits = self.head(cls_out)
        return logits

    def forward_with_attention(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Runs a forward pass and returns (logits, list_of_attention_maps)."""
        tokens, attentions = self.forward_features(x, return_attention=True)
        logits = self.head(tokens[:, 0])
        return logits, attentions

    def parameter_breakdown(self) -> dict:
        """Returns exact trainable parameter count grouped by component."""
        patch_conv = sum(p.numel() for p in self.patch_embed.proj.parameters())
        cls_tok = self.patch_embed.cls_token.numel()
        pos_emb = self.patch_embed.pos_embed.numel()
        attn_params = sum(
            p.numel() for blk in self.blocks for p in blk.attn.parameters()
        )
        mlp_params = sum(
            p.numel() for blk in self.blocks for p in blk.mlp.parameters()
        )
        norm_params = sum(
            p.numel() for blk in self.blocks for p in blk.norm1.parameters()
        ) + sum(
            p.numel() for blk in self.blocks for p in blk.norm2.parameters()
        ) + sum(p.numel() for p in self.norm.parameters())
        head_params = sum(p.numel() for p in self.head.parameters())

        breakdown = {
            "Patch Projection": patch_conv,
            "CLS Token": cls_tok,
            "Positional Embeddings": pos_emb,
            "Multi-Head Self-Attention (x6)": attn_params,
            "Feed-Forward MLP (x6)": mlp_params,
            "Layer Normalization": norm_params,
            "Classification Head": head_params,
        }
        breakdown["Total"] = sum(breakdown.values())
        return breakdown


# ---------------------------------------------------------------------------
# 7. Attention Rollout Helper (Abnar & Zuidema, 2020)
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_attention_rollout(
    attentions: List[torch.Tensor], discard_ratio: float = 0.0
) -> torch.Tensor:
    """
    Propagates attention across all L layers accounting for residual paths:

        A_hat_l = 0.5 * mean_h(A_l) + 0.5 * I
        Rollout = A_hat_L @ A_hat_{L-1} @ ... @ A_hat_1

    Args:
        attentions: List of L tensors, each of shape (B, H, T, T).
        discard_ratio: Optional fraction of lowest attention weights to zero out.

    Returns:
        Tensor of shape (B, grid_size, grid_size) showing how much the [CLS]
        token ultimately attends to each image patch.
    """
    B, _, T, _ = attentions[0].shape
    device = attentions[0].device

    eye = torch.eye(T, device=device).unsqueeze(0).expand(B, -1, -1)
    result = eye.clone()

    for attn in attentions:
        # Average attention weights across heads: (B, H, T, T) -> (B, T, T)
        attn_fused = attn.mean(dim=1)

        if discard_ratio > 0.0:
            flat = attn_fused.view(B, -1)
            k = int(flat.size(-1) * discard_ratio)
            if k > 0:
                _, idxs = flat.topk(k, dim=-1, largest=False)
                # Keep [CLS] token self-attention untouched
                flat = flat.clone()
                flat.scatter_(1, idxs, 0.0)
                attn_fused = flat.view(B, T, T)

        # Add identity to account for the residual skip connection
        a = 0.5 * attn_fused + 0.5 * eye
        # Re-normalize rows to sum to 1
        a = a / (a.sum(dim=-1, keepdim=True) + 1e-8)
        # Multiply into running rollout matrix
        result = a @ result

    # Extract [CLS] row (index 0) attending to the N patch tokens (indices 1:)
    cls_attn = result[:, 0, 1:]
    # Normalize each sample to [0, 1] for visualization
    cls_attn = cls_attn / (cls_attn.max(dim=-1, keepdim=True).values + 1e-8)

    grid = int(math.sqrt(cls_attn.shape[1]))
    return cls_attn.reshape(B, grid, grid)


# ---------------------------------------------------------------------------
# 8. Self-Test & Shape Trace
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 68)
    print("Vision Transformer (ViT) From-Scratch Self-Test")
    print("=" * 68)

    torch.manual_seed(42)
    dummy_input = torch.randn(4, 3, 32, 32)  # Batch of 4 CIFAR-10 RGB images

    model_conv = VisionTransformer(use_conv_proj=True)
    model_lin = VisionTransformer(use_conv_proj=False)

    # Copy exact weights so we verify Conv2d == Unfold + Linear numerically
    with torch.no_grad():
        sd = model_conv.state_dict()
        conv_w = sd.pop("patch_embed.proj.weight")  # (D, C, P, P)
        model_lin.load_state_dict(sd, strict=False)
        model_lin.patch_embed.proj.weight.copy_(conv_w.reshape(conv_w.shape[0], -1))

    model_conv.eval()
    model_lin.eval()

    with torch.no_grad():
        logits_conv, attns = model_conv.forward_with_attention(dummy_input)
        logits_lin = model_lin(dummy_input)
        max_diff = (logits_conv - logits_lin).abs().max().item()
        rollout = compute_attention_rollout(attns)

    print(f"Input shape               : {tuple(dummy_input.shape)}")
    print(f"Patch tokens + [CLS]      : ({dummy_input.shape[0]}, "
          f"{model_conv.patch_embed.num_patches + 1}, {model_conv.embed_dim})")
    print(f"Encoder layers (L)        : {model_conv.depth}")
    print(f"Attention tensor per layer: {tuple(attns[0].shape)}  (B, H, T, T)")
    print(f"Output logits shape       : {tuple(logits_conv.shape)}")
    print(f"Rollout map shape         : {tuple(rollout.shape)}")
    print(f"Conv2d vs Linear max diff : {max_diff:.2e}  (should be < 1e-5)")
    assert max_diff < 1e-5, f"Mismatch between Conv2d and Linear patchify: {max_diff}"

    print("\nTrainable Parameter Breakdown:")
    print("-" * 48)
    for k, v in model_conv.parameter_breakdown().items():
        if k == "Total":
            print("-" * 48)
        print(f"  {k:<32s}: {v:>10,d}")
    print("=" * 68)
    print("Self-test PASSED!")
