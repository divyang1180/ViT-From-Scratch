"""
Train the from-scratch Vision Transformer (ViT) on CIFAR-10.

Features:
    - GPU acceleration with Automatic Mixed Precision (AMP float16)
    - Standard CIFAR-10 data augmentation (RandomCrop, HorizontalFlip,
      ColorJitter, Normalize, RandomErasing)
    - AdamW optimizer with weight decay excluded from biases, LayerNorm,
      [CLS] token, and positional embeddings (standard ViT best practice)
    - Linear learning-rate warmup + Cosine Annealing decay
    - Label smoothing cross-entropy loss + gradient clipping
    - Full metric logging, confusion matrix, per-class precision/recall/F1,
      and saved sample attention maps for visualization.
"""

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from vit import VisionTransformer, compute_attention_rollout

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

# Standard CIFAR-10 channel mean and std computed over the training set
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_datasets(data_dir: str):
    """Load CIFAR-10 once into contiguous uint8/int64 tensors for blazing speed."""
    base_train = datasets.CIFAR10(root=data_dir, train=True, download=True)
    base_test = datasets.CIFAR10(root=data_dir, train=False, download=True)

    # raw .data is numpy uint8 (N, 32, 32, 3) -> tensor (N, 3, 32, 32)
    x_train = torch.from_numpy(base_train.data).permute(0, 3, 1, 2).contiguous()
    y_train = torch.tensor(base_train.targets, dtype=torch.long)

    x_test = torch.from_numpy(base_test.data).permute(0, 3, 1, 2).contiguous()
    y_test = torch.tensor(base_test.targets, dtype=torch.long)

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    test_dataset_pil = datasets.CIFAR10(
        root=data_dir, train=False, download=False, transform=test_transform
    )
    return x_train, y_train, x_test, y_test, test_dataset_pil


def gpu_augment(images: torch.Tensor, mean: torch.Tensor, std: torch.Tensor,
                pad: int = 4, flip_p: float = 0.5, erase_p: float = 0.1) -> torch.Tensor:
    """
    Fast vectorized batch augmentation on GPU:
      1. RandomCrop(32, padding=4) via per-sample slice offsets
      2. RandomHorizontalFlip(p=0.5)
      3. Mild brightness & contrast jitter
      4. Channel-wise Normalize
      5. RandomErasing(p=0.1) (Cutout-style)
    """
    x = images.float().div_(255.0)
    B, C, H, W = x.shape

    # 1. RandomCrop(32, pad=4) with reflect-free zero padding
    if pad > 0:
        padded = torch.nn.functional.pad(x, (pad, pad, pad, pad), mode="reflect")
        out = torch.empty_like(x)
        offsets_y = torch.randint(0, 2 * pad + 1, (B,), device=x.device)
        offsets_x = torch.randint(0, 2 * pad + 1, (B,), device=x.device)
        # Vectorized gather using advanced indexing for 32x32 crops
        grid_y = torch.arange(H, device=x.device)[None, :, None] + offsets_y[:, None, None]
        grid_x = torch.arange(W, device=x.device)[None, None, :] + offsets_x[:, None, None]
        b_idx = torch.arange(B, device=x.device)[:, None, None]
        out = padded[b_idx, :, grid_y, grid_x].permute(0, 3, 1, 2).contiguous()
        x = out

    # 2. RandomHorizontalFlip
    flip_mask = torch.rand(B, device=x.device) < flip_p
    if flip_mask.any():
        x[flip_mask] = x[flip_mask].flip(-1)

    # 3. Mild brightness & contrast jitter
    b_factor = 1.0 + (torch.rand(B, 1, 1, 1, device=x.device) - 0.5) * 0.3
    c_factor = 1.0 + (torch.rand(B, 1, 1, 1, device=x.device) - 0.5) * 0.3
    img_mean = x.mean(dim=(2, 3), keepdim=True)
    x = ((x - img_mean) * c_factor + img_mean) * b_factor
    x = x.clamp_(0.0, 1.0)

    # 4. Normalize
    x = (x - mean) / std

    # 5. RandomErasing (Cutout-like square patch)
    erase_mask = torch.rand(B, device=x.device) < erase_p
    if erase_mask.any():
        eh, ew = 6, 6
        ey = torch.randint(0, H - eh + 1, (B,), device=x.device)
        ex = torch.randint(0, W - ew + 1, (B,), device=x.device)
        for idx in torch.nonzero(erase_mask, as_tuple=False).squeeze(-1):
            y0, x0 = ey[idx].item(), ex[idx].item()
            x[idx, :, y0:y0 + eh, x0:x0 + ew] = 0.0

    return x


def build_optimizer(model: VisionTransformer, lr: float, weight_decay: float):
    """Separate parameters that should and should not receive weight decay."""
    decay_params, no_decay_params = [], []
    no_decay_names = {"cls_token", "pos_embed"}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (
            param.ndim <= 1
            or name.endswith(".bias")
            or any(tok in name for tok in no_decay_names)
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=lr, betas=(0.9, 0.999))


def get_cosine_warmup_lr(step: int, total_steps: int, warmup_steps: int,
                         base_lr: float, min_lr: float) -> float:
    """Linear warmup followed by cosine decay down to min_lr."""
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model: VisionTransformer, x_test: torch.Tensor, y_test: torch.Tensor,
             mean: torch.Tensor, std: torch.Tensor, batch_size: int,
             criterion: nn.Module, device: torch.device, use_amp: bool):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = x_test.size(0)
    all_preds, all_targets, all_probs = [], [], []

    for start in range(0, total_samples, batch_size):
        end = start + batch_size
        images = (x_test[start:end].float().div_(255.0) - mean) / std
        targets = y_test[start:end]

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)

        probs = torch.softmax(logits.float(), dim=-1)
        preds = probs.argmax(dim=-1)

        bs = targets.size(0)
        total_loss += loss.item() * bs
        total_correct += (preds == targets).sum().item()

        all_preds.append(preds.cpu().numpy())
        all_targets.append(targets.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    avg_loss = total_loss / total_samples
    avg_acc = 100.0 * total_correct / total_samples
    return (
        avg_loss,
        avg_acc,
        np.concatenate(all_preds),
        np.concatenate(all_targets),
        np.concatenate(all_probs),
    )


@torch.no_grad()
def collect_visualization_samples(model: VisionTransformer, test_dataset,
                                  device: torch.device, out_path: Path):
    """Collect 24 representative test samples (one per class + extras) with attention."""
    model.eval()
    indices = []
    seen = {c: 0 for c in range(10)}
    for idx in range(len(test_dataset)):
        _, label = test_dataset[idx]
        if seen[label] < 2:
            indices.append(idx)
            seen[label] += 1
        if len(indices) == 20:
            break

    # Also store up to 8 misclassified examples from the first 500 test images
    mis_indices = []
    for idx in range(min(500, len(test_dataset))):
        img, label = test_dataset[idx]
        logits = model(img.unsqueeze(0).to(device))
        pred = logits.argmax(dim=-1).item()
        if pred != label and idx not in indices:
            mis_indices.append(idx)
        if len(mis_indices) == 8:
            break

    chosen = indices + mis_indices
    images = torch.stack([test_dataset[i][0] for i in chosen])
    labels = torch.tensor([test_dataset[i][1] for i in chosen])

    logits, attentions = model.forward_with_attention(images.to(device))
    probs = torch.softmax(logits, dim=-1).cpu()
    preds = probs.argmax(dim=-1)
    rollout = compute_attention_rollout(attentions, discard_ratio=0.2).cpu()
    last_layer_attn = attentions[-1].cpu()  # (M, H, T, T)

    torch.save(
        {
            "images": images,
            "labels": labels,
            "preds": preds,
            "probs": probs,
            "rollout": rollout,
            "last_layer_attn": last_layer_attn,
            "pos_embed": model.patch_embed.pos_embed.detach().cpu(),
            "mean": CIFAR10_MEAN,
            "std": CIFAR10_STD,
            "classes": CIFAR10_CLASSES,
            "n_balanced": len(indices),
        },
        out_path,
    )


def main():
    parser = argparse.ArgumentParser(description="Train from-scratch ViT on CIFAR-10")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--embed-dim", type=int, default=192)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--num-heads", type=int, default=3)
    parser.add_argument("--patch-size", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--drop-path", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Device: {device} | AMP: {use_amp}")
    if use_amp:
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    x_train, y_train, x_test, y_test, test_dataset = get_datasets(args.data_dir)
    # Preload entire CIFAR-10 (~180 MB uint8) straight onto GPU for near-zero IO overhead
    x_train = x_train.to(device)
    y_train = y_train.to(device)
    x_test = x_test.to(device)
    y_test = y_test.to(device)

    mean_t = torch.tensor(CIFAR10_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(CIFAR10_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    model = VisionTransformer(
        image_size=32,
        patch_size=args.patch_size,
        in_channels=3,
        num_classes=10,
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        mlp_ratio=4.0,
        qkv_bias=True,
        dropout=args.dropout,
        attn_drop=0.0,
        drop_path_rate=args.drop_path,
        use_conv_proj=True,
    ).to(device)

    param_breakdown = model.parameter_breakdown()
    print(f"Total trainable parameters: {param_breakdown['Total']:,d}", flush=True)

    criterion_train = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    criterion_eval = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    n_train = x_train.size(0)
    steps_per_epoch = n_train // args.batch_size
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = args.warmup_epochs * steps_per_epoch

    history = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
        "epoch_time_s": [],
    }

    best_val_acc = 0.0
    best_epoch = 0
    best_ckpt_path = out_dir / "vit_cifar10_best.pt"
    global_step = 0
    train_start = time.time()

    for epoch in range(1, args.epochs + 1):
        ep_start = time.time()
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        perm = torch.randperm(n_train, device=device)
        for step_idx in range(steps_per_epoch):
            lr_now = get_cosine_warmup_lr(
                global_step, total_steps, warmup_steps, args.lr, args.min_lr
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            batch_idx = perm[step_idx * args.batch_size:(step_idx + 1) * args.batch_size]
            images = gpu_augment(x_train[batch_idx], mean_t, std_t)
            targets = y_train[batch_idx]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion_train(logits, targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            bs = targets.size(0)
            running_loss += loss.item() * bs
            running_correct += (logits.argmax(dim=-1) == targets).sum().item()
            running_total += bs
            global_step += 1

        train_loss = running_loss / running_total
        train_acc = 100.0 * running_correct / running_total

        val_loss, val_acc, _, _, _ = evaluate(
            model, x_test, y_test, mean_t, std_t, args.batch_size,
            criterion_eval, device, use_amp
        )
        ep_time = time.time() - ep_start

        history["epoch"].append(epoch)
        history["train_loss"].append(round(train_loss, 5))
        history["train_acc"].append(round(train_acc, 3))
        history["val_loss"].append(round(val_loss, 5))
        history["val_acc"].append(round(val_acc, 3))
        history["lr"].append(lr_now)
        history["epoch_time_s"].append(round(ep_time, 2))

        marker = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "val_acc": val_acc,
                    "config": model.config,
                    "state_dict": model.state_dict(),
                },
                best_ckpt_path,
            )
            marker = " *BEST*"

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:6.2f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:6.2f}% | "
            f"LR: {lr_now:.2e} | {ep_time:.1f}s{marker}",
            flush=True,
        )

    total_train_time = time.time() - train_start

    # Load best checkpoint for final detailed evaluation & visualization samples
    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    val_loss, val_acc, preds, targets, probs = evaluate(
        model, x_test, y_test, mean_t, std_t, args.batch_size,
        criterion_eval, device, use_amp
    )

    # Measure inference throughput (images / sec)
    model.eval()
    dummy = torch.randn(128, 3, 32, 32, device=device)
    for _ in range(5):
        with torch.no_grad():
            _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    iters = 30
    with torch.no_grad():
        for _ in range(iters):
            _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t0
    throughput = (128 * iters) / dt

    cm = confusion_matrix(targets, preds).tolist()
    report = classification_report(
        targets, preds, target_names=CIFAR10_CLASSES, output_dict=True
    )

    eval_metrics = {
        "best_epoch": best_epoch,
        "best_val_acc": round(val_acc, 3),
        "best_val_loss": round(val_loss, 5),
        "total_train_time_s": round(total_train_time, 1),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing,
        "throughput_imgs_per_sec": round(throughput, 1),
        "latency_ms_per_image": round(1000.0 / throughput, 4),
        "model_config": model.config,
        "parameter_breakdown": param_breakdown,
        "classes": CIFAR10_CLASSES,
        "confusion_matrix": cm,
        "classification_report": report,
    }

    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    with open(out_dir / "eval_metrics.json", "w") as f:
        json.dump(eval_metrics, f, indent=2)

    collect_visualization_samples(
        model, test_dataset, device, out_dir / "sample_predictions.pt"
    )

    print("\n" + "=" * 68)
    print(f"Training Complete in {total_train_time / 60:.2f} min")
    print(f"Best Val Accuracy : {val_acc:.2f}% (Epoch {best_epoch})")
    print(f"Inference Speed   : {throughput:.0f} imgs/sec")
    print(f"Saved artifacts to: {out_dir.resolve()}")
    print("=" * 68)


if __name__ == "__main__":
    main()
