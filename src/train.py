import os
import time
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import (
    SudokuExtremeDataset,
    augment_batch_gpu,
    compute_candidates_gpu,
)
from src.model import RecursiveSudokuTransformer
from src.losses import deep_supervision_loss, infer_technique_targets_gpu
from src.evaluate import evaluate_model


def train(cfg: dict) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Dual-Head RecursiveSudokuTransformer on: {device}")

    model_cfg = cfg["model"]
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]

    # 1. Load datasets (GPU handles symmetry augmentation per batch)
    train_ds = SudokuExtremeDataset(
        split="train",
        max_samples=data_cfg.get("train_samples"),
        augment=False,
    )
    val_ds = SudokuExtremeDataset(
        split="test",
        max_samples=data_cfg.get("val_samples", 2048),
        augment=False,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=data_cfg["batch_size"],
        shuffle=True,
        num_workers=data_cfg.get("num_workers", 0),
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=data_cfg["batch_size"] * 2,
        shuffle=False,
        num_workers=data_cfg.get("num_workers", 0),
        pin_memory=(device.type == "cuda"),
    )

    # 2. Initialize Model
    model = RecursiveSudokuTransformer(
        d_model=model_cfg["d_model"],
        n_heads=model_cfg["n_heads"],
        n_layers=model_cfg["n_layers"],
        steps=model_cfg["steps"],
        mlp_ratio=model_cfg["mlp_ratio"],
    ).to(device)

    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model Parameters: {param_count:,} | Train Boards: {len(train_ds):,} | Val Boards: {len(val_ds):,}")

    # 3. Optimizer, Scheduler, and Mixed Precision
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
        betas=(0.9, 0.95),
    )

    epochs = int(train_cfg["epochs"])
    total_steps = epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, total_steps), eta_min=1e-5
    )

    use_amp = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (use_amp and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    ckpt_dir = train_cfg.get("checkpoint_dir", "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    best_solve_rate = -1.0

    # 4. Training Loop
    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        running_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False)
        for puzzles, targets in pbar:
            puzzles = puzzles.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            # Vectorized GPU symmetry augmentation + candidate mask + technique labels
            puzzles, targets = augment_batch_gpu(puzzles, targets)
            cands = compute_candidates_gpu(puzzles)
            tech_targets = infer_technique_targets_gpu(puzzles, cands, targets)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_amp
            ):
                all_digit_logits, all_tech_logits = model(
                    puzzles,
                    cand_mask=cands,
                    corrupt_prob=float(train_cfg["corrupt_prob"]),
                )
                loss = deep_supervision_loss(
                    all_digit_logits,
                    all_tech_logits,
                    targets,
                    tech_targets,
                    tech_weight=float(train_cfg.get("tech_weight", 0.25)),
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(train_cfg["grad_clip"])
            )
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

        avg_loss = running_loss / max(1, len(train_loader))
        dt = time.perf_counter() - t0

        # 5. Validation & Checkpointing
        if epoch % int(train_cfg.get("eval_every", 1)) == 0:
            metrics = evaluate_model(model, val_loader, device)
            solve_rate = metrics["solve_rate"]
            cell_acc = metrics["cell_acc"]

            print(
                f"Epoch {epoch:02d}/{epochs:02d} ({dt:.1f}s) | "
                f"Loss: {avg_loss:.4f} | "
                f"Val Solve Rate: {solve_rate:.2f}% | "
                f"Val Cell Acc: {cell_acc:.2f}%"
            )

            if solve_rate >= best_solve_rate:
                best_solve_rate = solve_rate
                ckpt_path = os.path.join(ckpt_dir, "best_model.pt")
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "best_solve_rate": best_solve_rate,
                        "config": cfg,
                    },
                    ckpt_path,
                )
                print(f"  -> Saved new best checkpoint ({best_solve_rate:.2f}%) to {ckpt_path}")