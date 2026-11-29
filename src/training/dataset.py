import os
import random
import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, TensorDataset

from src.core.geometry import compute_candidates_gpu  # noqa: F401
from src.core.techniques import TECHNIQUE_NAMES
from src.training.gpu_labeler import GPUSudokuGeometry, label_batch_gpu


def _parse_split(split_ds, limit: int) -> tuple[torch.Tensor, torch.Tensor]:
    n = min(limit, len(split_ds))
    sub = split_ds.select(range(n))
    p_key = "question" if "question" in sub.column_names else "puzzle"
    s_key = "answer" if "answer" in sub.column_names else "solution"

    xs = np.zeros((n, 81), dtype=np.int64)
    ys = np.zeros((n, 81), dtype=np.int64)
    for i, row in enumerate(sub):
        # clues stay 0..9 (0=empty), targets are 0-indexed (0..8) for cross-entropy
        xs[i] = [int(ch) for ch in row[p_key].replace(".", "0")]
        ys[i] = [int(ch) - 1 for ch in row[s_key]]
    return torch.from_numpy(xs), torch.from_numpy(ys)


def load_sudoku_datasets(
    train_samples: int = 150_000,
    val_samples: int = 2048,
    gpu_label_batch: int = 2048,
    cache_path: str | None = None,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load sapientinc/sudoku-extreme and GPU-label train techniques (or load cached .pt)."""
    if cache_path and os.path.exists(cache_path):
        cached = torch.load(cache_path, weights_only=True)
        return (
            cached["train_x"],
            cached["train_y"],
            cached["train_tech"].long(),
            cached["val_x"],
            cached["val_y"],
        )

    target_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = load_dataset("sapientinc/sudoku-extreme")

    train_x, train_y = _parse_split(ds["train"], train_samples)
    val_split = ds["test"] if "test" in ds else ds["validation"]
    val_x, val_y = _parse_split(val_split, val_samples)

    geom = GPUSudokuGeometry(target_device)
    # 255 marks given clues / ignore_index while staying uint8
    train_tech = torch.full((len(train_x), 81), 255, dtype=torch.uint8)

    for start in range(0, len(train_x), gpu_label_batch):
        end = min(start + gpu_label_batch, len(train_x))
        bx = train_x[start:end].to(target_device)
        by = train_y[start:end].to(target_device)
        b_tech = label_batch_gpu(bx, by, geom)
        train_tech[start:end] = b_tech.to(torch.uint8).cpu()

    valid_tids = train_tech[train_tech != 255].numpy()
    unique_tids, counts = np.unique(valid_tids, return_counts=True)
    print(f"Labeled {len(train_x):,} puzzles ({len(unique_tids)} unique techniques):")
    for tid, cnt in sorted(zip(unique_tids, counts), key=lambda x: -x[1]):
        print(f"  - {TECHNIQUE_NAMES[int(tid)]}: {cnt:,} cells")

    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        torch.save(
            {
                "train_x": train_x,
                "train_y": train_y,
                "train_tech": train_tech,
                "val_x": val_x,
                "val_y": val_y,
            },
            cache_path,
        )

    return train_x, train_y, train_tech.long(), val_x, val_y


def augment_triplet_gpu(
    puzzles: torch.Tensor,
    targets: torch.Tensor,
    tech_targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply random Sudoku symmetries (transpose, band/stack perms, digit relabeling)."""
    B = puzzles.shape[0]
    device = puzzles.device

    p_grid = puzzles.view(B, 9, 9)
    t_grid = targets.view(B, 9, 9)
    tech_grid = tech_targets.view(B, 9, 9)

    if random.random() < 0.5:
        p_grid = p_grid.transpose(1, 2)
        t_grid = t_grid.transpose(1, 2)
        tech_grid = tech_grid.transpose(1, 2)

    band_order = torch.randperm(3, device=device)
    row_perm = torch.cat([b * 3 + torch.randperm(3, device=device) for b in band_order])
    stack_order = torch.randperm(3, device=device)
    col_perm = torch.cat([s * 3 + torch.randperm(3, device=device) for s in stack_order])

    p_grid = p_grid[:, row_perm][:, :, col_perm].contiguous()
    t_grid = t_grid[:, row_perm][:, :, col_perm].contiguous()
    tech_grid = tech_grid[:, row_perm][:, :, col_perm].contiguous()

    p_flat = p_grid.view(B, 81)
    t_flat = t_grid.view(B, 81)
    tech_flat = tech_grid.view(B, 81)

    # digit relabeling doesn't change which logical technique applies at each cell
    digit_perm = torch.randperm(9, device=device)
    clue_map = torch.cat([torch.zeros(1, dtype=torch.long, device=device), digit_perm + 1])
    return clue_map[p_flat], digit_perm[t_flat], tech_flat


def create_dataloaders(
    train_samples: int = 150_000,
    val_samples: int = 2048,
    batch_size: int = 256,
    gpu_label_batch: int = 2048,
    cache_path: str | None = None,
    device: torch.device | None = None,
) -> tuple[DataLoader, DataLoader]:
    train_x, train_y, train_tech, val_x, val_y = load_sudoku_datasets(
        train_samples=train_samples,
        val_samples=val_samples,
        gpu_label_batch=gpu_label_batch,
        cache_path=cache_path,
        device=device,
    )

    train_loader = DataLoader(
        TensorDataset(train_x, train_y, train_tech),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        TensorDataset(val_x, val_y),
        batch_size=batch_size,
        shuffle=False,
    )
    return train_loader, val_loader

def augment_sudoku(
    puzzles: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # 2-tensor wrapper for callers without technique maps
    dummy_tech = torch.zeros_like(puzzles)
    aug_p, aug_t, _ = augment_triplet_gpu(puzzles, targets, dummy_tech)
    return aug_p, aug_t