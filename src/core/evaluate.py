import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.core.geometry import compute_candidates_gpu


@torch.no_grad()
def is_valid_sudoku(preds: torch.Tensor, clues: torch.Tensor) -> torch.Tensor:
    B = preds.shape[0]
    clues_ok = ((clues == 0) | (preds == clues)).all(dim=1)
    grid = preds.view(B, 9, 9)
    # sum of 2^(d-1) == 511 iff digits 1..9 each appear once in the house
    target_bits = (1 << 9) - 1

    row_bits = (1 << (grid - 1)).sum(dim=2)
    col_bits = (1 << (grid - 1)).sum(dim=1)
    boxes = grid.view(B, 3, 3, 3, 3).permute(0, 1, 3, 2, 4).reshape(B, 9, 9)
    box_bits = (1 << (boxes - 1)).sum(dim=2)

    return (
        clues_ok
        & (row_bits == target_bits).all(dim=1)
        & (col_bits == target_bits).all(dim=1)
        & (box_bits == target_bits).all(dim=1)
    )


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    eval_steps: int = 24,
) -> tuple[float, float]:
    model.eval()
    total_boards = 0
    solved_boards = 0
    total_empty = 0
    correct_empty = 0

    for puzzles, targets in val_loader:
        puzzles = puzzles.to(device)
        targets = targets.to(device)
        cands = compute_candidates_gpu(puzzles)
        digit_logits, _ = model(puzzles, cand_mask=cands, steps=eval_steps)
        preds = digit_logits[-1].argmax(dim=-1) + 1

        solved = is_valid_sudoku(preds, puzzles)
        solved_boards += int(solved.sum().item())
        total_boards += puzzles.shape[0]

        empty = puzzles == 0
        # dataset targets are 0..8 whereas preds are 1..9
        correct_empty += int(((preds - 1 == targets) & empty).sum().item())
        total_empty += int(empty.sum().item())

    return solved_boards / max(1, total_boards), correct_empty / max(1, total_empty)