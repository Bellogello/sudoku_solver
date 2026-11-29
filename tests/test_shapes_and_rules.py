import numpy as np
import torch

from src.core.evaluate import is_valid_sudoku
from src.core.geometry import compute_candidates_gpu
from src.core.model import RecursiveSudokuTransformer
from src.training.dataset import augment_triplet_gpu

PUZZLE_BOARD = np.array(
    [
        5, 3, 0, 0, 7, 0, 0, 0, 0,
        6, 0, 0, 1, 9, 5, 0, 0, 0,
        0, 9, 8, 0, 0, 0, 0, 6, 0,
        8, 0, 0, 0, 6, 0, 0, 0, 3,
        4, 0, 0, 8, 0, 3, 0, 0, 1,
        7, 0, 0, 0, 2, 0, 0, 0, 6,
        0, 6, 0, 0, 0, 0, 2, 8, 0,
        0, 0, 0, 4, 1, 9, 0, 0, 5,
        0, 0, 0, 0, 8, 0, 0, 7, 9,
    ],
    dtype=np.int64,
)

SOLVED_BOARD = np.array(
    [
        5, 3, 4, 6, 7, 8, 9, 1, 2,
        6, 7, 2, 1, 9, 5, 3, 4, 8,
        1, 9, 8, 3, 4, 2, 5, 6, 7,
        8, 5, 9, 7, 6, 1, 4, 2, 3,
        4, 2, 6, 8, 5, 3, 7, 9, 1,
        7, 1, 3, 9, 2, 4, 8, 5, 6,
        9, 6, 1, 5, 3, 7, 2, 8, 4,
        2, 8, 7, 4, 1, 9, 6, 3, 5,
        3, 4, 5, 2, 8, 6, 1, 7, 9,
    ],
    dtype=np.int64,
)


def test_board_validity_checker():
    clues = torch.from_numpy(PUZZLE_BOARD).unsqueeze(0)
    solved = torch.from_numpy(SOLVED_BOARD).unsqueeze(0)
    assert is_valid_sudoku(solved, clues).item() is True

    broken = solved.clone()
    broken[0, 2] = 5  # duplicate 5 in row 0
    assert is_valid_sudoku(broken, clues).item() is False


def test_symmetry_augmentation_preserves_validity():
    puzzles = torch.from_numpy(PUZZLE_BOARD).unsqueeze(0).repeat(16, 1)
    targets = torch.from_numpy(SOLVED_BOARD - 1).unsqueeze(0).repeat(16, 1)
    tech_map = torch.arange(81).unsqueeze(0).repeat(16, 1)

    for _ in range(10):
        aug_p, aug_t, aug_tech = augment_triplet_gpu(puzzles, targets, tech_map)
        assert is_valid_sudoku(aug_t + 1, aug_p).all().item() is True
        # spatial perms move technique IDs with cells; digit relabeling shouldn't touch them
        assert (aug_tech.sort(dim=1).values == tech_map).all().item()


def test_single_puzzle_overfit():
    # smoke test: overfit one board to verify gradients flow through the unrolled loop
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RecursiveSudokuTransformer(d_model=64, n_heads=4, n_layers=2, steps=8).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

    x = torch.from_numpy(PUZZLE_BOARD).unsqueeze(0).to(device)
    y = torch.from_numpy(SOLVED_BOARD - 1).unsqueeze(0).to(device)
    cands = compute_candidates_gpu(x)

    for _ in range(120):
        optimizer.zero_grad()
        digit_logits_list, _ = model(x, cand_mask=cands)
        loss = torch.stack([
            torch.nn.functional.cross_entropy(logits.view(-1, 9), y.view(-1))
            for logits in digit_logits_list
        ]).sum()
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        digit_logits_list, _ = model(x, cand_mask=cands)
        preds = digit_logits_list[-1].argmax(dim=-1) + 1
        assert is_valid_sudoku(preds, x).item() is True