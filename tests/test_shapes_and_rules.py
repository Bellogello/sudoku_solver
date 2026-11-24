import numpy as np
import torch
from src.model import RecursiveSudokuTransformer
from src.dataset import augment_sudoku
from src.evaluate import is_valid_sudoku


# Known valid solved Sudoku board
SOLVED_BOARD = np.array([
    5, 3, 4, 6, 7, 8, 9, 1, 2,
    6, 7, 2, 1, 9, 5, 3, 4, 8,
    1, 9, 8, 3, 4, 2, 5, 6, 7,
    8, 5, 9, 7, 6, 1, 4, 2, 3,
    4, 2, 6, 8, 5, 3, 7, 9, 1,
    7, 1, 3, 9, 2, 4, 8, 5, 6,
    9, 6, 1, 5, 3, 7, 2, 8, 4,
    2, 8, 7, 4, 1, 9, 6, 3, 5,
    3, 4, 5, 2, 8, 6, 1, 7, 9,
], dtype=np.int64)

PUZZLE_BOARD = np.array([
    5, 3, 0, 0, 7, 0, 0, 0, 0,
    6, 0, 0, 1, 9, 5, 0, 0, 0,
    0, 9, 8, 0, 0, 0, 0, 6, 0,
    8, 0, 0, 0, 6, 0, 0, 0, 3,
    4, 0, 0, 8, 0, 3, 0, 0, 1,
    7, 0, 0, 0, 2, 0, 0, 0, 6,
    0, 6, 0, 0, 0, 0, 2, 8, 0,
    0, 0, 0, 4, 1, 9, 0, 0, 5,
    0, 0, 0, 0, 8, 0, 0, 7, 9,
], dtype=np.int64)


def test_rule_checker():
    valid_t = torch.from_numpy(SOLVED_BOARD).unsqueeze(0)
    clues_t = torch.from_numpy(PUZZLE_BOARD).unsqueeze(0)
    assert is_valid_sudoku(valid_t, clues_t).item() is True

    broken = valid_t.clone()
    broken[0, 0] = 3  # Duplicate 3 in top row
    assert is_valid_sudoku(broken, clues_t).item() is False


def test_symmetry_augmentation_preserves_validity():
    rng = np.random.default_rng(123)
    for _ in range(50):
        aug_p, aug_s = augment_sudoku(PUZZLE_BOARD, SOLVED_BOARD, rng)
        assert is_valid_sudoku(
            torch.from_numpy(aug_s).unsqueeze(0),
            torch.from_numpy(aug_p).unsqueeze(0),
        ).item() is True


def test_single_puzzle_overfit():
    """Proves gradients flow cleanly through all 16 recursive steps."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RecursiveSudokuTransformer(d_model=64, n_heads=4, n_layers=2, steps=8).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

    x = torch.from_numpy(PUZZLE_BOARD).unsqueeze(0).to(device)
    y = torch.from_numpy(SOLVED_BOARD - 1).unsqueeze(0).to(device)

    for _ in range(120):
        optimizer.zero_grad()
        logits_list = model(x)
        loss = sum(torch.nn.functional.cross_entropy(l.view(-1, 9), y.view(-1)) for l in logits_list)
        loss.backward()
        optimizer.step()

    preds = model(x)[-1].argmax(dim=-1) + 1
    assert is_valid_sudoku(preds, clues=x).item() is True