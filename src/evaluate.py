import torch
from torch.utils.data import DataLoader
from src.dataset import compute_candidates_gpu

# Precompute [27, 9] house indices (9 rows, 9 cols, 9 boxes) once
_IDX = torch.arange(81)
_R, _C = _IDX // 9, _IDX % 9
_B = (_R // 3) * 3 + (_C // 3)

_HOUSE_INDICES = torch.stack(
    [_IDX[_R == i] for i in range(9)]
    + [_IDX[_C == i] for i in range(9)]
    + [_IDX[_B == i] for i in range(9)],
    dim=0,
)  # [27, 9]


@torch.no_grad()
def is_valid_sudoku(
    boards: torch.Tensor,
    clues: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Vectorized GPU Sudoku rule verifier.
    Checks that every row, column, and 3x3 box contains digits 1..9 exactly once,
    and that all non-zero given clues are preserved.

    Args:
        boards: [B, 81] integer tensor with predicted digits in {1..9}
        clues:  Optional [B, 81] integer tensor (0 = blank, 1..9 = given clues)
    Returns:
        valid:  [B] boolean tensor
    """
    B = boards.shape[0]
    device = boards.device

    # 1. All entries must be in 1..9
    in_range = (boards >= 1) & (boards <= 9)
    valid = in_range.all(dim=-1)

    # 2. Check all 27 houses (rows, cols, 3x3 boxes) for exact set {1..9}
    houses = _HOUSE_INDICES.to(device).unsqueeze(0).expand(B, 27, 9)  # [B, 27, 9]
    house_vals = torch.gather(
        boards.unsqueeze(1).expand(B, 27, 81), 2, houses
    )  # [B, 27, 9]

    # One-hot count of digits 1..9 in each house must equal 1 everywhere
    one_hot = torch.zeros(B, 27, 9, device=device, dtype=torch.int32)
    clamped = (house_vals - 1).clamp(0, 8)
    one_hot.scatter_add_(2, clamped, torch.ones_like(clamped, dtype=torch.int32))
    houses_valid = (one_hot == 1).all(dim=-1).all(dim=-1)
    valid = valid & houses_valid

    # 3. Preserve original clues
    if clues is not None:
        clue_mask = clues > 0
        clues_preserved = ((boards == clues) | (~clue_mask)).all(dim=-1)
        valid = valid & clues_preserved

    return valid


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    steps: int | None = None,
) -> dict[str, float]:
    """
    Evaluates whole-board solve rate, cell-level accuracy, and technique accuracy.
    """
    model.eval()
    total_boards = 0
    solved_boards = 0
    total_empty_cells = 0
    correct_empty_cells = 0

    for puzzles, targets in loader:
        puzzles = puzzles.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)  # 0..8

        cands = compute_candidates_gpu(puzzles)
        all_digit_logits, _ = model(puzzles, cand_mask=cands, steps=steps)
        final_logits = all_digit_logits[-1]  # [B, 81, 9]

        pred_idx = final_logits.argmax(dim=-1)  # 0..8
        pred_digits = pred_idx + 1              # 1..9

        # Whole-board rule validity
        valid_mask = is_valid_sudoku(pred_digits, clues=puzzles)
        solved_boards += int(valid_mask.sum().item())
        total_boards += puzzles.shape[0]

        # Cell accuracy on originally blank cells
        empty_mask = puzzles == 0
        correct_empty_cells += int(((pred_idx == targets) & empty_mask).sum().item())
        total_empty_cells += int(empty_mask.sum().item())

    solve_rate = (solved_boards / max(1, total_boards)) * 100.0
    cell_acc = (correct_empty_cells / max(1, total_empty_cells)) * 100.0

    return {
        "solve_rate": solve_rate,
        "cell_acc": cell_acc,
        "solved": solved_boards,
        "total": total_boards,
    }