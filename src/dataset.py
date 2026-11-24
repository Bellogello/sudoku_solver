import csv
import numpy as np
import torch
from torch.utils.data import Dataset
from huggingface_hub import hf_hub_download

# Precompute [81, 81] peer adjacency mask once (same row, col, or 3x3 box, excluding self)
_IDX = torch.arange(81)
_R, _C = _IDX // 9, _IDX % 9
_B = (_R // 3) * 3 + (_C // 3)
_PEER_MASK = (
    (_R.unsqueeze(1) == _R.unsqueeze(0))
    | (_C.unsqueeze(1) == _C.unsqueeze(0))
    | (_B.unsqueeze(1) == _B.unsqueeze(0))
) & (~torch.eye(81, dtype=torch.bool))


def _random_band_perm(rng: np.random.Generator) -> np.ndarray:
    """Generates a valid row/column permutation preserving 3x3 box structure."""
    bands = rng.permutation(3)
    perm = []
    for b in bands:
        inner = rng.permutation(3)
        perm.extend(b * 3 + inner)
    return np.array(perm, dtype=np.int64)


def augment_sudoku(
    puzzle: np.ndarray,
    solution: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Applies random validity-preserving Sudoku symmetries to a single (81,) puzzle & solution.
    """
    p_grid = puzzle.reshape(9, 9)
    s_grid = solution.reshape(9, 9)

    # 1. Random Transpose (50% chance)
    if rng.random() < 0.5:
        p_grid = p_grid.T
        s_grid = s_grid.T

    # 2. Valid Row & Column permutations
    row_perm = _random_band_perm(rng)
    col_perm = _random_band_perm(rng)
    p_grid = p_grid[row_perm][:, col_perm]
    s_grid = s_grid[row_perm][:, col_perm]

    # 3. Random Digit Permutation (0 stays 0 for blanks; 1..9 mapped bijectively to 1..9)
    digit_map = np.zeros(10, dtype=np.int64)
    digit_map[1:] = rng.permutation(np.arange(1, 10))
    p_grid = digit_map[p_grid]
    s_grid = digit_map[s_grid]

    return p_grid.reshape(81), s_grid.reshape(81)


@torch.no_grad()
def augment_batch_gpu(
    puzzles: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Vectorized GPU symmetry augmentation for an entire batch [B, 81] at once.
    """
    B = puzzles.shape[0]
    device = puzzles.device

    p_grid = puzzles.view(B, 9, 9)
    # targets are 0..8 -> convert temporarily to 1..9 to share digit map with puzzles
    s_grid = (targets + 1).view(B, 9, 9)

    # 1. Batch-wide random transpose (50% chance)
    if torch.rand(1, device=device).item() < 0.5:
        p_grid = p_grid.transpose(1, 2)
        s_grid = s_grid.transpose(1, 2)

    # 2. Valid band & row permutation (shared across batch for speed)
    def _band_perm() -> torch.Tensor:
        bands = torch.randperm(3, device=device)
        inners = torch.stack([torch.randperm(3, device=device) for _ in range(3)])
        return (bands.unsqueeze(1) * 3 + inners).reshape(9)

    row_perm = _band_perm()
    col_perm = _band_perm()
    p_grid = p_grid[:, row_perm][:, :, col_perm]
    s_grid = s_grid[:, row_perm][:, :, col_perm]

    # 3. Per-puzzle random digit relabeling (0 stays 0; 1..9 permuted independently per board)
    rand_scores = torch.rand(B, 9, device=device)
    digit_perm = rand_scores.argsort(dim=-1) + 1  # [B, 9] values in 1..9
    digit_map = torch.cat(
        [torch.zeros(B, 1, dtype=torch.long, device=device), digit_perm], dim=1
    )  # [B, 10]

    p_aug = torch.gather(digit_map, 1, p_grid.reshape(B, 81))
    s_aug = torch.gather(digit_map, 1, s_grid.reshape(B, 81)) - 1  # back to 0..8

    return p_aug, s_aug


@torch.no_grad()
def compute_candidates_gpu(boards: torch.Tensor) -> torch.Tensor:
    """
    Vectorized GPU candidate mask generator.
    Args:
        boards: [B, 81] integer tensor (0 = blank, 1..9 = clues)
    Returns:
        cands:  [B, 81, 9] float tensor (1.0 = legal digit, 0.0 = eliminated)
    """
    B = boards.shape[0]
    device = boards.device
    peer_mask = _PEER_MASK.to(device)  # [81, 81]

    # One-hot encode placed digits 1..9 -> [B, 81, 9]
    placed = torch.zeros(B, 81, 9, device=device, dtype=torch.float32)
    has_digit = boards > 0
    digit_idx = (boards - 1).clamp(0, 8)
    placed.scatter_(-1, digit_idx.unsqueeze(-1), has_digit.float().unsqueeze(-1))

    # A digit is blocked in cell i if any peer j has that digit placed
    blocked = torch.einsum("ij,bjd->bid", peer_mask.float(), placed) > 0  # [B, 81, 9]

    # Empty cells allow unblocked digits; already-filled cells have 0 candidates
    cands = (~blocked) & (~has_digit.unsqueeze(-1))
    return cands.float()


def _parse_board_strings(board_strs: list[str]) -> np.ndarray:
    """Fast vectorized parsing of 81-char strings ('.' or '0' for blank) into int64 [N, 81]."""
    raw = "".join(board_strs).replace(".", "0").encode("ascii")
    arr = np.frombuffer(raw, dtype=np.uint8) - ord("0")
    return arr.reshape(len(board_strs), 81).astype(np.int64)


class SudokuExtremeDataset(Dataset):
    """
    Downloads `sapientinc/sudoku-extreme` CSVs directly via huggingface_hub
    and stores boards as compact tensor arrays in RAM.
    """

    def __init__(
        self,
        split: str = "train",
        max_samples: int | None = None,
        augment: bool = False,
        seed: int = 42,
    ):
        self.augment = augment
        self.rng = np.random.default_rng(seed)

        filename = "train.csv" if split == "train" else "test.csv"
        csv_path = hf_hub_download(
            repo_id="sapientinc/sudoku-extreme",
            filename=filename,
            repo_type="dataset",
        )

        questions: list[str] = []
        answers: list[str] = []

        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            assert reader.fieldnames is not None
            cols = reader.fieldnames

            q_col = "question" if "question" in cols else ("quizzes" if "quizzes" in cols else cols[0])
            a_col = "answer" if "answer" in cols else ("solutions" if "solutions" in cols else cols[1])

            for i, row in enumerate(reader):
                if max_samples is not None and i >= max_samples:
                    break
                questions.append(row[q_col].strip())
                answers.append(row[a_col].strip())

        self.puzzles = torch.from_numpy(_parse_board_strings(questions)).long()
        self.solutions = torch.from_numpy(_parse_board_strings(answers) - 1).long()

    def __len__(self) -> int:
        return self.puzzles.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.augment:
            p_np, s_np = augment_sudoku(
                self.puzzles[idx].numpy(),
                (self.solutions[idx] + 1).numpy(),
                self.rng,
            )
            return torch.from_numpy(p_np).long(), torch.from_numpy(s_np - 1).long()

        return self.puzzles[idx], self.solutions[idx]