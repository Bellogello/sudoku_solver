import numpy as np
import torch
import torch.nn.functional as F

ROWS: list[list[int]] = [[r * 9 + c for c in range(9)] for r in range(9)]
COLS: list[list[int]] = [[r * 9 + c for r in range(9)] for c in range(9)]
BOXES: list[list[int]] = [
    [(br * 3 + dr) * 9 + (bc * 3 + dc) for dr in range(3) for dc in range(3)]
    for br in range(3)
    for bc in range(3)
]
ALL_HOUSES: list[list[int]] = ROWS + COLS + BOXES

PEERS: list[set[int]] = [set() for _ in range(81)]
for _house in ALL_HOUSES:
    for _cell in _house:
        PEERS[_cell].update(_house)
for _i in range(81):
    PEERS[_i].discard(_i)

CELL_BOX: list[int] = [(i // 9 // 3) * 3 + (i % 9 // 3) for i in range(81)]

_IDX = torch.arange(81)
_ROWS = _IDX // 9
_COLS = _IDX % 9
_BOXES = (_ROWS // 3) * 3 + (_COLS // 3)
PEER_MATRIX: torch.Tensor = (
    (_ROWS.unsqueeze(0) == _ROWS.unsqueeze(1))
    | (_COLS.unsqueeze(0) == _COLS.unsqueeze(1))
    | (_BOXES.unsqueeze(0) == _BOXES.unsqueeze(1))
)
PEER_MATRIX.fill_diagonal_(False)  # a cell doesn't constrain itself


def compute_candidates(board: np.ndarray) -> np.ndarray:
    """Return [81, 9] bool mask of legal digits for a 1D board (0=empty, 1..9=placed)."""
    cands = np.ones((81, 9), dtype=bool)
    for idx in range(81):
        val = int(board[idx])
        if val > 0:
            cands[idx, :] = False
            for p in PEERS[idx]:
                cands[p, val - 1] = False
    return cands


@torch.no_grad()
def compute_candidates_gpu(boards: torch.Tensor) -> torch.Tensor:
    """Batched candidate mask [B, 81, 9] on boards' device."""
    peer_mask = PEER_MATRIX.to(device=boards.device, dtype=torch.float32)
    # drop channel 0 (empty cells) before counting peer placements
    placed_oh = F.one_hot(boards, num_classes=10)[:, :, 1:].float()
    peer_counts = torch.einsum("ij,bjd->bid", peer_mask, placed_oh)
    empty_mask = (boards == 0).unsqueeze(-1)
    return empty_mask & (peer_counts == 0)