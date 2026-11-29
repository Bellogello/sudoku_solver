import numpy as np
import torch

from src.core.evaluate import is_valid_sudoku
from src.core.geometry import PEERS, compute_candidates, compute_candidates_gpu


def exact_solve_board(board_np: np.ndarray) -> np.ndarray | None:
    """MRV backtracking solver with naked-single propagation on an [81] board."""
    board = board_np.copy()
    cands = compute_candidates(board)

    # fail fast if starting clues already clash
    for idx in range(81):
        val = int(board[idx])
        if val > 0:
            for p in PEERS[idx]:
                if board[p] == val:
                    return None

    def backtrack() -> bool:
        # propagate all forced singles before making a guess
        while True:
            empties = np.where(board == 0)[0]
            if len(empties) == 0:
                return True
            counts = cands[empties].sum(axis=1)
            if (counts == 0).any():
                return False
            singles = empties[counts == 1]
            if len(singles) == 0:
                break
            for idx in singles:
                if board[idx] != 0:
                    continue
                d_arr = np.where(cands[idx])[0]
                if len(d_arr) == 0:
                    return False
                d = int(d_arr[0]) + 1
                board[idx] = d
                cands[idx, :] = False
                for p in PEERS[idx]:
                    cands[p, d - 1] = False

        empties = np.where(board == 0)[0]
        if len(empties) == 0:
            return True

        # MRV: branch on whichever empty cell has the fewest legal digits left
        counts = cands[empties].sum(axis=1)
        best_cell = int(empties[np.argmin(counts)])
        legal_digits = np.where(cands[best_cell])[0] + 1

        saved_board = board.copy()
        saved_cands = cands.copy()
        for d in legal_digits:
            board[best_cell] = int(d)
            cands[best_cell, :] = False
            for p in PEERS[best_cell]:
                cands[p, int(d) - 1] = False
            if backtrack():
                return True
            board[:] = saved_board
            cands[:] = saved_cands

        return False

    return board if backtrack() else None


@torch.no_grad()
def solve_with_hypothesis_pinning(
    model: torch.nn.Module,
    puzzles: torch.Tensor,
    steps: int = 32,
    max_branches: int = 8,
) -> torch.Tensor:
    """Run neural inference, then pin/search any boards that still have conflicts."""
    model.eval()
    cands = compute_candidates_gpu(puzzles)
    digit_logits, _ = model(puzzles, cand_mask=cands, steps=steps)
    preds = digit_logits[-1].argmax(dim=-1) + 1

    valid = is_valid_sudoku(preds, clues=puzzles)
    if valid.all():
        return preds

    out = preds.clone()
    B = puzzles.shape[0]
    for b in range(B):
        if valid[b]:
            continue

        board = puzzles[b].clone()
        solved_b = None

        # try pinning the tightest unsolved cell in model-confidence order
        b_cands = compute_candidates_gpu(board.unsqueeze(0))[0]
        empties = (board == 0).nonzero(as_tuple=True)[0]
        if len(empties) > 0:
            cand_counts = b_cands[empties].sum(dim=-1)
            pivot = empties[cand_counts.argmin()]
            probs = torch.softmax(digit_logits[-1][b, pivot], dim=-1)
            legal_d = b_cands[pivot].nonzero(as_tuple=True)[0]
            if len(legal_d) > 0:
                ranked = legal_d[probs[legal_d].argsort(descending=True)][:max_branches]
                for d_idx in ranked:
                    trial = board.clone()
                    trial[pivot] = int(d_idx.item()) + 1
                    t_cands = compute_candidates_gpu(trial.unsqueeze(0))
                    t_logits, _ = model(trial.unsqueeze(0), cand_mask=t_cands, steps=steps)
                    t_preds = t_logits[-1].argmax(dim=-1) + 1
                    if is_valid_sudoku(t_preds, clues=trial.unsqueeze(0)).item():
                        solved_b = t_preds[0]
                        break

        # fall back to exact solver if 1-ply neural pinning didn't fix it
        if solved_b is None:
            exact = exact_solve_board(puzzles[b].cpu().numpy())
            if exact is not None:
                solved_b = torch.from_numpy(exact).to(device=puzzles.device, dtype=torch.long)

        if solved_b is not None:
            out[b] = solved_b

    return out