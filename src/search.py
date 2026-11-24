import torch
import torch.nn.functional as F
from src.dataset import compute_candidates_gpu
from src.evaluate import is_valid_sudoku


@torch.no_grad()
def solve_with_hypothesis_pinning(
    model: torch.nn.Module,
    puzzles: torch.Tensor,
    steps: int = 24,
    max_depth: int = 4,
    beam_width: int = 8,
) -> torch.Tensor:
    """
    GPU-saturated Batched Beam Search with Hypothesis-Pinning:
    Expands all unsolved boards in the batch simultaneously in parallel GPU passes.

    Args:
        model:      Trained dual-head RecursiveSudokuTransformer
        puzzles:    [B, 81] integer tensor (0 = blank, 1..9 = clues)
        steps:      Recursion depth per forward pass
        max_depth:  Number of branching steps
        beam_width: Maximum active hypotheses maintained per puzzle
    Returns:
        results:    [B, 81] best predicted boards (digits 1..9)
    """
    model.eval()
    device = puzzles.device
    results = torch.zeros_like(puzzles)

    # 1. Initial parallel pass across the full batch
    init_cands = compute_candidates_gpu(puzzles)
    init_digit_logits, _ = model(puzzles, cand_mask=init_cands, steps=steps)
    preds = init_digit_logits[-1].argmax(dim=-1) + 1

    solved_mask = is_valid_sudoku(preds, clues=puzzles)
    results[solved_mask] = preds[solved_mask]

    unsolved_idx = (~solved_mask).nonzero(as_tuple=True)[0]
    if unsolved_idx.numel() == 0:
        return results

    # 2. Initialize beam buffers for remaining unsolved boards
    U = unsolved_idx.numel()
    orig_clues = puzzles[unsolved_idx]
    beams = orig_clues.unsqueeze(1)  # [U, 1, 81]
    beam_scores = torch.zeros((U, 1), device=device)
    active_mask = torch.ones(U, dtype=torch.bool, device=device)

    for _ in range(max_depth):
        active_indices = active_mask.nonzero(as_tuple=True)[0]
        if active_indices.numel() == 0:
            break

        curr_beams = beams[active_indices]          # [A, K, 81]
        curr_scores = beam_scores[active_indices]   # [A, K]
        curr_clues = orig_clues[active_indices]     # [A, 81]
        A, K, _ = curr_beams.shape

        # Evaluate ALL active beams across ALL unsolved puzzles in ONE GPU pass
        flat_beams = curr_beams.reshape(A * K, 81)
        flat_cands = compute_candidates_gpu(flat_beams)
        flat_digit_logits, _ = model(flat_beams, cand_mask=flat_cands, steps=steps)
        flat_logits = flat_digit_logits[-1]         # [A*K, 81, 9]
        flat_preds = flat_logits.argmax(dim=-1) + 1

        # Check which beams just became valid solutions
        expanded_clues = curr_clues.unsqueeze(1).expand(A, K, 81).reshape(A * K, 81)
        valid_flat = is_valid_sudoku(flat_preds, clues=expanded_clues).view(A, K)

        any_valid = valid_flat.any(dim=1)
        if any_valid.any():
            for local_i in any_valid.nonzero(as_tuple=True)[0].tolist():
                first_k = int(valid_flat[local_i].nonzero(as_tuple=True)[0][0].item())
                global_u = int(active_indices[local_i].item())
                orig_b = int(unsolved_idx[global_u].item())
                results[orig_b] = flat_preds.view(A, K, 81)[local_i, first_k]
                active_mask[global_u] = False

        still_unsolved = (~any_valid).nonzero(as_tuple=True)[0]
        if still_unsolved.numel() == 0:
            break

        rem_beams = curr_beams[still_unsolved]                  # [R, K, 81]
        rem_scores = curr_scores[still_unsolved]                # [R, K]
        rem_logits = flat_logits.view(A, K, 81, 9)[still_unsolved]
        R = rem_beams.shape[0]

        # Find most ambiguous empty cell per beam and branch on its top-2 digits
        probs = F.softmax(rem_logits, dim=-1)                   # [R, K, 81, 9]
        max_probs, _ = probs.max(dim=-1)                        # [R, K, 81]
        empty_mask = rem_beams == 0
        max_probs = torch.where(empty_mask, max_probs, torch.tensor(2.0, device=device))

        hardest_cell = max_probs.argmin(dim=-1)                 # [R, K]
        cell_probs = torch.gather(
            probs, 2, hardest_cell.unsqueeze(-1).unsqueeze(-1).expand(R, K, 1, 9)
        ).squeeze(2)                                            # [R, K, 9]

        top2_probs, top2_idx = cell_probs.topk(2, dim=-1)       # [R, K, 2]
        top2_digits = top2_idx + 1

        # Create 2 children per beam using scatter_ -> [R, 2*K, 81]
        child_beams = rem_beams.unsqueeze(2).repeat(1, 1, 2, 1)  # [R, K, 2, 81]
        target_idx = hardest_cell.view(R, K, 1, 1).expand(R, K, 2, 1)
        child_beams.scatter_(-1, target_idx, top2_digits.unsqueeze(-1))
        child_beams = child_beams.reshape(R, 2 * K, 81)

        # Accumulate log-probability scores and prune back to top `beam_width`
        child_scores = (rem_scores.unsqueeze(-1) + torch.log(top2_probs + 1e-8)).reshape(R, 2 * K)
        next_k = min(beam_width, 2 * K)
        top_beam_scores, top_beam_idx = child_scores.topk(next_k, dim=-1)

        pruned_beams = torch.gather(
            child_beams, 1, top_beam_idx.unsqueeze(-1).expand(R, next_k, 81)
        )

        new_beams = torch.zeros((U, next_k, 81), dtype=torch.long, device=device)
        new_scores = torch.full((U, next_k), -1e9, device=device)

        global_rem = active_indices[still_unsolved]
        new_beams[global_rem] = pruned_beams
        new_scores[global_rem] = top_beam_scores
        beams = new_beams
        beam_scores = new_scores

    # 3. Fallback for any board still unsolved after max_depth
    remaining_u = active_mask.nonzero(as_tuple=True)[0]
    if remaining_u.numel() > 0:
        best_remaining = beams[remaining_u, 0]
        fb_cands = compute_candidates_gpu(best_remaining)
        fb_logits, _ = model(best_remaining, cand_mask=fb_cands, steps=steps)
        fallback_preds = fb_logits[-1].argmax(dim=-1) + 1
        results[unsolved_idx[remaining_u]] = fallback_preds

    return results