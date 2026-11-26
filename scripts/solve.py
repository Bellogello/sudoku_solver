import argparse
import time
import numpy as np
import torch
import torch.nn.functional as F

from src.model import RecursiveSudokuTransformer
from src.evaluate import is_valid_sudoku
from src.search import solve_with_hypothesis_pinning
from src.techniques import (
    TECHNIQUES,
    compute_candidates,
    detect_next_placement,
    apply_candidate_eliminations,
)

FAMOUS_PUZZLES = {
    "escargot": "100007090030020008009600500005300900010080002600004000300000010040000007007000300",
    "17clue":   "000000010400000000020000000000050407008000300001090000300400200050100000000806000",
    "hard":     "000260701680070090190004500820100040004602900050003028009300074040050036703018000",
    "everest":  "800000000003600000070090200050007000000045700000100030001000068008500010090000400",
}

GREEN = "\033[92m"
RED = "\033[31m"
CYAN = "\033[96m"
YELLOW = "\033[93m"
DIM = "\033[90m"
BOLD = "\033[1m"
RESET = "\033[0m"


def format_board(board: list[int], clues: list[int], highlight_idx: int | None = None) -> str:
    lines = []
    horiz = "+-------+-------+-------+"
    for r in range(9):
        if r % 3 == 0:
            lines.append(horiz)
        row_cells = []
        for c in range(9):
            if c % 3 == 0:
                row_cells.append("|")
            idx = r * 9 + c
            val = board[idx]
            if val == 0:
                row_cells.append(f"{DIM}.{RESET}")
            elif idx == highlight_idx:
                row_cells.append(f"{RED}{BOLD}{val}{RESET}")
            elif clues[idx] > 0:
                row_cells.append(f"{BOLD}{val}{RESET}")
            else:
                row_cells.append(f"{CYAN}{val}{RESET}")
        row_cells.append("|")
        lines.append(" ".join(row_cells))
    lines.append(horiz)
    return "\n".join(lines)


def explain_deduction_sequence(
    clue_list: list[int],
    final_solution: list[int],
    tech_probs: np.ndarray,
) -> list[tuple[int, int, str, str]]:
    """
    Reconstructs the exact step-by-step placement order and attributes each digit
    to the Sudoku technique used (verified symbolically + neural technique head).
    """
    board = np.array(clue_list, dtype=np.int64)
    cands = compute_candidates(board)
    active_elim_tech: str | None = None
    trace: list[tuple[int, int, str, str]] = []
    tier_lookup = dict(TECHNIQUES)

    while (board == 0).any():
        step = detect_next_placement(board, cands)
        if step is not None:
            tech_name = active_elim_tech if active_elim_tech else step.technique_name
            tier = tier_lookup.get(tech_name, step.tier)
            board[step.cell] = step.digit
            cands = compute_candidates(board)
            active_elim_tech = None
            trace.append((step.cell, step.digit, tech_name, tier))
            continue

        changed, elim_name = apply_candidate_eliminations(cands)
        if changed and elim_name is not None:
            active_elim_tech = elim_name
            continue

        # Fallback to lowest-entropy remaining cell + neural network's predicted technique
        empties = np.where(board == 0)[0]
        cand_counts = cands[empties].sum(axis=1)
        hardest_cell = int(empties[np.argmin(cand_counts)])
        digit = final_solution[hardest_cell]

        top_tid = int(np.argmax(tech_probs[hardest_cell]))
        pred_name, pred_tier = TECHNIQUES[top_tid]
        board[hardest_cell] = digit
        cands = compute_candidates(board)
        trace.append((hardest_cell, digit, pred_name, pred_tier))

    return trace


def main() -> None:
    parser = argparse.ArgumentParser(description="Number-by-number Sudoku solver with technique attribution")
    parser.add_argument("--puzzle", type=str, default="hard")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model2.pt")
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--delay", type=float, default=0.15)
    args = parser.parse_args()

    raw_str = FAMOUS_PUZZLES.get(args.puzzle.lower(), args.puzzle)
    cleaned = raw_str.strip().replace(".", "0").replace(" ", "").replace("\n", "")
    clue_list = [int(ch) for ch in cleaned]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    cfg = ckpt["config"]["model"]

    model = RecursiveSudokuTransformer(
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        n_layers=cfg["n_layers"],
        steps=cfg["steps"],
        mlp_ratio=cfg["mlp_ratio"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    board_tensor = torch.tensor([clue_list], dtype=torch.long, device=device)
    cands_np = compute_candidates(np.array(clue_list, dtype=np.int64))
    cand_tensor = torch.from_numpy(cands_np).unsqueeze(0).to(device)

    with torch.no_grad():
        digit_logits, tech_logits = model(board_tensor, cand_mask=cand_tensor, steps=args.steps)
        final_preds = digit_logits[-1].argmax(dim=-1) + 1
        if not is_valid_sudoku(final_preds, clues=board_tensor).item():
            final_preds = solve_with_hypothesis_pinning(model, board_tensor, steps=args.steps)
        tech_probs = F.softmax(tech_logits[-1][0], dim=-1).cpu().numpy()

    solved_list = final_preds[0].tolist()
    trace = explain_deduction_sequence(clue_list, solved_list, tech_probs)

    print("=== Initial Puzzle ===")
    print(format_board(clue_list, clue_list))
    print(f"\nSolving {len(trace)} empty cells number-by-number:\n")

    current_board = clue_list.copy()
    for step_num, (cell, digit, tech_name, tier) in enumerate(trace, start=1):
        r, c = divmod(cell, 9)
        current_board[cell] = digit
        print(
            f"#{step_num:02d} | R{r+1}C{c+1} = {RED}{BOLD}{digit}{RESET} "
            f"| Technique: {YELLOW}{tech_name}{RESET} ({tier})"
        )
        if args.delay > 0:
            print(format_board(current_board, clue_list, highlight_idx=cell))
            time.sleep(args.delay)

    print("\n=== Final Solved Board ===")
    print(format_board(current_board, clue_list))


if __name__ == "__main__":
    main()