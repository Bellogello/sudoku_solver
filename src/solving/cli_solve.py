import argparse
import time
from src.solving.solver import SudokuAISolver

FAMOUS_PUZZLES = {
    "escargot": "100007090030020008009600500005300900010080002600004000300000010040000007007000300",
    "17clue":   "000000010400000000020000000000050407008000300001090000300400200050100000000806000",
    "hard":     "000260701680070090190004500820100040004602900050003028009300074040050036703018000",
    "everest":  "800000000003600000070090200050007000000045700000100030001000068008500010090000400",
}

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


def main() -> None:
    parser = argparse.ArgumentParser(description="CLI Sudoku solver with technique attribution")
    parser.add_argument("--puzzle", type=str, default="everest")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model3.pt")
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--delay", type=float, default=0.05)
    args = parser.parse_args()

    # accept either a preset name from FAMOUS_PUZZLES or a raw 81-char string
    raw_str = FAMOUS_PUZZLES.get(args.puzzle.lower()) or args.puzzle
    cleaned = raw_str.strip().replace(".", "0").replace(" ", "").replace("\n", "")
    clues = [int(ch) for ch in cleaned]

    solver = SudokuAISolver(checkpoint_path=args.checkpoint)
    result = solver.solve(clues, steps=args.steps, explain=True)

    print("=== Initial Puzzle ===")
    print(format_board(clues, clues))
    print(f"\nSolving {len(result.trace)} empty cells number-by-number:\n")

    current_board = clues.copy()
    for step_num, step in enumerate(result.trace, start=1):
        r, c = divmod(step.cell, 9)
        current_board[step.cell] = step.digit
        print(
            f"#{step_num:02d} | R{r+1}C{c+1} = {RED}{BOLD}{step.digit}{RESET} "
            f"| Technique: {YELLOW}{step.technique_name}{RESET} ({step.tier})"
        )
        if args.delay > 0:
            print(format_board(current_board, clues, highlight_idx=step.cell))
            time.sleep(args.delay)

    print("\n=== Final Solved Board ===")
    print(format_board(current_board, clues))

    summary = result.technique_summary()
    print(f"\n=== Techniques Used ({len(summary)} unique across {len(result.trace)} placements) ===")
    for tech_name, tier, count in summary:
        print(f"  - {YELLOW}{tech_name}{RESET} ({tier}): {count}x")


if __name__ == "__main__":
    main()