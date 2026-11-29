import argparse
from collections import Counter
import time
from src.solving.automation import SudokuGridInputter, build_max_score_order
from src.solving.detector import ScreenBoardDetector
from src.solving.solver import SolveStep, SudokuAISolver

YELLOW = "\033[93m"
GREEN = "\033[92m"
CYAN = "\033[96m"
DIM = "\033[2m"
BOLD = "\033[1m"
RESET = "\033[0m"


def format_duration(seconds: float) -> str:
    if seconds < 1.0:
        return f"{seconds * 1000:.1f} ms"
    if seconds < 10.0:
        return f"{seconds:.3f}s"
    return f"{seconds:.2f}s"


def render_step_board(
    board: list[int],
    clues: list[int],
    highlight_idx: int | None = None,
) -> str:
    lines = ["  +---------+---------+---------+"]
    for r in range(9):
        row_cells: list[str] = []
        for c in range(9):
            idx = r * 9 + c
            val = board[idx]
            if val == 0:
                cell_str = f"{DIM} . {RESET}"
            elif idx == highlight_idx:
                cell_str = f"{GREEN}{BOLD}[{val}]{RESET}"
            elif clues[idx] > 0:
                cell_str = f"{BOLD} {val} {RESET}"
            else:
                cell_str = f"{CYAN} {val} {RESET}"
            row_cells.append(cell_str)

        line = (
            "  |"
            + "".join(row_cells[0:3])
            + "|"
            + "".join(row_cells[3:6])
            + "|"
            + "".join(row_cells[6:9])
            + "|"
        )
        lines.append(line)
        if r in (2, 5):
            lines.append("  +---------+---------+---------+")
    lines.append("  +---------+---------+---------+")
    return "\n".join(lines)


def _estimate_pause_button_xy(screen_quad) -> tuple[int, int] | None:
    # Sudoku.com's pause icon sits just above the top-right corner of the grid
    if screen_quad is None:
        return None
    tl, tr, _, bl = screen_quad
    grid_w = float(tr[0] - tl[0])
    grid_h = float(bl[1] - tl[1])
    cell_w = grid_w / 9.0
    cell_h = grid_h / 9.0
    px = int(round(float(tr[0]) - 0.45 * cell_w))
    py = int(round(float(tr[1]) - 0.62 * cell_h))
    return (px, py)


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-detect Sudoku window, solve with AI, and type solution")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/sudoku_rec_v3_74tech.pt")
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--key-delay", type=float, default=0.004, help="Delay (seconds) per cell burst")
    parser.add_argument("--step-delay", type=float, default=0.02, help="Pause (seconds) between live CLI board frames")
    parser.add_argument(
        "--mode",
        choices=["fast", "normal", "score", "hard"],
        default=None,
        help="fast (adjacent sweep), normal (standard logic), score (beam-optimized max score), or hard (rarest moves)",
    )
    parser.add_argument("--compact", action="store_true", help="Print 1-line steps without full 9x9 board per move")
    parser.add_argument("--pause", action="store_true", help="Click Sudoku.com pause button while thinking in CLI")
    parser.add_argument("--dry-run", action="store_true", help="Detect and solve without pressing keys")
    parser.add_argument("--no-click", action="store_true", help="Skip clicking grid center before keystrokes")
    parser.add_argument("--debug-image", type=str, default=None, help="Optional path to save cropped 9x9 grid")
    args = parser.parse_args()

    mode = args.mode
    if mode is None and not args.dry_run:
        print("=== Input Mode ===")
        print("  [1] Fast solve   (adjacent cell-to-cell serpentine sweep)")
        print("  [2] Normal solve (standard easiest-first technique order)")
        print("  [3] Max score    (beam + 2-opt shortest tour + early house closures)")
        print("  [4] Hard / Rare  (prioritize rarest & hardest techniques first)")
        raw_choice = input("Choose mode [1/2/3/4] (default 3): ").strip().lower()
        mode_map = {
            "1": "fast", "fast": "fast", "f": "fast",
            "2": "normal", "normal": "normal", "n": "normal",
            "3": "score", "score": "score", "s": "score",
            "4": "hard", "hard": "hard", "h": "hard",
        }
        mode = mode_map.get(raw_choice, "score")
    elif mode is None:
        mode = "score"

    t_detect_start = time.perf_counter()
    detector = ScreenBoardDetector()
    detected = detector.detect_from_window(debug_path=args.debug_image)
    detect_time = time.perf_counter() - t_detect_start

    inputter = SudokuGridInputter(key_delay=args.key_delay)
    pause_xy = _estimate_pause_button_xy(detected.screen_quad) if (args.pause and not args.dry_run) else None

    if pause_xy is not None:
        inputter.toggle_pause_in_browser(pause_xy)

    print("\n=== Detected Puzzle ===")
    print(render_step_board(detected.clues, detected.clues))
    total_empty = sum(1 for x in detected.clues if x == 0)
    print(f"Detected {81 - total_empty} clues ({total_empty} cells to solve) in {format_duration(detect_time)}.")

    # time inference + trace work separately from terminal printing/sleeps
    solver = SudokuAISolver(checkpoint_path=args.checkpoint)
    t_ai_start = time.perf_counter()
    solved_board, is_valid, step_stream = solver.solve_stream(
        detected.clues,
        steps=args.steps,
        prefer_hard=(mode == "hard"),
    )
    ai_solve_time = time.perf_counter() - t_ai_start

    if not is_valid:
        if pause_xy is not None:
            inputter.toggle_pause_in_browser(pause_xy)
        print("\n=== Predicted Board (Invalid) ===")
        print(render_step_board(solved_board, detected.clues))
        print(f"\n[Error] Solution failed Sudoku validity check after {format_duration(ai_solve_time)}. Aborting!")
        return

    print(f"\n=== Thinking Live ({total_empty} steps | mode={mode}) ===")
    trace: list[SolveStep] = []
    step_num = 0
    while True:
        t_step_compute = time.perf_counter()
        try:
            step, board_snapshot = next(step_stream)
        except StopIteration:
            break
        ai_solve_time += time.perf_counter() - t_step_compute

        step_num += 1
        trace.append(step)
        r, c = divmod(step.cell, 9)
        print(
            f"\nStep {step_num:02d}/{total_empty:02d} — "
            f"R{r+1}C{c+1} = {GREEN}{BOLD}{step.digit}{RESET} | "
            f"{YELLOW}{step.technique_name}{RESET} ({step.tier})",
            flush=True,
        )
        if not args.compact:
            print(render_step_board(board_snapshot, detected.clues, highlight_idx=step.cell), flush=True)
            if args.step_delay > 0:
                time.sleep(args.step_delay)

    tour_time = 0.0
    if mode == "score":
        t_tour_start = time.perf_counter()
        combo_plan = build_max_score_order(detected.clues, solved_board, trace=trace)
        tour_time = time.perf_counter() - t_tour_start
        doubles = sum(1 for _, _, comp, _, _ in combo_plan if comp == 2)
        triples = sum(1 for _, _, comp, _, _ in combo_plan if comp >= 3)
        print(
            f"\n=== Optimal Tour ({format_duration(tour_time)}): "
            f"{triples}x Triple-House, {doubles}x Double-House Completions ==="
        )

    counts = Counter((s.technique_name, s.tier) for s in trace)
    print(f"\n=== Techniques Used ({len(counts)} unique across {len(trace)} placements) ===")
    for (tech_name, tier), count in counts.most_common():
        print(f"  - {YELLOW}{tech_name}{RESET} ({tier}): {count}x")

    if args.dry_run:
        print("\n=== Timing Breakdown ===")
        print(f"  - Screen Detection : {CYAN}{format_duration(detect_time)}{RESET}")
        print(f"  - AI Solve Time    : {GREEN}{format_duration(ai_solve_time)}{RESET}")
        if tour_time > 0:
            print(f"  - Tour Optimizer   : {CYAN}{format_duration(tour_time)}{RESET}")
        return

    if pause_xy is not None:
        inputter.toggle_pause_in_browser(pause_xy)

    center = None if args.no_click else detected.abs_center
    t_type_start = time.perf_counter()

    if mode in {"normal", "hard"}:
        inputter.fill_normal_by_trace(trace, abs_center=center)
    elif mode == "score":
        inputter.fill_max_score(detected.clues, solved_board, trace=trace, abs_center=center)
    else:
        inputter.fill_fast_adjacent(detected.clues, solved_board, abs_center=center)

    type_time = time.perf_counter() - t_type_start
    total_active = ai_solve_time + tour_time + type_time
    cells_per_sec = total_empty / max(type_time, 1e-6)

    print("\n=== Timing Breakdown ===")
    print(f"  - Screen Detection : {CYAN}{format_duration(detect_time)}{RESET}")
    print(f"  - AI Solve Time    : {GREEN}{BOLD}{format_duration(ai_solve_time)}{RESET}")
    if tour_time > 0:
        print(f"  - Tour Optimizer   : {CYAN}{format_duration(tour_time)}{RESET}")
    print(
        f"  - Input Typing     : {GREEN}{BOLD}{format_duration(type_time)}{RESET} "
        f"({total_empty} cells @ {cells_per_sec:.1f} cells/s | {inputter.backend})"
    )
    print(f"  - Total Solve+Type : {BOLD}{format_duration(total_active)}{RESET}")


if __name__ == "__main__":
    main()
