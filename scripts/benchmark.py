import time
import torch
from torch.utils.data import DataLoader

from src.core.model import RecursiveSudokuTransformer
from src.training.dataset import SudokuExtremeDataset
from src.core.evaluate import evaluate_model, is_valid_sudoku
from src.core.search import solve_with_hypothesis_pinning


def main() -> None:
    # Evaluate recursion depth scaling and hypothesis-pinning search on the test split
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load("checkpoints/best_model.pt", map_location=device, weights_only=True)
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

    test_ds = SudokuExtremeDataset(split="test", max_samples=5000, augment=False)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

    print(f"Loaded checkpoint from Epoch {ckpt['epoch']} on {device}\n")
    print("=== 1. Test-Time Recursion Depth Scaling ===")
    for steps in [4, 8, 16, 32, 48]:
        t0 = time.perf_counter()
        metrics = evaluate_model(model, test_loader, device, steps=steps)
        dt = time.perf_counter() - t0
        print(
            f"Steps = {steps:2d} | Whole-Board Solve: {metrics['solve_rate']:6.2f}% | "
            f"Cell Acc: {metrics['cell_acc']:6.2f}% | Time: {dt:.2f}s"
        )

    print("\n=== 2. Hypothesis-Pinning Search (32 steps + branching) ===")
    solved = 0
    total = 0
    t0 = time.perf_counter()
    for puzzles, _ in test_loader:
        puzzles = puzzles.to(device)
        preds = solve_with_hypothesis_pinning(model, puzzles, steps=32, max_depth=4, beam_width=8)
        solved += is_valid_sudoku(preds, clues=puzzles).sum().item()
        total += puzzles.shape[0]
    dt = time.perf_counter() - t0
    print(f"Search Solve Rate: {(solved / total) * 100:.2f}% ({solved}/{total}) in {dt:.2f}s")


if __name__ == "__main__":
    main()