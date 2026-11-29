import torch
from src.core.model import RecursiveSudokuTransformer


def main() -> None:
    ckpt = torch.load("checkpoints/best_model.pt", map_location="cpu", weights_only=True)
    cfg = ckpt["config"]["model"]

    model = RecursiveSudokuTransformer(
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        n_layers=cfg["n_layers"],
        steps=cfg["steps"],
        mlp_ratio=cfg["mlp_ratio"],
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    dummy_board = torch.zeros(1, 81, dtype=torch.long)

    # wrap model so ONNX gets one stacked tensor instead of Python lists
    class ExportWrapper(torch.nn.Module):
        def __init__(self, core: RecursiveSudokuTransformer):
            super().__init__()
            self.core = core

        def forward(self, board: torch.Tensor) -> torch.Tensor:
            return torch.stack(self.core(board), dim=1)

    wrapper = ExportWrapper(model)
    torch.onnx.export(
        wrapper,
        dummy_board,
        "checkpoints/sudoku_solver.onnx",
        input_names=["board"],
        output_names=["step_logits"],
        dynamic_axes={"board": {0: "batch"}, "step_logits": {0: "batch"}},
        opset_version=17,
    )
    print("Exported ONNX model to checkpoints/sudoku_solver.onnx")


if __name__ == "__main__":
    main()