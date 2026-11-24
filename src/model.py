import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from src.layers import TransformerBlock, RMSNorm


class RecursiveSudokuTransformer(nn.Module):
    """
    Weight-tied Recursive Reasoning Transformer for Sudoku.
    Iteratively refines a working board state (y) and a latent scratchpad (z)
    anchored by read-only puzzle clues (x_clues).
    """

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        steps: int = 16,
        mlp_ratio: int = 4,
    ):
        super().__init__()
        self.d_model = d_model
        self.steps = steps

        # 1. Embeddings: 0 = blank cell, 1-9 = digits
        self.digit_emb = nn.Embedding(10, d_model)
        self.row_emb = nn.Embedding(9, d_model)
        self.col_emb = nn.Embedding(9, d_model)
        self.box_emb = nn.Embedding(9, d_model)

        # Precompute fixed spatial indices [1, 81] for the 9x9 grid
        idx = torch.arange(81)
        rows = idx // 9
        cols = idx % 9
        boxes = (rows // 3) * 3 + (cols // 3)

        self.register_buffer("rows", rows.unsqueeze(0), persistent=False)
        self.register_buffer("cols", cols.unsqueeze(0), persistent=False)
        self.register_buffer("boxes", boxes.unsqueeze(0), persistent=False)

        # 2. The shared reasoning core (reused across all recursive steps)
        self.reasoning_core = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, mlp_ratio) for _ in range(n_layers)]
        )
        self.final_norm = RMSNorm(d_model)

        # 3. Output head: predicts logits for digits 1..9 (class indices 0..8)
        self.to_logits = nn.Linear(d_model, 9, bias=False)

    def get_spatial_embeddings(self) -> torch.Tensor:
        """Returns [1, 81, D] spatial geometry encoding (row + col + 3x3 box)."""
        return (
            self.row_emb(self.rows)
            + self.col_emb(self.cols)
            + self.box_emb(self.boxes)
        )

    def _step_fn(
        self,
        x_in: torch.Tensor,
        y_in: torch.Tensor,
        z_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single weight-tied recursive reasoning step."""
        h = x_in + y_in + z_in
        for block in self.reasoning_core:
            h = block(h)
        z_out = h
        y_out = y_in + z_out
        return y_out, z_out

    def forward(
        self,
        board: torch.Tensor,
        steps: int | None = None,
        corrupt_prob: float = 0.0,
    ) -> list[torch.Tensor]:
        """
        Args:
            board: [B, 81] integer tensor with values in {0..9} (0 = empty)
            steps: Override default recursion depth (useful for test-time compute scaling)
            corrupt_prob: Probability of injecting noise into working state y during training

        Returns:
            all_step_logits: List of length `steps`, each tensor of shape [B, 81, 9]
        """
        num_steps = steps if steps is not None else self.steps
        spatial = self.get_spatial_embeddings()  # [1, 81, D]

        # Read-only anchor encoding the original puzzle clues
        x_clues = self.digit_emb(board) + spatial  # [B, 81, D]

        # Initialize working board state (y) and hidden pencil-mark scratchpad (z)
        y = x_clues.clone()
        z = torch.zeros_like(x_clues)

        all_step_logits: list[torch.Tensor] = []

        for step in range(num_steps):
            # During training, occasionally perturb y so the model learns error recovery
            if self.training and corrupt_prob > 0.0 and step > 0:
                noise_mask = (
                    torch.rand(board.shape, device=board.device) < corrupt_prob
                ).unsqueeze(-1)
                random_digits = torch.randint(1, 10, board.shape, device=board.device)
                corrupted_emb = self.digit_emb(random_digits) + spatial
                y = torch.where(noise_mask, corrupted_emb, y)

            # Use activation checkpointing during training to slash VRAM usage
            if self.training:
                y, z = checkpoint(self._step_fn, x_clues, y, z, use_reentrant=False)
            else:
                y, z = self._step_fn(x_clues, y, z)

            # Project current working board to digit logits [B, 81, 9]
            logits = self.to_logits(self.final_norm(y))
            all_step_logits.append(logits)

        return all_step_logits