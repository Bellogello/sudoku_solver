import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from src.core.layers import TransformerBlock, RMSNorm
from src.core.techniques import NUM_TECHNIQUES


class RecursiveSudokuTransformer(nn.Module):
    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 2,
        steps: int = 16,
        mlp_ratio: int = 4,
    ):
        super().__init__()
        self.d_model = d_model
        self.steps = steps

        self.digit_emb = nn.Embedding(10, d_model)
        self.cand_proj = nn.Linear(9, d_model, bias=False)
        self.row_emb = nn.Embedding(9, d_model)
        self.col_emb = nn.Embedding(9, d_model)
        self.box_emb = nn.Embedding(9, d_model)

        idx = torch.arange(81)
        rows = idx // 9
        cols = idx % 9
        boxes = (rows // 3) * 3 + (cols // 3)

        # fixed grid coordinate tables, no need to store in checkpoints
        self.register_buffer("rows", rows.unsqueeze(0), persistent=False)
        self.register_buffer("cols", cols.unsqueeze(0), persistent=False)
        self.register_buffer("boxes", boxes.unsqueeze(0), persistent=False)

        self.reasoning_core = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, mlp_ratio) for _ in range(n_layers)]
        )
        self.state_norm = RMSNorm(d_model)
        self.final_norm = RMSNorm(d_model)

        self.to_logits = nn.Linear(d_model, 9, bias=False)
        self.to_technique = nn.Linear(d_model, NUM_TECHNIQUES, bias=False)

    def _step_fn(
        self,
        x_in: torch.Tensor,
        y_in: torch.Tensor,
        z_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = x_in + y_in + z_in
        for block in self.reasoning_core:
            h = block(h)
        z_out = h
        y_out = self.state_norm(y_in + z_out)
        return y_out, z_out

    def forward(
        self,
        board: torch.Tensor,
        cand_mask: torch.Tensor | None = None,
        steps: int | None = None,
        corrupt_prob: float = 0.0,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        num_steps = steps if steps is not None else self.steps
        spatial = (
            self.row_emb(self.rows)
            + self.col_emb(self.cols)
            + self.box_emb(self.boxes)
        )

        x_clues = self.digit_emb(board) + spatial
        if cand_mask is not None:
            x_clues = x_clues + self.cand_proj(cand_mask.float())

        # y = current board belief, z = scratchpad carried between steps
        y = x_clues.clone()
        z = torch.zeros_like(x_clues)

        all_digit_logits: list[torch.Tensor] = []
        all_tech_logits: list[torch.Tensor] = []

        for step in range(num_steps):
            # randomly corrupt a few cells mid-loop so the model learns to recover
            if self.training and corrupt_prob > 0.0 and step > 0:
                noise_mask = (
                    torch.rand(board.shape, device=board.device) < corrupt_prob
                ).unsqueeze(-1)
                random_digits = torch.randint(1, 10, board.shape, device=board.device)
                corrupted = self.digit_emb(random_digits) + spatial
                y = torch.where(noise_mask, corrupted, y)

            # checkpoint each step so deep unrolls don't blow up VRAM
            if self.training:
                y, z = checkpoint(self._step_fn, x_clues, y, z, use_reentrant=False)
            else:
                y, z = self._step_fn(x_clues, y, z)

            normed = self.final_norm(y)
            all_digit_logits.append(self.to_logits(normed))
            all_tech_logits.append(self.to_technique(normed))

        return all_digit_logits, all_tech_logits