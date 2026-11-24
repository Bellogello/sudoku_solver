import torch
import torch.nn.functional as F
from src.techniques import TECHNIQUE_TO_ID

_IDX = torch.arange(81)
_R, _C = _IDX // 9, _IDX % 9
_B = (_R // 3) * 3 + (_C // 3)

# [27, 81] binary incidence matrix for all 9 rows, 9 cols, 9 boxes
_HOUSES = torch.zeros(27, 81, dtype=torch.float32)
for i in range(9):
    _HOUSES[i, _R == i] = 1.0
    _HOUSES[9 + i, _C == i] = 1.0
    _HOUSES[18 + i, _B == i] = 1.0


@torch.no_grad()
def infer_technique_targets_gpu(
    boards: torch.Tensor,
    cands: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """
    Fast vectorized technique target generator [B, 81] for supervising the
    technique attribution head without CPU bottlenecks.
    """
    B = boards.shape[0]
    device = boards.device
    houses = _HOUSES.to(device)  # [27, 81]

    # Default label for harder multi-step cells: X-Wing / Chain tier
    tech_targets = torch.full(
        (B, 81), TECHNIQUE_TO_ID["XY-Wing"], dtype=torch.long, device=device
    )

    # Gather true digit candidate count across houses: [B, 27, 9]
    house_cand_counts = torch.einsum("hi,bid->bhd", houses, cands)

    # Box hidden single (Crosshatching): box (18..26) has count == 1 for true digit
    box_counts = house_cand_counts[:, 18:27, :]  # [B, 9, 9]
    box_idx = _B.to(device).unsqueeze(0).expand(B, 81)
    cell_box_count = torch.gather(
        box_counts, 1, box_idx.unsqueeze(-1).expand(B, 81, 9)
    )
    true_box_count = torch.gather(cell_box_count, 2, targets.unsqueeze(-1)).squeeze(-1)

    # Row/Col hidden single: row or col (0..17) has count == 1 for true digit
    line_counts = house_cand_counts[:, :18, :]  # [B, 18, 9]
    row_idx = _R.to(device).unsqueeze(0).expand(B, 81)
    col_idx = (_C + 9).to(device).unsqueeze(0).expand(B, 81)
    true_row_count = torch.gather(
        torch.gather(line_counts, 1, row_idx.unsqueeze(-1).expand(B, 81, 9)),
        2,
        targets.unsqueeze(-1),
    ).squeeze(-1)
    true_col_count = torch.gather(
        torch.gather(line_counts, 1, col_idx.unsqueeze(-1).expand(B, 81, 9)),
        2,
        targets.unsqueeze(-1),
    ).squeeze(-1)

    # Naked Single: cell has only 1 candidate left
    cand_per_cell = cands.sum(dim=-1)  # [B, 81]

    # Assign from hardest -> easiest so easiest matching rule wins
    is_hidden_line = (true_row_count == 1) | (true_col_count == 1)
    tech_targets = torch.where(
        is_hidden_line,
        torch.tensor(TECHNIQUE_TO_ID["Hidden Single"], device=device),
        tech_targets,
    )
    tech_targets = torch.where(
        true_box_count == 1,
        torch.tensor(TECHNIQUE_TO_ID["Crosshatching"], device=device),
        tech_targets,
    )
    tech_targets = torch.where(
        cand_per_cell == 1,
        torch.tensor(TECHNIQUE_TO_ID["Naked Single"], device=device),
        tech_targets,
    )

    # Ignore already-given clues in loss (-100)
    tech_targets = torch.where(boards > 0, torch.tensor(-100, device=device), tech_targets)
    return tech_targets


def deep_supervision_loss(
    all_digit_logits: list[torch.Tensor],
    all_tech_logits: list[torch.Tensor],
    targets: torch.Tensor,
    tech_targets: torch.Tensor,
    tech_weight: float = 0.25,
) -> torch.Tensor:
    """
    Step-weighted Deep Supervision for both digit prediction and technique attribution.
    """
    num_steps = len(all_digit_logits)
    flat_targets = targets.view(-1)
    flat_tech = tech_targets.view(-1)

    total_loss = 0.0
    weight_sum = 0.0

    for step_idx, (d_logits, t_logits) in enumerate(
        zip(all_digit_logits, all_tech_logits), start=1
    ):
        w = step_idx / num_steps
        d_loss = F.cross_entropy(d_logits.view(-1, 9), flat_targets)
        t_loss = F.cross_entropy(
            t_logits.view(-1, t_logits.shape[-1]), flat_tech, ignore_index=-100
        )
        total_loss = total_loss + w * (d_loss + tech_weight * t_loss)
        weight_sum += w

    return total_loss / weight_sum