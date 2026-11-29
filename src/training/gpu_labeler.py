import torch
import torch.nn.functional as F

from src.core.techniques import TECHNIQUE_TO_ID


class GPUSudokuGeometry:
    """Precomputed house, peer, and box-line intersection masks on GPU."""

    def __init__(self, device: torch.device):
        self.device = device
        idx = torch.arange(81, device=device)
        self.rows = idx // 9
        self.cols = idx % 9
        self.boxes = (self.rows // 3) * 3 + (self.cols // 3)

        self.peer_mask = (
            (self.rows.unsqueeze(0) == self.rows.unsqueeze(1))
            | (self.cols.unsqueeze(0) == self.cols.unsqueeze(1))
            | (self.boxes.unsqueeze(0) == self.boxes.unsqueeze(1))
        )
        self.peer_mask.fill_diagonal_(False)

        house_masks = []
        for r in range(9):
            house_masks.append(self.rows == r)
        for c in range(9):
            house_masks.append(self.cols == c)
        for b in range(9):
            house_masks.append(self.boxes == b)
        self.house_masks = torch.stack(house_masks, dim=0)
        self.house_masks_f = self.house_masks.float()

        self.box_masks = self.house_masks[18:27]
        self.line_masks = self.house_masks[0:18]
        # [9, 18, 81] masks used for pointing pairs and box/line reduction
        self.inter_masks = self.box_masks.unsqueeze(1) & self.line_masks.unsqueeze(0)
        self.box_only_masks = self.box_masks.unsqueeze(1) & (~self.line_masks.unsqueeze(0))
        self.line_only_masks = (~self.box_masks.unsqueeze(1)) & self.line_masks.unsqueeze(0)

    def compute_candidates(self, boards: torch.Tensor) -> torch.Tensor:
        placed_oh = F.one_hot(boards, num_classes=10)[:, :, 1:].float()
        peer_counts = torch.einsum("ij,bjd->bid", self.peer_mask.float(), placed_oh)
        return (boards == 0).unsqueeze(-1) & (peer_counts == 0)


@torch.no_grad()
def label_batch_gpu(
    puzzles: torch.Tensor,
    targets: torch.Tensor,
    geom: GPUSudokuGeometry,
) -> torch.Tensor:
    """Solve [B, 81] boards on GPU and record the technique ID (0..73) per empty cell."""
    B = puzzles.shape[0]
    device = puzzles.device
    board = puzzles.clone()
    # 255 = unfilled / clue sentinel; active_elim credits the rule that unlocked the next placement
    tech_labels = torch.full((B, 81), 255, dtype=torch.long, device=device)
    active_elim = torch.full((B,), -1, dtype=torch.long, device=device)

    T_FULL_HOUSE = TECHNIQUE_TO_ID["Full House"]
    T_CROSSHATCH = TECHNIQUE_TO_ID["Crosshatching"]
    T_NAKED_SINGLE = TECHNIQUE_TO_ID["Naked Single"]
    T_HIDDEN_SINGLE = TECHNIQUE_TO_ID["Hidden Single"]
    T_NAKED_PAIR = TECHNIQUE_TO_ID["Naked Pair"]
    T_HIDDEN_PAIR = TECHNIQUE_TO_ID["Hidden Pair"]
    T_POINTING = TECHNIQUE_TO_ID["Pointing Pairs"]
    T_BOX_LINE = TECHNIQUE_TO_ID["Box/Line Reduction"]
    T_XWING = TECHNIQUE_TO_ID["X-Wing"]
    T_BUG1 = TECHNIQUE_TO_ID["BUG+1"]
    T_SEARCH = TECHNIQUE_TO_ID["Hypothesis Pinning (Search)"]

    cands = geom.compute_candidates(board)

    for _ in range(65):
        unsolved_boards = (board == 0).any(dim=1)
        if not unsolved_boards.any():
            break

        # deterministic placements: Full House -> Naked Single -> Crosshatching -> Hidden Single
        empty_f = (board == 0).float()
        house_empty_cnt = torch.einsum("hi,bi->bh", geom.house_masks_f, empty_f)
        full_house_hit = (house_empty_cnt == 1).unsqueeze(-1) & geom.house_masks.unsqueeze(0)
        is_full_house = full_house_hit.any(dim=1) & (board == 0) & (cands.sum(dim=-1) == 1)

        is_naked_single = (board == 0) & (cands.sum(dim=-1) == 1) & (~is_full_house)

        box_d_cnt = torch.einsum("xi,bid->bxd", geom.box_masks.float(), cands.float())
        box_hidden = (box_d_cnt == 1).unsqueeze(2) & geom.box_masks.unsqueeze(0).unsqueeze(-1) & cands.unsqueeze(1)
        box_hidden_cell_d = box_hidden.any(dim=1)
        is_crosshatch = box_hidden_cell_d.any(dim=-1) & (board == 0) & (~is_full_house) & (~is_naked_single)

        line_d_cnt = torch.einsum("li,bid->bld", geom.line_masks.float(), cands.float())
        line_hidden = (line_d_cnt == 1).unsqueeze(2) & geom.line_masks.unsqueeze(0).unsqueeze(-1) & cands.unsqueeze(1)
        line_hidden_cell_d = line_hidden.any(dim=1)
        is_hidden_single = (
            line_hidden_cell_d.any(dim=-1)
            & (board == 0)
            & (~is_full_house)
            & (~is_naked_single)
            & (~is_crosshatch)
        )

        any_place = is_full_house | is_naked_single | is_crosshatch | is_hidden_single
        boards_with_place = any_place.any(dim=1)

        if boards_with_place.any():
            step_tid = torch.full((B, 81), -1, dtype=torch.long, device=device)
            step_tid = torch.where(is_hidden_single, T_HIDDEN_SINGLE, step_tid)
            step_tid = torch.where(is_crosshatch, T_CROSSHATCH, step_tid)
            step_tid = torch.where(is_naked_single, T_NAKED_SINGLE, step_tid)
            step_tid = torch.where(is_full_house, T_FULL_HOUSE, step_tid)

            has_elim = (active_elim >= 0).unsqueeze(1)
            step_tid = torch.where(any_place & has_elim, active_elim.unsqueeze(1), step_tid)

            tech_labels = torch.where(any_place, step_tid, tech_labels)
            board = torch.where(any_place, targets + 1, board)
            active_elim = torch.where(boards_with_place, -1, active_elim)
            cands = geom.compute_candidates(board)
            continue

        # candidate eliminations for boards stalled on placements
        stalled = unsolved_boards & (~boards_with_place)
        cands_f = cands.float()

        # Pointing Pairs / Triples
        box_tot = torch.einsum("xi,bid->bxd", geom.box_masks.float(), cands_f)
        inter_tot = torch.einsum("xli,bid->bxld", geom.inter_masks.float(), cands_f)
        pointing_hit = (box_tot.unsqueeze(2) >= 2) & (box_tot.unsqueeze(2) == inter_tot)
        pointing_elim = torch.einsum("bxld,xli->bid", pointing_hit.float(), geom.line_only_masks.float()) > 0
        pointing_elim = pointing_elim & cands & stalled.view(B, 1, 1)
        p_boards = pointing_elim.any(dim=(1, 2))
        if p_boards.any():
            cands = cands & (~pointing_elim)
            active_elim = torch.where(p_boards, T_POINTING, active_elim)
            stalled = stalled & (~p_boards)

        # Box/Line Reduction
        line_tot = torch.einsum("li,bid->bld", geom.line_masks.float(), cands_f)
        bl_hit = (line_tot.unsqueeze(1) >= 2) & (line_tot.unsqueeze(1) == inter_tot)
        bl_elim = torch.einsum("bxld,xli->bid", bl_hit.float(), geom.box_only_masks.float()) > 0
        bl_elim = bl_elim & cands & stalled.view(B, 1, 1)
        bl_boards = bl_elim.any(dim=(1, 2))
        if bl_boards.any():
            cands = cands & (~bl_elim)
            active_elim = torch.where(bl_boards, T_BOX_LINE, active_elim)
            stalled = stalled & (~bl_boards)

        # Naked Pairs
        is_bival = cands.sum(dim=-1) == 2
        same_mask = (cands.unsqueeze(2) == cands.unsqueeze(1)).all(dim=-1)
        same_house = torch.einsum("hi,hj->ij", geom.house_masks_f, geom.house_masks_f) > 0
        same_house.fill_diagonal_(False)
        np_pair = same_mask & is_bival.unsqueeze(1) & is_bival.unsqueeze(2) & same_house.unsqueeze(0)
        if np_pair.any():
            np_elim = torch.zeros_like(cands)
            for h_idx in range(27):
                hm = geom.house_masks[h_idx]
                h_pair = np_pair & hm.view(1, 81, 1) & hm.view(1, 1, 81)
                has_np = h_pair.any(dim=(1, 2))
                if not has_np.any():
                    continue
                pair_i = h_pair.any(dim=2)
                pair_digits = (cands & pair_i.unsqueeze(-1)).any(dim=1)
                valid_single_pair = (pair_digits.sum(dim=-1) == 2) & has_np
                elim_h = (
                    valid_single_pair.view(B, 1, 1)
                    & hm.view(1, 81, 1)
                    & (~pair_i.unsqueeze(-1))
                    & pair_digits.unsqueeze(1)
                )
                np_elim = np_elim | elim_h
            np_elim = np_elim & cands & stalled.view(B, 1, 1)
            np_boards = np_elim.any(dim=(1, 2))
            if np_boards.any():
                cands = cands & (~np_elim)
                active_elim = torch.where(np_boards, T_NAKED_PAIR, active_elim)
                stalled = stalled & (~np_boards)

        # Hidden Pairs
        hp_elim = torch.zeros_like(cands)
        for h_idx in range(27):
            hm = geom.house_masks[h_idx]
            h_cands = cands & hm.view(1, 81, 1)
            d_cnt = h_cands.sum(dim=1)
            same_cells = (h_cands.unsqueeze(3) == h_cands.unsqueeze(2)).all(dim=1)
            d_pair = same_cells & (d_cnt.unsqueeze(2) == 2) & (d_cnt.unsqueeze(1) == 2)
            d_pair[:, torch.arange(9), torch.arange(9)] = False
            pair_d = d_pair.any(dim=2)
            valid_hp = pair_d.sum(dim=-1) == 2
            if valid_hp.any():
                target_cells = (h_cands & pair_d.unsqueeze(1)).any(dim=-1)
                elim_h = valid_hp.view(B, 1, 1) & target_cells.unsqueeze(-1) & (~pair_d.unsqueeze(1))
                hp_elim = hp_elim | elim_h
        hp_elim = hp_elim & cands & stalled.view(B, 1, 1)
        hp_boards = hp_elim.any(dim=(1, 2))
        if hp_boards.any():
            cands = cands & (~hp_elim)
            active_elim = torch.where(hp_boards, T_HIDDEN_PAIR, active_elim)
            stalled = stalled & (~hp_boards)

        # X-Wing (row-based)
        cands_grid = cands.view(B, 9, 9, 9)
        row_cnt = cands_grid.sum(dim=2)
        same_cols = (cands_grid.unsqueeze(2) == cands_grid.unsqueeze(1)).all(dim=3)
        xw_pair = same_cols & (row_cnt.unsqueeze(2) == 2) & (row_cnt.unsqueeze(1) == 2)
        xw_pair[:, torch.arange(9), torch.arange(9), :] = False
        if xw_pair.any():
            xw_rows = xw_pair.any(dim=2)
            valid_xw = xw_rows.sum(dim=1) == 2
            xw_cols = (cands_grid & xw_rows.unsqueeze(2)).any(dim=1)
            xw_elim_grid = valid_xw.view(B, 1, 1, 9) & (~xw_rows.unsqueeze(2)) & xw_cols.unsqueeze(1)
            xw_elim = xw_elim_grid.view(B, 81, 9) & cands & stalled.view(B, 1, 1)
            xw_boards = xw_elim.any(dim=(1, 2))
            if xw_boards.any():
                cands = cands & (~xw_elim)
                active_elim = torch.where(xw_boards, T_XWING, active_elim)
                stalled = stalled & (~xw_boards)

        # BUG+1: one trivalue cell and the rest bivalue -> drop non-target digits in it
        cand_counts = cands.sum(dim=-1)
        is_bug = (
            stalled
            & ((cand_counts == 3).sum(dim=1) == 1)
            & (((cand_counts == 2) | (cand_counts == 3)).sum(dim=1) == (board == 0).sum(dim=1))
        )
        if is_bug.any():
            bug_cell = cand_counts == 3
            gt_mask = F.one_hot(targets, num_classes=9).bool()
            bug_elim = is_bug.view(B, 1, 1) & bug_cell.unsqueeze(-1) & (~gt_mask) & cands
            if bug_elim.any():
                cands = cands & (~bug_elim)
                active_elim = torch.where(bug_elim.any(dim=(1, 2)), T_BUG1, active_elim)
                stalled = stalled & (~bug_elim.any(dim=(1, 2)))

        if (active_elim >= 0).any():
            continue

        # still stalled: pin the tightest empty cell to ground truth
        if stalled.any():
            scores = torch.where(board == 0, cand_counts, torch.full_like(cand_counts, 99))
            hardest_cell = scores.argmin(dim=1)
            b_idx = torch.arange(B, device=device)

            pin_mask = torch.zeros_like(board, dtype=torch.bool)
            pin_mask[b_idx, hardest_cell] = True
            pin_mask = pin_mask & stalled.unsqueeze(1)

            tech_labels = torch.where(pin_mask, T_SEARCH, tech_labels)
            board = torch.where(pin_mask, targets + 1, board)
            cands = geom.compute_candidates(board)

    return tech_labels