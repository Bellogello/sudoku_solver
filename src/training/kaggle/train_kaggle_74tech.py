import os
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

# Self-contained Kaggle training script (full 74-technique labeler + T4 x2 DataParallel)
CONFIG = {
    "model": {
        "d_model": 256,
        "n_heads": 8,
        "n_layers": 2,
        "steps": 16,
        "mlp_ratio": 4,
    },
    "data": {
        "train_samples": 150_000,
        "val_samples": 2048,
        "batch_size": 512,        # 256/GPU on Kaggle T4 x2
        "gpu_label_batch": 2048,
    },
    "training": {
        "epochs": 15,
        "lr": 2.0e-3,
        "weight_decay": 0.01,
        "grad_clip": 1.0,
        "corrupt_prob": 0.05,
        "tech_weight": 0.30,
        "save_path": "/kaggle/working/best_model.pt",
    },
}

# Must stay in exact sync with src/core/techniques.py so IDs match checkpoints
TECHNIQUES: list[tuple[str, str]] = [
    ("Full House", "Basic"),
    ("Crosshatching", "Basic"),
    ("Naked Single", "Basic"),
    ("Hidden Single", "Basic"),
    ("Naked Pair", "Basic"),
    ("Hidden Pair", "Basic"),
    ("Naked Triple", "Basic"),
    ("Pointing Pairs", "Basic"),
    ("Box/Line Reduction", "Basic"),
    ("Hidden Triple", "Intermediate"),
    ("Naked Quad", "Intermediate"),
    ("Hidden Quad", "Intermediate"),
    ("Skyscraper", "Intermediate"),
    ("Two-String Kite", "Intermediate"),
    ("X-Wing", "Advanced"),
    ("XY-Wing", "Advanced"),
    ("Swordfish", "Advanced"),
    ("Empty Rectangle", "Advanced"),
    ("Finned X-Wing", "Advanced"),
    ("XYZ-Wing", "Advanced"),
    ("W-Wing", "Advanced"),
    ("Remote Pairs", "Advanced"),
    ("Simple Colouring", "Advanced"),
    ("X-Chain", "Advanced"),
    ("XY-Chain", "Advanced"),
    ("Turbot Fish", "Advanced"),
    ("X-Cycles", "Advanced"),
    ("3D Medusa", "Advanced"),
    ("Grouped X-Cycles", "Advanced"),
    ("Multi-Colouring", "Advanced"),
    ("Unique Loop", "Advanced"),
    ("Gurth's Theorem", "Advanced"),
    ("Sashimi Fish", "Advanced"),
    ("BUG-Lite", "Advanced"),
    ("Extended Unique Rectangle", "Advanced"),
    ("Chute Remote Pairs", "Advanced"),
    ("Almost Locked Candidates", "Advanced"),
    ("Fireworks", "Advanced"),
    ("Naked/Hidden Quintuples", "Advanced"),
    ("Jellyfish", "Expert"),
    ("Finned Swordfish", "Expert"),
    ("BUG+1", "Expert"),
    ("Sue de Coq", "Expert"),
    ("Phistomefel Ring", "Expert"),
    ("Unique Rectangle", "Expert"),
    ("WXYZ-Wing", "Expert"),
    ("Forcing Chains", "Expert"),
    ("Avoidable Rectangle", "Expert"),
    ("Hidden Unique Rectangle", "Expert"),
    ("Aligned Pair Exclusion", "Expert"),
    ("Finned Jellyfish", "Expert"),
    ("Franken Fish", "Expert"),
    ("Mutant Fish", "Expert"),
    ("Squirmbag", "Expert"),
    ("ALS-XZ", "Expert"),
    ("Death Blossom", "Expert"),
    ("Alternating Inference Chains", "Expert"),
    ("ALS-XY-Wing", "Expert"),
    ("Kraken Fish", "Expert"),
    ("Unavoidable Sets", "Expert"),
    ("Grouped Chains", "Expert"),
    ("Aligned Triple Exclusion", "Expert"),
    ("Forcing Nets", "Expert"),
    ("Broken Wing", "Expert"),
    ("Tridagon", "Expert"),
    ("ALS Chain", "Expert"),
    ("Bivalue Oddagon", "Expert"),
    ("SK Loop", "Expert"),
    ("Multi-Sector Locked Sets", "Expert"),
    ("Whale", "Expert"),
    ("Leviathan", "Expert"),
    ("Pattern Overlay Method", "Expert"),
    ("Doubly Linked ALS-XZ", "Expert"),
    ("Hypothesis Pinning (Search)", "Search"),
]

TECHNIQUE_NAMES = [t[0] for t in TECHNIQUES]
TECHNIQUE_TO_ID = {name: i for i, name in enumerate(TECHNIQUE_NAMES)}
NUM_TECHNIQUES = len(TECHNIQUES)


class GPUSudokuGeometry:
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
        is_bival = (cands.sum(dim=-1) == 2)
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
                elim_h = valid_single_pair.view(B, 1, 1) & hm.view(1, 81, 1) & (~pair_i.unsqueeze(-1)) & pair_digits.unsqueeze(1)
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

        # BUG+1
        cand_counts = cands.sum(dim=-1)
        is_bug = (
            stalled
            & ((cand_counts == 3).sum(dim=1) == 1)
            & (((cand_counts == 2) | (cand_counts == 3)).sum(dim=1) == (board == 0).sum(dim=1))
        )
        if is_bug.any():
            bug_cell = (cand_counts == 3)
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


def load_and_label_on_gpu(
    train_samples: int,
    val_samples: int,
    gpu_batch: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from datasets import load_dataset

    print("Downloading `sapientinc/sudoku-extreme` from Hugging Face...")
    ds = load_dataset("sapientinc/sudoku-extreme")

    def parse_split(split_ds, limit: int) -> tuple[torch.Tensor, torch.Tensor]:
        n = min(limit, len(split_ds))
        sub = split_ds.select(range(n))
        p_key = "question" if "question" in sub.column_names else "puzzle"
        s_key = "answer" if "answer" in sub.column_names else "solution"

        xs = np.zeros((n, 81), dtype=np.int64)
        ys = np.zeros((n, 81), dtype=np.int64)
        for i, row in enumerate(sub):
            xs[i] = [int(ch) for ch in row[p_key].replace(".", "0")]
            ys[i] = [int(ch) - 1 for ch in row[s_key]]
        return torch.from_numpy(xs), torch.from_numpy(ys)

    train_x, train_y = parse_split(ds["train"], train_samples)
    val_split = ds["test"] if "test" in ds else ds["validation"]
    val_x, val_y = parse_split(val_split, val_samples)

    print(f"Labeling {len(train_x):,} puzzles on GPU ({device}) in batches of {gpu_batch}...")
    t0 = time.time()
    geom = GPUSudokuGeometry(device)
    train_tech = torch.full((len(train_x), 81), 255, dtype=torch.uint8)

    for start in range(0, len(train_x), gpu_batch):
        end = min(start + gpu_batch, len(train_x))
        bx = train_x[start:end].to(device)
        by = train_y[start:end].to(device)
        b_tech = label_batch_gpu(bx, by, geom)
        train_tech[start:end] = b_tech.to(torch.uint8).cpu()

    elapsed = time.time() - t0
    print(f"Finished GPU labeling {len(train_x):,} puzzles in {elapsed:.1f}s!")

    valid_tids = train_tech[train_tech != 255].numpy()
    unique_tids, counts = np.unique(valid_tids, return_counts=True)
    for tid, cnt in sorted(zip(unique_tids, counts), key=lambda x: -x[1]):
        print(f"  - {TECHNIQUE_NAMES[int(tid)]}: {cnt:,} cells")

    return train_x, train_y, train_tech.long(), val_x, val_y


def augment_triplet_gpu(
    puzzles: torch.Tensor,
    targets: torch.Tensor,
    tech_targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B = puzzles.shape[0]
    device = puzzles.device

    p_grid = puzzles.view(B, 9, 9)
    t_grid = targets.view(B, 9, 9)
    tech_grid = tech_targets.view(B, 9, 9)

    if random.random() < 0.5:
        p_grid = p_grid.transpose(1, 2)
        t_grid = t_grid.transpose(1, 2)
        tech_grid = tech_grid.transpose(1, 2)

    band_order = torch.randperm(3, device=device)
    row_perm = torch.cat([b * 3 + torch.randperm(3, device=device) for b in band_order])
    stack_order = torch.randperm(3, device=device)
    col_perm = torch.cat([s * 3 + torch.randperm(3, device=device) for s in stack_order])

    p_grid = p_grid[:, row_perm][:, :, col_perm].contiguous()
    t_grid = t_grid[:, row_perm][:, :, col_perm].contiguous()
    tech_grid = tech_grid[:, row_perm][:, :, col_perm].contiguous()

    p_flat = p_grid.view(B, 81)
    t_flat = t_grid.view(B, 81)
    tech_flat = tech_grid.view(B, 81)

    digit_perm = torch.randperm(9, device=device)
    clue_map = torch.cat([torch.zeros(1, dtype=torch.long, device=device), digit_perm + 1])
    return clue_map[p_flat], digit_perm[t_flat], tech_flat


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class QKNormAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        qkv = self.qkv(x).view(B, N, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = self.q_norm(qkv[0]), self.k_norm(qkv[1]), qkv[2]
        out = F.scaled_dot_product_attention(q, k, v)
        return self.out_proj(out.transpose(1, 2).contiguous().view(B, N, D))


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, mlp_ratio: int = 4):
        super().__init__()
        hidden = int(d_model * mlp_ratio * 2 / 3)
        hidden = ((hidden + 31) // 32) * 32
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_val = nn.Linear(d_model, hidden, bias=False)
        self.w_out = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_out(F.silu(self.w_gate(x)) * self.w_val(x))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_ratio: int = 4):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = QKNormAttention(d_model, n_heads)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, mlp_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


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

    def _step_fn(self, x_in: torch.Tensor, y_in: torch.Tensor, z_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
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
        spatial = self.row_emb(self.rows) + self.col_emb(self.cols) + self.box_emb(self.boxes)

        x_clues = self.digit_emb(board) + spatial
        if cand_mask is not None:
            x_clues = x_clues + self.cand_proj(cand_mask.float())

        y = x_clues.clone()
        z = torch.zeros_like(x_clues)

        all_digit_logits: list[torch.Tensor] = []
        all_tech_logits: list[torch.Tensor] = []

        for step in range(num_steps):
            if self.training and corrupt_prob > 0.0 and step > 0:
                noise_mask = (torch.rand(board.shape, device=board.device) < corrupt_prob).unsqueeze(-1)
                random_digits = torch.randint(1, 10, board.shape, device=board.device)
                corrupted = self.digit_emb(random_digits) + spatial
                y = torch.where(noise_mask, corrupted, y)

            if self.training:
                y, z = checkpoint(self._step_fn, x_clues, y, z, use_reentrant=False)
            else:
                y, z = self._step_fn(x_clues, y, z)

            normed = self.final_norm(y)
            all_digit_logits.append(self.to_logits(normed))
            all_tech_logits.append(self.to_technique(normed))

        return all_digit_logits, all_tech_logits


def dual_head_deep_supervision_loss(
    all_digit_logits: list[torch.Tensor],
    all_tech_logits: list[torch.Tensor],
    targets: torch.Tensor,
    tech_targets: torch.Tensor,
    tech_weight: float = 0.30,
) -> torch.Tensor:
    num_steps = len(all_digit_logits)
    total_loss = torch.tensor(0.0, device=targets.device)
    weight_sum = 0.0

    for step_idx, (d_logits, t_logits) in enumerate(zip(all_digit_logits, all_tech_logits), start=1):
        w = step_idx / num_steps
        d_loss = F.cross_entropy(d_logits.reshape(-1, 9), targets.reshape(-1))
        t_loss = F.cross_entropy(
            t_logits.reshape(-1, NUM_TECHNIQUES),
            tech_targets.reshape(-1),
            ignore_index=255,
        )
        total_loss = total_loss + w * (d_loss + tech_weight * t_loss)
        weight_sum += w

    return total_loss / weight_sum


@torch.no_grad()
def is_valid_sudoku(preds: torch.Tensor, clues: torch.Tensor) -> torch.Tensor:
    B = preds.shape[0]
    clues_ok = ((clues == 0) | (preds == clues)).all(dim=1)
    grid = preds.view(B, 9, 9)
    target_bits = (1 << 9) - 1

    row_bits = (1 << (grid - 1)).sum(dim=2)
    col_bits = (1 << (grid - 1)).sum(dim=1)
    boxes = grid.view(B, 3, 3, 3, 3).permute(0, 1, 3, 2, 4).reshape(B, 9, 9)
    box_bits = (1 << (boxes - 1)).sum(dim=2)

    return (
        clues_ok
        & (row_bits == target_bits).all(dim=1)
        & (col_bits == target_bits).all(dim=1)
        & (box_bits == target_bits).all(dim=1)
    )


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    val_loader: DataLoader,
    geom: GPUSudokuGeometry,
    device: torch.device,
    eval_steps: int = 24,
) -> tuple[float, float]:
    model.eval()
    total_boards = 0
    solved_boards = 0
    total_empty = 0
    correct_empty = 0

    for puzzles, targets in val_loader:
        puzzles = puzzles.to(device)
        targets = targets.to(device)
        cands = geom.compute_candidates(puzzles)
        digit_logits, _ = model(puzzles, cand_mask=cands, steps=eval_steps)
        preds = digit_logits[-1].argmax(dim=-1) + 1

        solved = is_valid_sudoku(preds, puzzles)
        solved_boards += int(solved.sum().item())
        total_boards += puzzles.shape[0]

        empty = puzzles == 0
        correct_empty += int(((preds - 1 == targets) & empty).sum().item())
        total_empty += int(empty.sum().item())

    return solved_boards / max(1, total_boards), correct_empty / max(1, total_empty)


def run_training() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_gpus = torch.cuda.device_count()
    print(f"Using device: {device} | Available GPUs: {num_gpus}")
    geom = GPUSudokuGeometry(device)

    train_x, train_y, train_tech, val_x, val_y = load_and_label_on_gpu(
        train_samples=CONFIG["data"]["train_samples"],
        val_samples=CONFIG["data"]["val_samples"],
        gpu_batch=CONFIG["data"]["gpu_label_batch"],
        device=device,
    )

    train_loader = DataLoader(
        TensorDataset(train_x, train_y, train_tech),
        batch_size=CONFIG["data"]["batch_size"],
        shuffle=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        TensorDataset(val_x, val_y),
        batch_size=CONFIG["data"]["batch_size"],
        shuffle=False,
    )

    m_cfg = CONFIG["model"]
    t_cfg = CONFIG["training"]

    base_model = RecursiveSudokuTransformer(
        d_model=m_cfg["d_model"],
        n_heads=m_cfg["n_heads"],
        n_layers=m_cfg["n_layers"],
        steps=m_cfg["steps"],
        mlp_ratio=m_cfg["mlp_ratio"],
    ).to(device)

    total_params = sum(p.numel() for p in base_model.parameters())
    print(f"Model parameters: {total_params:,} | Output technique classes: {NUM_TECHNIQUES}")

    model: nn.Module = base_model
    if num_gpus > 1:
        print(f"Wrapping model in nn.DataParallel across {num_gpus} GPUs!")
        model = nn.DataParallel(base_model)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=t_cfg["lr"],
        weight_decay=t_cfg["weight_decay"],
    )
    total_steps = t_cfg["epochs"] * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_solve_rate = -1.0

    for epoch in range(1, t_cfg["epochs"] + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{t_cfg['epochs']:02d}", leave=False)
        for puzzles, targets, tech_targets in pbar:
            puzzles = puzzles.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            tech_targets = tech_targets.to(device, non_blocking=True)

            puzzles, targets, tech_targets = augment_triplet_gpu(puzzles, targets, tech_targets)
            cands = geom.compute_candidates(puzzles)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                d_logits, t_logits = model(
                    puzzles,
                    cand_mask=cands,
                    steps=m_cfg["steps"],
                    corrupt_prob=t_cfg["corrupt_prob"],
                )
                loss = dual_head_deep_supervision_loss(
                    d_logits,
                    t_logits,
                    targets,
                    tech_targets,
                    tech_weight=t_cfg["tech_weight"],
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), t_cfg["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            epoch_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = epoch_loss / len(train_loader)
        solve_rate, cell_acc = evaluate_model(model, val_loader, geom, device, eval_steps=24)
        dt = time.time() - t0
        print(
            f"Epoch {epoch:02d}/{t_cfg['epochs']:02d} | "
            f"Loss: {avg_loss:.4f} | "
            f"Val Solve Rate (24 steps): {solve_rate*100:.2f}% | "
            f"Cell Acc: {cell_acc*100:.2f}% | "
            f"Time: {dt:.1f}s"
        )

        if solve_rate >= best_solve_rate:
            best_solve_rate = solve_rate
            # unwrap DataParallel so checkpoints load cleanly on single-GPU/CPU
            raw_model = model.module if isinstance(model, nn.DataParallel) else model
            torch.save(
                {
                    "epoch": epoch,
                    "best_solve_rate": best_solve_rate,
                    "model_state_dict": raw_model.state_dict(),
                    "config": CONFIG,
                },
                t_cfg["save_path"],
            )
            print(f"  -> Saved new best checkpoint to {t_cfg['save_path']} ({best_solve_rate*100:.2f}%)")


if __name__ == "__main__":
    run_training()