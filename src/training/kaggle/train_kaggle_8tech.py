import os
import csv
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.checkpoint import checkpoint
from huggingface_hub import hf_hub_download
from tqdm.auto import tqdm

# Self-contained Kaggle script (8-technique baseline)
CONFIG = {
    "model": {
        "d_model": 256,
        "n_heads": 8,
        "n_layers": 2,
        "steps": 16,          # train at 16 steps; can unroll to 24-32 at eval
        "mlp_ratio": 4,
    },
    "data": {
        "train_samples": 250_000,  # augmented with fresh random symmetries every epoch
        "val_samples": 2048,
        "batch_size": 256,
    },
    "training": {
        "epochs": 20,
        "lr": 1.5e-3,
        "weight_decay": 0.01,
        "grad_clip": 1.0,
        "corrupt_prob": 0.05,
        "tech_weight": 0.25,
        "save_path": "/kaggle/working/best_model.pt",
    },
}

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

TECHNIQUE_TO_ID = {name: i for i, (name, _) in enumerate(TECHNIQUES)}
NUM_TECHNIQUES = len(TECHNIQUES)

_IDX = torch.arange(81)
_R, _C = _IDX // 9, _IDX % 9
_B = (_R // 3) * 3 + (_C // 3)

_PEER_MASK = (
    (_R.unsqueeze(1) == _R.unsqueeze(0))
    | (_C.unsqueeze(1) == _C.unsqueeze(0))
    | (_B.unsqueeze(1) == _B.unsqueeze(0))
) & (~torch.eye(81, dtype=torch.bool))

_HOUSE_INDICES = torch.stack(
    [_IDX[_R == i] for i in range(9)]
    + [_IDX[_C == i] for i in range(9)]
    + [_IDX[_B == i] for i in range(9)],
    dim=0,
)

_HOUSES_BIN = torch.zeros(27, 81, dtype=torch.float32)
for i in range(9):
    _HOUSES_BIN[i, _R == i] = 1.0
    _HOUSES_BIN[9 + i, _C == i] = 1.0
    _HOUSES_BIN[18 + i, _B == i] = 1.0


def _parse_board_strings(board_strs: list[str]) -> np.ndarray:
    raw = "".join(board_strs).replace(".", "0").encode("ascii")
    arr = np.frombuffer(raw, dtype=np.uint8) - ord("0")
    return arr.reshape(len(board_strs), 81).astype(np.int64)


class SudokuExtremeDataset(Dataset):
    def __init__(self, split: str = "train", max_samples: int | None = None):
        filename = "train.csv" if split == "train" else "test.csv"
        csv_path = hf_hub_download(
            repo_id="sapientinc/sudoku-extreme",
            filename=filename,
            repo_type="dataset",
        )
        questions, answers = [], []
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            cols = reader.fieldnames or []
            q_col = "question" if "question" in cols else ("quizzes" if "quizzes" in cols else cols[0])
            a_col = "answer" if "answer" in cols else ("solutions" if "solutions" in cols else cols[1])
            for i, row in enumerate(reader):
                if max_samples is not None and i >= max_samples:
                    break
                questions.append(row[q_col].strip())
                answers.append(row[a_col].strip())

        self.puzzles = torch.from_numpy(_parse_board_strings(questions)).long()
        self.solutions = torch.from_numpy(_parse_board_strings(answers) - 1).long()

    def __len__(self) -> int:
        return self.puzzles.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.puzzles[idx], self.solutions[idx]


@torch.no_grad()
def augment_batch_gpu(puzzles: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    B = puzzles.shape[0]
    device = puzzles.device
    p_grid = puzzles.view(B, 9, 9)
    s_grid = (targets + 1).view(B, 9, 9)

    if torch.rand(1, device=device).item() < 0.5:
        p_grid = p_grid.transpose(1, 2)
        s_grid = s_grid.transpose(1, 2)

    def _band_perm() -> torch.Tensor:
        bands = torch.randperm(3, device=device)
        inners = torch.stack([torch.randperm(3, device=device) for _ in range(3)])
        return (bands.unsqueeze(1) * 3 + inners).reshape(9)

    row_perm, col_perm = _band_perm(), _band_perm()
    p_grid = p_grid[:, row_perm][:, :, col_perm]
    s_grid = s_grid[:, row_perm][:, :, col_perm]

    digit_perm = torch.rand(B, 9, device=device).argsort(dim=-1) + 1
    digit_map = torch.cat([torch.zeros(B, 1, dtype=torch.long, device=device), digit_perm], dim=1)

    p_aug = torch.gather(digit_map, 1, p_grid.reshape(B, 81))
    s_aug = torch.gather(digit_map, 1, s_grid.reshape(B, 81)) - 1
    return p_aug, s_aug


@torch.no_grad()
def compute_candidates_gpu(boards: torch.Tensor) -> torch.Tensor:
    B = boards.shape[0]
    device = boards.device
    peer_mask = _PEER_MASK.to(device)

    placed = torch.zeros(B, 81, 9, device=device, dtype=torch.float32)
    has_digit = boards > 0
    digit_idx = (boards - 1).clamp(0, 8)
    placed.scatter_(-1, digit_idx.unsqueeze(-1), has_digit.float().unsqueeze(-1))

    blocked = torch.einsum("ij,bjd->bid", peer_mask.float(), placed) > 0
    return ((~blocked) & (~has_digit.unsqueeze(-1))).float()


@torch.no_grad()
def infer_technique_targets_gpu(boards: torch.Tensor, cands: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    B = boards.shape[0]
    device = boards.device
    houses = _HOUSES_BIN.to(device)

    tech_targets = torch.full((B, 81), TECHNIQUE_TO_ID["XY-Wing"], dtype=torch.long, device=device)
    house_cand_counts = torch.einsum("hi,bid->bhd", houses, cands)

    box_counts = house_cand_counts[:, 18:27, :]fv
    box_idx = _B.to(device).unsqueeze(0).expand(B, 81)
    true_box_count = torch.gather(
        torch.gather(box_counts, 1, box_idx.unsqueeze(-1).expand(B, 81, 9)),
        2,
        targets.unsqueeze(-1),
    ).squeeze(-1)

    line_counts = house_cand_counts[:, :18, :]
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

    cand_per_cell = cands.sum(dim=-1)
    tech_targets = torch.where(
        (true_row_count == 1) | (true_col_count == 1),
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
    return torch.where(boards > 0, torch.tensor(-100, device=device), tech_targets)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return norm * self.weight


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
        steps: int = 24,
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

        self.register_buffer("rows", _R.unsqueeze(0), persistent=False)
        self.register_buffer("cols", _C.unsqueeze(0), persistent=False)
        self.register_buffer("boxes", _B.unsqueeze(0), persistent=False)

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

        all_digit_logits, all_tech_logits = [], []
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


def deep_supervision_loss(
    all_digit_logits: list[torch.Tensor],
    all_tech_logits: list[torch.Tensor],
    targets: torch.Tensor,
    tech_targets: torch.Tensor,
    tech_weight: float = 0.25,
) -> torch.Tensor:
    num_steps = len(all_digit_logits)
    flat_targets = targets.view(-1)
    flat_tech = tech_targets.view(-1)
    total_loss, weight_sum = 0.0, 0.0

    for step_idx, (d_logits, t_logits) in enumerate(zip(all_digit_logits, all_tech_logits), start=1):
        w = step_idx / num_steps
        d_loss = F.cross_entropy(d_logits.view(-1, 9), flat_targets)
        t_loss = F.cross_entropy(t_logits.view(-1, t_logits.shape[-1]), flat_tech, ignore_index=-100)
        total_loss = total_loss + w * (d_loss + tech_weight * t_loss)
        weight_sum += w

    return total_loss / weight_sum


@torch.no_grad()
def is_valid_sudoku(boards: torch.Tensor, clues: torch.Tensor) -> torch.Tensor:
    B = boards.shape[0]
    device = boards.device
    valid = ((boards >= 1) & (boards <= 9)).all(dim=-1)

    houses = _HOUSE_INDICES.to(device).unsqueeze(0).expand(B, 27, 9)
    house_vals = torch.gather(boards.unsqueeze(1).expand(B, 27, 81), 2, houses)

    one_hot = torch.zeros(B, 27, 9, device=device, dtype=torch.int32)
    clamped = (house_vals - 1).clamp(0, 8)
    one_hot.scatter_add_(2, clamped, torch.ones_like(clamped, dtype=torch.int32))
    valid = valid & (one_hot == 1).all(dim=-1).all(dim=-1)

    clue_mask = clues > 0
    valid = valid & ((boards == clues) | (~clue_mask)).all(dim=-1)
    return valid


@torch.no_grad()
def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_boards, solved_boards = 0, 0
    total_empty, correct_empty = 0, 0

    for puzzles, targets in loader:
        puzzles = puzzles.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        cands = compute_candidates_gpu(puzzles)
        digit_logits, _ = model(puzzles, cand_mask=cands)
        pred_idx = digit_logits[-1].argmax(dim=-1)
        pred_digits = pred_idx + 1

        solved_boards += int(is_valid_sudoku(pred_digits, clues=puzzles).sum().item())
        total_boards += puzzles.shape[0]

        empty_mask = puzzles == 0
        correct_empty += int(((pred_idx == targets) & empty_mask).sum().item())
        total_empty += int(empty_mask.sum().item())

    return (solved_boards / max(1, total_boards)) * 100.0, (correct_empty / max(1, total_empty)) * 100.0


def run_training() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | GPUs available: {torch.cuda.device_count()}")

    train_ds = SudokuExtremeDataset(split="train", max_samples=CONFIG["data"]["train_samples"])
    val_ds = SudokuExtremeDataset(split="test", max_samples=CONFIG["data"]["val_samples"])

    train_loader = DataLoader(
        train_ds,
        batch_size=CONFIG["data"]["batch_size"],
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=CONFIG["data"]["batch_size"] * 2,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    m_cfg = CONFIG["model"]
    base_model = RecursiveSudokuTransformer(
        d_model=m_cfg["d_model"],
        n_heads=m_cfg["n_heads"],
        n_layers=m_cfg["n_layers"],
        steps=m_cfg["steps"],
        mlp_ratio=m_cfg["mlp_ratio"],
    ).to(device)

    if torch.cuda.device_count() > 1:
    print(f"Using {torch.cuda.device_count()} GPUs with DataParallel!")
    model = nn.DataParallel(model)

    param_count = sum(p.numel() for p in base_model.parameters() if p.requires_grad)
    print(f"Parameters: {param_count:,} | Train boards: {len(train_ds):,} | Val boards: {len(val_ds):,}")

    # use both T4s when running on Kaggle T4 x2
    model = nn.DataParallel(base_model) if torch.cuda.device_count() > 1 else base_model

    t_cfg = CONFIG["training"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=t_cfg["lr"],
        weight_decay=t_cfg["weight_decay"],
        betas=(0.9, 0.95),
    )
    epochs = t_cfg["epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs * len(train_loader), eta_min=1e-5
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_solve_rate = -1.0
    save_path = t_cfg["save_path"]
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        running_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{epochs:02d}", leave=False)
        for puzzles, targets in pbar:
            puzzles = puzzles.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            puzzles, targets = augment_batch_gpu(puzzles, targets)
            cands = compute_candidates_gpu(puzzles)
            tech_targets = infer_technique_targets_gpu(puzzles, cands, targets)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                all_digit_logits, all_tech_logits = model(
                    puzzles,
                    cand_mask=cands,
                    corrupt_prob=t_cfg["corrupt_prob"],
                )
                loss = deep_supervision_loss(
                    all_digit_logits,
                    all_tech_logits,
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

            running_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        dt = time.perf_counter() - t0
        avg_loss = running_loss / len(train_loader)
        solve_rate, cell_acc = evaluate_model(base_model, val_loader, device)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} ({dt:.1f}s) | "
            f"Loss: {avg_loss:.4f} | Val Solve Rate: {solve_rate:.2f}% | Val Cell Acc: {cell_acc:.2f}%"
        )

        if solve_rate >= best_solve_rate:
            best_solve_rate = solve_rate
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": base_model.state_dict(),
                    "best_solve_rate": best_solve_rate,
                    "config": CONFIG,
                },
                save_path,
            )
            print(f"  -> Saved best checkpoint ({best_solve_rate:.2f}%) to {save_path}")


if __name__ == "__main__":
    run_training()