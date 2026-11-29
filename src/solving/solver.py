from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F

from src.core.evaluate import is_valid_sudoku
from src.core.geometry import compute_candidates
from src.core.model import RecursiveSudokuTransformer
from src.core.search import exact_solve_board, solve_with_hypothesis_pinning
from src.core.techniques import (
    TECHNIQUES,
    TECHNIQUE_TO_ID,
    apply_candidate_eliminations,
    detect_next_placement,
)


@dataclass
class SolveStep:
    cell: int
    digit: int
    technique_name: str
    tier: str


@dataclass
class SolveResult:
    clues: list[int]
    solved: list[int]
    is_valid: bool
    trace: list[SolveStep]

    def technique_summary(self) -> list[tuple[str, str, int]]:
        counts = Counter((s.technique_name, s.tier) for s in self.trace)
        return [(name, tier, cnt) for (name, tier), cnt in counts.most_common()]


class SudokuAISolver:
    def __init__(self, checkpoint_path: str = "checkpoints/sudoku_rec_v3_74tech.pt", device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        cfg = ckpt["config"]["model"]

        self.model = RecursiveSudokuTransformer(
            d_model=cfg["d_model"],
            n_heads=cfg["n_heads"],
            n_layers=cfg["n_layers"],
            steps=cfg["steps"],
            mlp_ratio=cfg["mlp_ratio"],
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

    def _infer_solution_and_probs(
        self,
        clues: list[int],
        steps: int = 64,
    ) -> tuple[list[int], bool, np.ndarray]:
        clues_np = np.array(clues, dtype=np.int64)
        board_tensor = torch.from_numpy(clues_np).unsqueeze(0).to(self.device)
        cands_np = compute_candidates(clues_np)
        cand_tensor = torch.from_numpy(cands_np).unsqueeze(0).to(self.device)

        with torch.no_grad():
            digit_logits, tech_logits = self.model(board_tensor, cand_mask=cand_tensor, steps=steps)
            final_preds = digit_logits[-1].argmax(dim=-1) + 1
            # if direct forward pass has conflicts, try 1-ply neural pinning + MRV search
            if not is_valid_sudoku(final_preds, clues=board_tensor).item():
                final_preds = solve_with_hypothesis_pinning(self.model, board_tensor, steps=steps)
            tech_probs = F.softmax(tech_logits[-1][0], dim=-1).cpu().numpy()

        # extra safety net if hypothesis pinning still left an invalid board
        if not is_valid_sudoku(final_preds, clues=board_tensor).item():
            exact = exact_solve_board(clues_np)
            if exact is not None:
                return exact.tolist(), True, tech_probs
            return final_preds[0].tolist(), False, tech_probs

        return final_preds[0].tolist(), True, tech_probs

    def solve_stream(
        self,
        clues: list[int],
        steps: int = 64,
        prefer_hard: bool = False,
    ) -> tuple[list[int], bool, Iterator[tuple[SolveStep, list[int]]]]:
        solved_list, valid, tech_probs = self._infer_solution_and_probs(clues, steps=steps)
        if not valid:
            return solved_list, False, iter(())
        stream = self._iter_explain_sequence(clues, solved_list, tech_probs, prefer_hard=prefer_hard)
        return solved_list, True, stream

    def solve(
        self,
        clues: list[int],
        steps: int = 64,
        explain: bool = True,
        prefer_hard: bool = False,
    ) -> SolveResult:
        solved_list, valid, tech_probs = self._infer_solution_and_probs(clues, steps=steps)
        trace = (
            [step for step, _ in self._iter_explain_sequence(clues, solved_list, tech_probs, prefer_hard=prefer_hard)]
            if (explain and valid)
            else []
        )
        return SolveResult(clues=clues, solved=solved_list, is_valid=valid, trace=trace)

    @staticmethod
    def _iter_explain_sequence(
        clue_list: list[int],
        final_solution: list[int],
        tech_probs: np.ndarray,
        prefer_hard: bool = False,
    ) -> Iterator[tuple[SolveStep, list[int]]]:
        board = np.array(clue_list, dtype=np.int64)
        cands = compute_candidates(board)
        active_elim_tech: str | None = None
        tier_lookup = dict(TECHNIQUES)
        # TECHNIQUES is ordered roughly easiest -> hardest, so index+1 gives a rarity weight
        rarity_weights = np.arange(len(TECHNIQUES), dtype=np.float32) + 1.0

        while (board == 0).any():
            if prefer_hard:
                # try eliminations first in hard mode, rolling back if anything kills a true digit
                cands_backup = cands.copy()
                changed, elim_name = apply_candidate_eliminations(cands)
                if changed and elim_name is not None:
                    empties = np.where(board == 0)[0]
                    if all(cands[idx, final_solution[idx] - 1] for idx in empties):
                        if (
                            active_elim_tech is None
                            or TECHNIQUE_TO_ID.get(elim_name, 0) >= TECHNIQUE_TO_ID.get(active_elim_tech, 0)
                        ):
                            active_elim_tech = elim_name
                        continue
                    cands = cands_backup

                # place whatever cell that elimination just unlocked
                if active_elim_tech is not None:
                    step = detect_next_placement(board, cands)
                    if step is not None and step.digit == final_solution[step.cell]:
                        tier = tier_lookup.get(active_elim_tech, step.tier)
                        digit = int(final_solution[step.cell])
                        board[step.cell] = digit
                        cands = compute_candidates(board)
                        s = SolveStep(step.cell, digit, active_elim_tech, tier)
                        active_elim_tech = None
                        yield s, board.tolist()
                        continue

                # otherwise pick the unsolved cell with the highest rarity-weighted technique score
                empties = np.where(board == 0)[0]
                cand_counts = cands[empties].sum(axis=1)
                non_trivial = empties[cand_counts > 1]
                pool = non_trivial if len(non_trivial) > 0 else empties
                scores = (tech_probs[pool] * rarity_weights).sum(axis=1)
                chosen_cell = int(pool[np.argmax(scores)])
                digit = int(final_solution[chosen_cell])
                top_tid = int(np.argmax(tech_probs[chosen_cell] * rarity_weights))
                pred_name, pred_tier = TECHNIQUES[top_tid]
                board[chosen_cell] = digit
                cands = compute_candidates(board)
                active_elim_tech = None
                yield SolveStep(chosen_cell, digit, pred_name, pred_tier), board.tolist()
                continue

            # standard easiest-first pass; verify against final_solution so heuristics can't derail
            step = detect_next_placement(board, cands)
            if step is not None and step.digit == final_solution[step.cell]:
                tech_name = active_elim_tech if active_elim_tech else step.technique_name
                tier = tier_lookup.get(tech_name, step.tier)
                digit = int(final_solution[step.cell])
                board[step.cell] = digit
                cands = compute_candidates(board)
                active_elim_tech = None
                yield SolveStep(step.cell, digit, tech_name, tier), board.tolist()
                continue

            cands_backup = cands.copy()
            changed, elim_name = apply_candidate_eliminations(cands)
            if changed and elim_name is not None:
                empties = np.where(board == 0)[0]
                if all(cands[idx, final_solution[idx] - 1] for idx in empties):
                    active_elim_tech = elim_name
                    continue
                cands = cands_backup

            # rules stalled -> reveal the tightest cell and tag it with the model's technique guess
            empties = np.where(board == 0)[0]
            cand_counts = cands[empties].sum(axis=1)
            hardest_cell = int(empties[np.argmin(cand_counts)])
            digit = int(final_solution[hardest_cell])

            top_tid = int(np.argmax(tech_probs[hardest_cell]))
            pred_name, pred_tier = TECHNIQUES[top_tid]
            board[hardest_cell] = digit
            cands = compute_candidates(board)
            active_elim_tech = None
            yield SolveStep(hardest_cell, digit, pred_name, pred_tier), board.tolist()