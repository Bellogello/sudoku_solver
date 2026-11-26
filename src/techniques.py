from dataclasses import dataclass
import numpy as np

# 74 Classic 9x9 Sudoku Techniques organized by tier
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

# Precompute 27 houses (9 rows, 9 cols, 9 boxes) and peer sets
ROWS = [[r * 9 + c for c in range(9)] for r in range(9)]
COLS = [[r * 9 + c for r in range(9)] for c in range(9)]
BOXES = [
    [(br * 3 + dr) * 9 + (bc * 3 + dc) for dr in range(3) for dc in range(3)]
    for br in range(3)
    for bc in range(3)
]
ALL_HOUSES = ROWS + COLS + BOXES

PEERS: list[set[int]] = [set() for _ in range(81)]
for house in ALL_HOUSES:
    for cell in house:
        PEERS[cell].update(house)
for i in range(81):
    PEERS[i].discard(i)


@dataclass
class DeductionStep:
    cell: int
    digit: int          # 1..9
    technique_id: int
    technique_name: str
    tier: str


def compute_candidates(board: np.ndarray) -> np.ndarray:
    """Returns [81, 9] boolean candidate mask from an [81] board (0=empty, 1..9=placed)."""
    cands = np.ones((81, 9), dtype=bool)
    for idx in range(81):
        val = board[idx]
        if val > 0:
            cands[idx, :] = False
            for p in PEERS[idx]:
                cands[p, val - 1] = False
    return cands


def detect_next_placement(board: np.ndarray, cands: np.ndarray) -> DeductionStep | None:
    """
    Finds the simplest valid digit placement on the current board and tags it
    with the exact human technique name.
    """
    # 1. Full House: a row, col, or box with only 1 empty cell left
    for house in ALL_HOUSES:
        empties = [c for c in house if board[c] == 0]
        if len(empties) == 1:
            cell = empties[0]
            possible = np.where(cands[cell])[0]
            if len(possible) == 1:
                d = int(possible[0]) + 1
                tid = TECHNIQUE_TO_ID["Full House"]
                return DeductionStep(cell, d, tid, "Full House", "Basic")

    # 2. Naked Single: cell with only 1 candidate remaining
    for cell in range(81):
        if board[cell] == 0:
            possible = np.where(cands[cell])[0]
            if len(possible) == 1:
                d = int(possible[0]) + 1
                tid = TECHNIQUE_TO_ID["Naked Single"]
                return DeductionStep(cell, d, tid, "Naked Single", "Basic")

    # 3. Crosshatching (Hidden Single inside a 3x3 Box)
    for box in BOXES:
        for d_idx in range(9):
            places = [c for c in box if board[c] == 0 and cands[c, d_idx]]
            if len(places) == 1:
                tid = TECHNIQUE_TO_ID["Crosshatching"]
                return DeductionStep(places[0], d_idx + 1, tid, "Crosshatching", "Basic")

    # 4. Hidden Single (in a Row or Column)
    for house in ROWS + COLS:
        for d_idx in range(9):
            places = [c for c in house if board[c] == 0 and cands[c, d_idx]]
            if len(places) == 1:
                tid = TECHNIQUE_TO_ID["Hidden Single"]
                return DeductionStep(places[0], d_idx + 1, tid, "Hidden Single", "Basic")

    return None


def apply_candidate_eliminations(cands: np.ndarray) -> tuple[bool, str | None]:
    """
    Applies one round of subset / intersection / fish / wing candidate eliminations
    and returns (changed, technique_name).
    """
    # Pointing Pairs / Triples (box -> line)
    for box in BOXES:
        for d_idx in range(9):
            places = [c for c in box if cands[c, d_idx]]
            if 2 <= len(places) <= 3:
                rows = {c // 9 for c in places}
                cols = {c % 9 for c in places}
                if len(rows) == 1:
                    r = next(iter(rows))
                    removed = False
                    for c in ROWS[r]:
                        if c not in box and cands[c, d_idx]:
                            cands[c, d_idx] = False
                            removed = True
                    if removed:
                        return True, "Pointing Pairs"
                if len(cols) == 1:
                    col = next(iter(cols))
                    removed = False
                    for c in COLS[col]:
                        if c not in box and cands[c, d_idx]:
                            cands[c, d_idx] = False
                            removed = True
                    if removed:
                        return True, "Pointing Pairs"

    # Box/Line Reduction (line -> box)
    for house in ROWS + COLS:
        for d_idx in range(9):
            places = [c for c in house if cands[c, d_idx]]
            if 2 <= len(places) <= 3:
                boxes = {(c // 9 // 3) * 3 + (c % 9 // 3) for c in places}
                if len(boxes) == 1:
                    b = next(iter(boxes))
                    removed = False
                    for c in BOXES[b]:
                        if c not in house and cands[c, d_idx]:
                            cands[c, d_idx] = False
                            removed = True
                    if removed:
                        return True, "Box/Line Reduction"

    # Naked Pairs
    for house in ALL_HOUSES:
        bivalue = [c for c in house if cands[c].sum() == 2]
        for i in range(len(bivalue)):
            for j in range(i + 1, len(bivalue)):
                c1, c2 = bivalue[i], bivalue[j]
                if np.array_equal(cands[c1], cands[c2]):
                    digits = np.where(cands[c1])[0]
                    removed = False
                    for other in house:
                        if other != c1 and other != c2:
                            for d in digits:
                                if cands[other, d]:
                                    cands[other, d] = False
                                    removed = True
                    if removed:
                        return True, "Naked Pair"

    # X-Wing (Rows -> Cols)
    for d_idx in range(9):
        row_pairs = {}
        for r in range(9):
            cols = tuple(c % 9 for c in ROWS[r] if cands[c, d_idx])
            if len(cols) == 2:
                row_pairs.setdefault(cols, []).append(r)
        for (c1, c2), r_list in row_pairs.items():
            if len(r_list) == 2:
                removed = False
                for r in range(9):
                    if r not in r_list:
                        for col in (c1, c2):
                            idx = r * 9 + col
                            if cands[idx, d_idx]:
                                cands[idx, d_idx] = False
                                removed = True
                if removed:
                    return True, "X-Wing"

    # XY-Wing (Pivot [X,Y] sees Pincer1 [X,Z] and Pincer2 [Y,Z])
    bivalue_cells = [c for c in range(81) if cands[c].sum() == 2]
    for pivot in bivalue_cells:
        p_digits = list(np.where(cands[pivot])[0])
        x, y = p_digits[0], p_digits[1]
        p_peers = [c for c in bivalue_cells if c in PEERS[pivot]]
        for i in range(len(p_peers)):
            for j in range(i + 1, len(p_peers)):
                p1, p2 = p_peers[i], p_peers[j]
                d1 = set(np.where(cands[p1])[0])
                d2 = set(np.where(cands[p2])[0])
                if x in d1 and y in d2 and len(d1 & d2) == 1:
                    z = next(iter(d1 & d2))
                    if z != x and z != y:
                        removed = False
                        for target in PEERS[p1] & PEERS[p2]:
                            if target != pivot and cands[target, z]:
                                cands[target, z] = False
                                removed = True
                        if removed:
                            return True, "XY-Wing"

    return False, None