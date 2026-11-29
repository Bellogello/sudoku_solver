from collections import deque
from dataclasses import dataclass
from itertools import combinations, product
import numpy as np

# Ordered roughly easiest -> hardest; indices are baked into trained checkpoints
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

# 27 houses: 9 rows, 9 cols, 9 boxes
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

CELL_BOX = [(i // 9 // 3) * 3 + (i % 9 // 3) for i in range(81)]
# 16-cell ring around the center box and the four 2x2 outer corners
PHISTOMEFEL_RING = {
    10, 11, 12, 13, 14, 15, 16,
    19, 25, 28, 34, 37, 43, 46, 52, 55, 61,
    64, 65, 66, 67, 68, 69, 70,
}
PHISTOMEFEL_CORNERS = [
    [0, 1, 9, 10],
    [7, 8, 16, 17],
    [63, 64, 72, 73],
    [70, 71, 79, 80],
]


@dataclass
class DeductionStep:
    cell: int
    digit: int          # 1..9
    technique_id: int
    technique_name: str
    tier: str


@dataclass
class ALS:
    cells: tuple[int, ...]
    digits: frozenset[int]
    house_idx: int


def compute_candidates(board: np.ndarray) -> np.ndarray:
    # board values are 0 (empty) or 1..9; output axis 1 is 0-indexed (0..8)
    cands = np.ones((81, 9), dtype=bool)
    for idx in range(81):
        val = board[idx]
        if val > 0:
            cands[idx, :] = False
            for p in PEERS[idx]:
                cands[p, val - 1] = False
    return cands


def detect_next_placement(board: np.ndarray, cands: np.ndarray) -> DeductionStep | None:
    for house in ALL_HOUSES:
        empties = [c for c in house if board[c] == 0]
        if len(empties) == 1:
            cell = empties[0]
            possible = np.where(cands[cell])[0]
            if len(possible) == 1:
                d = int(possible[0]) + 1
                return DeductionStep(cell, d, TECHNIQUE_TO_ID["Full House"], "Full House", "Basic")

    for cell in range(81):
        if board[cell] == 0:
            possible = np.where(cands[cell])[0]
            if len(possible) == 1:
                d = int(possible[0]) + 1
                return DeductionStep(cell, d, TECHNIQUE_TO_ID["Naked Single"], "Naked Single", "Basic")

    # box hidden single
    for box in BOXES:
        for d_idx in range(9):
            places = [c for c in box if board[c] == 0 and cands[c, d_idx]]
            if len(places) == 1:
                return DeductionStep(places[0], d_idx + 1, TECHNIQUE_TO_ID["Crosshatching"], "Crosshatching", "Basic")

    # row/col hidden single
    for house in ROWS + COLS:
        for d_idx in range(9):
            places = [c for c in house if board[c] == 0 and cands[c, d_idx]]
            if len(places) == 1:
                return DeductionStep(places[0], d_idx + 1, TECHNIQUE_TO_ID["Hidden Single"], "Hidden Single", "Basic")

    return None


def _check_pointing_pairs(cands: np.ndarray) -> tuple[bool, str | None]:
    for box in BOXES:
        for d in range(9):
            places = [c for c in box if cands[c, d]]
            if 2 <= len(places) <= 3:
                rows = {c // 9 for c in places}
                cols = {c % 9 for c in places}
                if len(rows) == 1:
                    r = next(iter(rows))
                    removed = False
                    for c in ROWS[r]:
                        if c not in box and cands[c, d]:
                            cands[c, d] = False
                            removed = True
                    if removed:
                        return True, "Pointing Pairs"
                if len(cols) == 1:
                    col = next(iter(cols))
                    removed = False
                    for c in COLS[col]:
                        if c not in box and cands[c, d]:
                            cands[c, d] = False
                            removed = True
                    if removed:
                        return True, "Pointing Pairs"
    return False, None


def _check_box_line_reduction(cands: np.ndarray) -> tuple[bool, str | None]:
    for house in ROWS + COLS:
        for d in range(9):
            places = [c for c in house if cands[c, d]]
            if 2 <= len(places) <= 3:
                boxes = {CELL_BOX[c] for c in places}
                if len(boxes) == 1:
                    b = next(iter(boxes))
                    removed = False
                    for c in BOXES[b]:
                        if c not in house and cands[c, d]:
                            cands[c, d] = False
                            removed = True
                    if removed:
                        return True, "Box/Line Reduction"
    return False, None


def _check_naked_subset(cands: np.ndarray, size: int, name: str) -> tuple[bool, str | None]:
    for house in ALL_HOUSES:
        eligible = [c for c in house if 2 <= cands[c].sum() <= size]
        if len(eligible) < size:
            continue
        for subset in combinations(eligible, size):
            union_mask = np.any(cands[list(subset)], axis=0)
            if union_mask.sum() == size:
                digits = np.where(union_mask)[0]
                removed = False
                for other in house:
                    if other not in subset:
                        for d in digits:
                            if cands[other, d]:
                                cands[other, d] = False
                                removed = True
                if removed:
                    return True, name
    return False, None


def _check_hidden_subset(cands: np.ndarray, size: int, name: str) -> tuple[bool, str | None]:
    for house in ALL_HOUSES:
        digit_cells = {d: [c for c in house if cands[c, d]] for d in range(9)}
        eligible_digits = [d for d, cells in digit_cells.items() if 2 <= len(cells) <= size]
        if len(eligible_digits) < size:
            continue
        for d_subset in combinations(eligible_digits, size):
            union_cells = set().union(*(digit_cells[d] for d in d_subset))
            if len(union_cells) == size:
                removed = False
                for cell in union_cells:
                    for d in range(9):
                        if d not in d_subset and cands[cell, d]:
                            cands[cell, d] = False
                            removed = True
                if removed:
                    return True, name
    return False, None


def _get_conjugate_pairs(cands: np.ndarray, d: int) -> list[tuple[int, int, int]]:
    pairs = []
    for h_idx, house in enumerate(ALL_HOUSES):
        places = [c for c in house if cands[c, d]]
        if len(places) == 2:
            pairs.append((places[0], places[1], h_idx))
    return pairs


def _check_skyscraper(cands: np.ndarray) -> tuple[bool, str | None]:
    for d in range(9):
        row_pairs = [(r, [c % 9 for c in ROWS[r] if cands[c, d]]) for r in range(9)]
        row_pairs = [(r, cols) for r, cols in row_pairs if len(cols) == 2]
        for (r1, c1s), (r2, c2s) in combinations(row_pairs, 2):
            shared = set(c1s) & set(c2s)
            if len(shared) == 1:
                roof1 = r1 * 9 + next(iter(set(c1s) - shared))
                roof2 = r2 * 9 + next(iter(set(c2s) - shared))
                removed = False
                for t in PEERS[roof1] & PEERS[roof2]:
                    if cands[t, d]:
                        cands[t, d] = False
                        removed = True
                if removed:
                    return True, "Skyscraper"

        col_pairs = [(col, [c // 9 for c in COLS[col] if cands[c, d]]) for col in range(9)]
        col_pairs = [(col, rows) for col, rows in col_pairs if len(rows) == 2]
        for (c1, r1s), (c2, r2s) in combinations(col_pairs, 2):
            shared = set(r1s) & set(r2s)
            if len(shared) == 1:
                roof1 = next(iter(set(r1s) - shared)) * 9 + c1
                roof2 = next(iter(set(r2s) - shared)) * 9 + c2
                removed = False
                for t in PEERS[roof1] & PEERS[roof2]:
                    if cands[t, d]:
                        cands[t, d] = False
                        removed = True
                if removed:
                    return True, "Skyscraper"
    return False, None


def _check_two_string_kite(cands: np.ndarray) -> tuple[bool, str | None]:
    for d in range(9):
        row_pairs = [[c for c in ROWS[r] if cands[c, d]] for r in range(9)]
        row_pairs = [p for p in row_pairs if len(p) == 2]
        col_pairs = [[c for c in COLS[col] if cands[c, d]] for col in range(9)]
        col_pairs = [p for p in col_pairs if len(p) == 2]
        for rp in row_pairs:
            for cp in col_pairs:
                if set(rp) & set(cp):
                    continue
                for r_in in rp:
                    for c_in in cp:
                        if CELL_BOX[r_in] == CELL_BOX[c_in]:
                            r_out = rp[1] if rp[0] == r_in else rp[0]
                            c_out = cp[1] if cp[0] == c_in else cp[0]
                            removed = False
                            for t in PEERS[r_out] & PEERS[c_out]:
                                if cands[t, d]:
                                    cands[t, d] = False
                                    removed = True
                            if removed:
                                return True, "Two-String Kite"
    return False, None


def _check_empty_rectangle(cands: np.ndarray) -> tuple[bool, str | None]:
    for d in range(9):
        for b_idx, box in enumerate(BOXES):
            places = [c for c in box if cands[c, d]]
            if len(places) < 2:
                continue
            for er_r in range((b_idx // 3) * 3, (b_idx // 3) * 3 + 3):
                for er_c in range((b_idx % 3) * 3, (b_idx % 3) * 3 + 3):
                    if all((c // 9 == er_r) or (c % 9 == er_c) for c in places):
                        # look for an outside conjugate pair aligned with the box's hinge row/col
                        for r in range(9):
                            if r // 3 == b_idx // 3:
                                continue
                            rp = [c for c in ROWS[r] if cands[c, d]]
                            if len(rp) == 2 and any(c % 9 == er_c for c in rp):
                                other = rp[1] if rp[0] % 9 == er_c else rp[0]
                                target = er_r * 9 + (other % 9)
                                if target not in box and cands[target, d]:
                                    cands[target, d] = False
                                    return True, "Empty Rectangle"
                        for col in range(9):
                            if col // 3 == b_idx % 3:
                                continue
                            cp = [c for c in COLS[col] if cands[c, d]]
                            if len(cp) == 2 and any(c // 9 == er_r for c in cp):
                                other = cp[1] if cp[0] // 9 == er_r else cp[0]
                                target = (other // 9) * 9 + er_c
                                if target not in box and cands[target, d]:
                                    cands[target, d] = False
                                    return True, "Empty Rectangle"
    return False, None


def _check_turbot_fish(cands: np.ndarray) -> tuple[bool, str | None]:
    # 2 strong links bridged by 1 weak link (generalizes Skyscraper & Kite)
    for d in range(9):
        pairs = _get_conjugate_pairs(cands, d)
        for (a1, a2, h1), (b1, b2, h2) in combinations(pairs, 2):
            if len({a1, a2, b1, b2}) < 4:
                continue
            for u, u_end in [(a1, a2), (a2, a1)]:
                for v, v_end in [(b1, b2), (b2, b1)]:
                    if v in PEERS[u]:
                        removed = False
                        for t in PEERS[u_end] & PEERS[v_end]:
                            if cands[t, d]:
                                cands[t, d] = False
                                removed = True
                        if removed:
                            return True, "Turbot Fish"
    return False, None


def _check_simple_and_multi_colouring(cands: np.ndarray) -> tuple[bool, str | None]:
    for d in range(9):
        pairs = _get_conjugate_pairs(cands, d)
        adj: dict[int, list[int]] = {}
        for u, v, _ in pairs:
            adj.setdefault(u, []).append(v)
            adj.setdefault(v, []).append(u)

        visited: dict[int, tuple[int, int]] = {}  # cell -> (component_id, parity 0/1)
        comp_cells: list[tuple[set[int], set[int]]] = []
        comp_id = 0

        for start in adj:
            if start in visited:
                continue
            c0, c1 = {start}, set()
            visited[start] = (comp_id, 0)
            q = deque([start])
            while q:
                curr = q.popleft()
                _, p = visited[curr]
                for nxt in adj[curr]:
                    if nxt not in visited:
                        visited[nxt] = (comp_id, 1 - p)
                        (c1 if p == 0 else c0).add(nxt)
                        q.append(nxt)
            comp_cells.append((c0, c1))
            comp_id += 1

        # Simple Colouring: Rule 2 (same color twice in a house) & Rule 4 (sees both colors)
        for c0, c1 in comp_cells:
            for color_set in (c0, c1):
                if any(v in PEERS[u] for u, v in combinations(color_set, 2)):
                    for cell in color_set:
                        cands[cell, d] = False
                    return True, "Simple Colouring"
            removed = False
            for cell in range(81):
                if cands[cell, d] and cell not in c0 and cell not in c1:
                    if (PEERS[cell] & c0) and (PEERS[cell] & c1):
                        cands[cell, d] = False
                        removed = True
            if removed:
                return True, "Simple Colouring"

        # Multi-Colouring: two separate color clusters linked via a weak edge
        for (a0, a1), (b0, b1) in combinations(comp_cells, 2):
            for ca_true, ca_false in [(a0, a1), (a1, a0)]:
                for cb_true, cb_false in [(b0, b1), (b1, b0)]:
                    if any(v in PEERS[u] for u in ca_true for v in cb_true):
                        removed = False
                        for cell in range(81):
                            if cands[cell, d] and (PEERS[cell] & ca_false) and (PEERS[cell] & cb_false):
                                cands[cell, d] = False
                                removed = True
                        if removed:
                            return True, "Multi-Colouring"
    return False, None


def _check_x_chain_and_cycles(cands: np.ndarray) -> tuple[bool, str | None]:
    for d in range(9):
        pairs = _get_conjugate_pairs(cands, d)
        strong_adj: dict[int, set[int]] = {}
        for u, v, _ in pairs:
            strong_adj.setdefault(u, set()).add(v)
            strong_adj.setdefault(v, set()).add(u)
        nodes = list(strong_adj.keys())
        if len(nodes) < 4:
            continue

        # DFS alternating strong/weak links up to depth 8
        for start in nodes:
            # (curr_cell, next_is_strong, path)
            stack = [(nxt, False, [start, nxt]) for nxt in strong_adj[start]]
            while stack:
                curr, need_strong, path = stack.pop()
                if len(path) >= 4 and not need_strong:
                    # path ended on a strong link, so start and curr can't both be false
                    if start in PEERS[curr]:
                        # discontinuous loop: start sees curr -> start can't hold d
                        if cands[start, d]:
                            cands[start, d] = False
                            return True, "X-Cycles"
                    removed = False
                    for t in PEERS[start] & PEERS[curr]:
                        if t not in path and cands[t, d]:
                            cands[t, d] = False
                            removed = True
                    if removed:
                        return True, "X-Chain"

                if len(path) >= 8:
                    continue

                if need_strong:
                    for nxt in strong_adj.get(curr, ()):
                        if nxt not in path:
                            stack.append((nxt, False, path + [nxt]))
                else:
                    for nxt in PEERS[curr]:
                        if cands[nxt, d] and nxt in strong_adj and nxt not in path:
                            stack.append((nxt, True, path + [nxt]))
    return False, None


def _check_grouped_x_cycles(cands: np.ndarray) -> tuple[bool, str | None]:
    # X-Cycles treating 2-3 cells in a box-line intersection as one grouped node
    for d in range(9):
        groups: list[frozenset[int]] = [frozenset([c]) for c in range(81) if cands[c, d]]
        for b_idx, box in enumerate(BOXES):
            for r in range((b_idx // 3) * 3, (b_idx // 3) * 3 + 3):
                g = frozenset(c for c in box if c // 9 == r and cands[c, d])
                if len(g) >= 2:
                    groups.append(g)
            for col in range((b_idx % 3) * 3, (b_idx % 3) * 3 + 3):
                g = frozenset(c for c in box if c % 9 == col and cands[c, d])
                if len(g) >= 2:
                    groups.append(g)

        groups = list(dict.fromkeys(groups))
        if len(groups) < 4:
            continue

        def sees_all(g1: frozenset[int], g2: frozenset[int]) -> bool:
            if g1 & g2:
                return False
            return all(b in PEERS[a] for a in g1 for b in g2)

        strong_links: dict[int, list[int]] = {}
        for house in ALL_HOUSES:
            h_cells = frozenset(c for c in house if cands[c, d])
            if len(h_cells) < 2:
                continue
            in_house = [i for i, g in enumerate(groups) if g.issubset(h_cells)]
            for i, j in combinations(in_house, 2):
                if groups[i] | groups[j] == h_cells and not (groups[i] & groups[j]):
                    strong_links.setdefault(i, []).append(j)
                    strong_links.setdefault(j, []).append(i)

        for start in strong_links:
            stack = [(nxt, False, [start, nxt]) for nxt in strong_links[start]]
            while stack:
                curr, need_strong, path = stack.pop()
                if len(path) >= 4 and not need_strong:
                    g_start, g_curr = groups[start], groups[curr]
                    removed = False
                    for t in range(81):
                        if cands[t, d] and t not in g_start and t not in g_curr:
                            if all(t in PEERS[a] for a in g_start) and all(t in PEERS[b] for b in g_curr):
                                cands[t, d] = False
                                removed = True
                    if removed:
                        return True, "Grouped X-Cycles"
                if len(path) >= 6:
                    continue
                if need_strong:
                    for nxt in strong_links.get(curr, ()):
                        if nxt not in path:
                            stack.append((nxt, False, path + [nxt]))
                else:
                    for nxt in strong_links:
                        if nxt not in path and sees_all(groups[curr], groups[nxt]):
                            stack.append((nxt, True, path + [nxt]))
    return False, None


def _check_3d_medusa(cands: np.ndarray) -> tuple[bool, str | None]:
    # Multi-digit coloring over bivalue cells and conjugate pairs
    adj: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for cell in range(81):
        ds = list(np.where(cands[cell])[0])
        if len(ds) == 2:
            u, v = (cell, int(ds[0])), (cell, int(ds[1]))
            adj.setdefault(u, []).append(v)
            adj.setdefault(v, []).append(u)
    for d in range(9):
        for c1, c2, _ in _get_conjugate_pairs(cands, d):
            u, v = (c1, d), (c2, d)
            adj.setdefault(u, []).append(v)
            adj.setdefault(v, []).append(u)

    visited: dict[tuple[int, int], int] = {}
    for start in adj:
        if start in visited:
            continue
        colors: list[set[tuple[int, int]]] = [{start}, set()]
        visited[start] = 0
        q = deque([start])
        while q:
            curr = q.popleft()
            p = visited[curr]
            for nxt in adj[curr]:
                if nxt not in visited:
                    visited[nxt] = 1 - p
                    colors[1 - p].add(nxt)
                    q.append(nxt)

        for p_idx in (0, 1):
            cset = colors[p_idx]
            # Rule 1: same color twice inside one cell
            seen_cells = set()
            conflict = False
            for cell, _ in cset:
                if cell in seen_cells:
                    conflict = True
                    break
                seen_cells.add(cell)
            # Rule 2: same digit twice with the same color in a house
            if not conflict:
                for (c1, d1), (c2, d2) in combinations(cset, 2):
                    if d1 == d2 and c2 in PEERS[c1]:
                        conflict = True
                        break
            if conflict:
                for cell, d in cset:
                    cands[cell, d] = False
                return True, "3D Medusa"

        # Rule 4: uncolored candidate sees both colors
        c0, c1 = colors[0], colors[1]
        removed = False
        for cell in range(81):
            for d in range(9):
                if not cands[cell, d] or (cell, d) in c0 or (cell, d) in c1:
                    continue
                sees0 = any(d2 == d and (c2 == cell or c2 in PEERS[cell]) for c2, d2 in c0)
                sees1 = any(d2 == d and (c2 == cell or c2 in PEERS[cell]) for c2, d2 in c1)
                if sees0 and sees1:
                    cands[cell, d] = False
                    removed = True
        if removed:
            return True, "3D Medusa"
    return False, None


def _check_fish_family(
    cands: np.ndarray,
    size: int,
    base_name: str,
    finned_name: str | None = None,
    allow_boxes: bool = False,
    mutant: bool = False,
) -> tuple[bool, str | None]:
    # Generic N-Fish search covering X-Wing..Leviathan plus Finned/Sashimi/Franken/Mutant
    if mutant:
        house_pool = ALL_HOUSES
    elif allow_boxes:
        house_pool = ROWS + BOXES
    else:
        house_pool = ROWS

    for d in range(9):
        if not mutant and not allow_boxes:
            orientations = [(ROWS, COLS), (COLS, ROWS)]
        elif allow_boxes and not mutant:
            orientations = [(ROWS + BOXES, COLS + BOXES)]
        else:
            orientations = [(ALL_HOUSES, ALL_HOUSES)]

        for base_pool, cover_pool in orientations:
            valid_bases = []
            for h_idx, h in enumerate(base_pool):
                cells = frozenset(c for c in h if cands[c, d])
                if 2 <= len(cells) <= size + 2:
                    valid_bases.append((h_idx, cells))
            if len(valid_bases) < size:
                continue

            # cap pool size so 5..7-fish (Squirmbag/Whale/Leviathan) don't explode combinatorially
            max_comb_pool = 14 if size <= 4 else 11
            for combo in combinations(valid_bases[:max_comb_pool], size):
                base_cells = set().union(*(cells for _, cells in combo))
                if len(base_cells) < size:
                    continue
                if mutant or allow_boxes:
                    # keep base houses cell-disjoint for Franken/Mutant fish
                    if sum(len(cells) for _, cells in combo) != len(base_cells):
                        continue

                relevant_covers = []
                for c_idx, ch in enumerate(cover_pool):
                    ch_set = frozenset(ch)
                    if ch_set & base_cells:
                        if mutant or allow_boxes:
                            if any(ch_set == frozenset(base_pool[b_idx]) for b_idx, _ in combo):
                                continue
                        relevant_covers.append((c_idx, ch_set))

                if len(relevant_covers) < size:
                    continue

                for c_combo in combinations(relevant_covers[:max_comb_pool], size):
                    cover_cells = set().union(*(ch for _, ch in c_combo))
                    if (mutant or allow_boxes) and sum(len(ch) for _, ch in c_combo) != len(cover_cells):
                        continue

                    fins = base_cells - cover_cells
                    elim_zone = cover_cells - base_cells
                    if not elim_zone:
                        continue

                    if len(fins) == 0:
                        removed = False
                        for t in elim_zone:
                            if cands[t, d]:
                                cands[t, d] = False
                                removed = True
                        if removed:
                            return True, base_name
                    elif len(fins) <= 2 and finned_name is not None:
                        # finned eliminations must see every fin
                        fin_peers = set.intersection(*(PEERS[f] for f in fins))
                        targets = [t for t in (elim_zone & fin_peers) if cands[t, d]]
                        if targets:
                            for t in targets:
                                cands[t, d] = False
                            if not mutant and not allow_boxes and size == 2:
                                # Sashimi X-Wing: one base line has only 1 non-fin cell
                                for _, b_cells in combo:
                                    if len(b_cells - fins) == 1:
                                        return True, "Sashimi Fish"
                            return True, finned_name
    return False, None


def _check_kraken_fish(cands: np.ndarray) -> tuple[bool, str | None]:
    # Finned X-Wing where the fin chains via a strong link to hit a target
    for d in range(9):
        pairs = _get_conjugate_pairs(cands, d)
        strong_adj: dict[int, set[int]] = {}
        for u, v, _ in pairs:
            strong_adj.setdefault(u, set()).add(v)
            strong_adj.setdefault(v, set()).add(u)

        for r1, r2 in combinations(range(9), 2):
            c1s = [c for c in ROWS[r1] if cands[c, d]]
            c2s = [c for c in ROWS[r2] if cands[c, d]]
            if len(c1s) == 2 and len(c2s) == 3:
                base_cols = {c % 9 for c in c1s}
                fin_candidates = [c for c in c2s if (c % 9) not in base_cols]
                if len(fin_candidates) == 1 and len({c % 9 for c in c2s} - base_cols) == 1:
                    fin = fin_candidates[0]
                    for col in base_cols:
                        for r in range(9):
                            if r not in (r1, r2):
                                t = r * 9 + col
                                if cands[t, d]:
                                    # Kraken link: fin -> weak -> strong -> sees t
                                    for w_node in PEERS[fin]:
                                        if cands[w_node, d]:
                                            for s_node in strong_adj.get(w_node, ()):
                                                if t in PEERS[s_node]:
                                                    cands[t, d] = False
                                                    return True, "Kraken Fish"
    return False, None


def _check_broken_wing(cands: np.ndarray) -> tuple[bool, str | None]:
    # odd-length conjugate loop -> start can't hold d
    for d in range(9):
        pairs = _get_conjugate_pairs(cands, d)
        adj: dict[int, list[int]] = {}
        for u, v, _ in pairs:
            adj.setdefault(u, []).append(v)
            adj.setdefault(v, []).append(u)
        for start in adj:
            stack = [(nxt, [start, nxt]) for nxt in adj[start]]
            while stack:
                curr, path = stack.pop()
                if len(path) >= 5 and len(path) % 2 == 1 and start in PEERS[curr]:
                    cands[start, d] = False
                    return True, "Broken Wing"
                if len(path) >= 7:
                    continue
                for nxt in adj.get(curr, ()):
                    if nxt not in path:
                        stack.append((nxt, path + [nxt]))
    return False, None


def _check_bent_wings(cands: np.ndarray) -> tuple[bool, str | None]:
    bivalues = [c for c in range(81) if cands[c].sum() == 2]
    trivalues = [c for c in range(81) if cands[c].sum() == 3]
    quadvalues = [c for c in range(81) if cands[c].sum() == 4]

    # XY-Wing
    for pivot in bivalues:
        x, y = list(np.where(cands[pivot])[0])
        p_peers = [c for c in bivalues if c in PEERS[pivot]]
        for p1, p2 in combinations(p_peers, 2):
            d1, d2 = set(np.where(cands[p1])[0]), set(np.where(cands[p2])[0])
            if x in d1 and y in d2 and len(d1 & d2) == 1:
                z = next(iter(d1 & d2))
                if z != x and z != y:
                    removed = False
                    for t in PEERS[p1] & PEERS[p2]:
                        if t != pivot and cands[t, z]:
                            cands[t, z] = False
                            removed = True
                    if removed:
                        return True, "XY-Wing"

    # XYZ-Wing
    for pivot in trivalues:
        p_set = set(np.where(cands[pivot])[0])
        p_peers = [c for c in bivalues if c in PEERS[pivot] and set(np.where(cands[c])[0]).issubset(p_set)]
        for p1, p2 in combinations(p_peers, 2):
            d1, d2 = set(np.where(cands[p1])[0]), set(np.where(cands[p2])[0])
            if d1 | d2 == p_set and len(d1 & d2) == 1:
                z = next(iter(d1 & d2))
                removed = False
                for t in PEERS[pivot] & PEERS[p1] & PEERS[p2]:
                    if cands[t, z]:
                        cands[t, z] = False
                        removed = True
                if removed:
                    return True, "XYZ-Wing"

    # W-Wing
    for c1, c2 in combinations(bivalues, 2):
        if np.array_equal(cands[c1], cands[c2]) and c2 not in PEERS[c1]:
            x, y = list(np.where(cands[c1])[0])
            for link_d, elim_d in [(x, y), (y, x)]:
                for a, b, _ in _get_conjugate_pairs(cands, link_d):
                    if (a in PEERS[c1] and b in PEERS[c2]) or (b in PEERS[c1] and a in PEERS[c2]):
                        removed = False
                        for t in PEERS[c1] & PEERS[c2]:
                            if cands[t, elim_d]:
                                cands[t, elim_d] = False
                                removed = True
                        if removed:
                            return True, "W-Wing"

    # WXYZ-Wing: 4 cells spanning 4 digits where every non-z digit is restricted
    small_cells = [c for c in range(81) if 2 <= cands[c].sum() <= 4]
    for pivot in trivalues + quadvalues:
        p_set = set(np.where(cands[pivot])[0])
        p_peers = [c for c in small_cells if c in PEERS[pivot]]
        if len(p_peers) < 3:
            continue
        for wing in combinations(p_peers[:10], 3):
            cells = (pivot,) + wing
            union_d = set().union(*(set(np.where(cands[c])[0]) for c in cells))
            if len(union_d) != 4:
                continue
            for z in union_d:
                z_cells = [c for c in cells if cands[c, z]]
                if len(z_cells) < 2:
                    continue
                other_ok = True
                for d in union_d - {z}:
                    d_cells = [c for c in cells if cands[c, d]]
                    if not all(b in PEERS[a] for a, b in combinations(d_cells, 2)):
                        other_ok = False
                        break
                if other_ok:
                    common_peers = set.intersection(*(PEERS[c] for c in z_cells)) - set(cells)
                    removed = False
                    for t in common_peers:
                        if cands[t, z]:
                            cands[t, z] = False
                            removed = True
                    if removed:
                        return True, "WXYZ-Wing"
    return False, None


def _check_uniqueness_family(board: np.ndarray, cands: np.ndarray) -> tuple[bool, str | None]:
    for r1, r2 in combinations(range(9), 2):
        for c1, c2 in combinations(range(9), 2):
            corners = [r1 * 9 + c1, r1 * 9 + c2, r2 * 9 + c1, r2 * 9 + c2]
            if len({CELL_BOX[idx] for idx in corners}) != 2:
                continue

            # Avoidable Rectangle (2 placed, 2 empty corners)
            solved_c = [idx for idx in corners if board[idx] > 0]
            unsolved_c = [idx for idx in corners if board[idx] == 0]
            if len(solved_c) == 2 and len(unsolved_c) == 2:
                s1, s2 = solved_c
                u1, u2 = unsolved_c
                if (s1 // 9 != s2 // 9) and (s1 % 9 != s2 % 9):
                    d1, d2 = int(board[s1]) - 1, int(board[s2]) - 1
                    if cands[u1, d2] and cands[u2, d1]:
                        if cands[u1].sum() == 2 and cands[u1, d1]:
                            cands[u2, d1] = False
                            return True, "Avoidable Rectangle"
                        if cands[u2].sum() == 2 and cands[u2, d2]:
                            cands[u1, d2] = False
                            return True, "Avoidable Rectangle"

            if unsolved_c != corners:
                continue

            # UR Type 1
            bival = [idx for idx in corners if cands[idx].sum() == 2]
            if len(bival) == 3 and np.array_equal(cands[bival[0]], cands[bival[1]]) and np.array_equal(cands[bival[0]], cands[bival[2]]):
                roof = next(idx for idx in corners if idx not in bival)
                pair_d = np.where(cands[bival[0]])[0]
                if all(cands[roof, d] for d in pair_d) and cands[roof].sum() > 2:
                    for d in pair_d:
                        cands[roof, d] = False
                    return True, "Unique Rectangle"

            # UR Type 2
            if len(bival) == 2 and np.array_equal(cands[bival[0]], cands[bival[1]]):
                pair_set = set(np.where(cands[bival[0]])[0])
                roofs = [idx for idx in corners if idx not in bival]
                r0_set, r1_set = set(np.where(cands[roofs[0]])[0]), set(np.where(cands[roofs[1]])[0])
                if pair_set.issubset(r0_set) and r0_set == r1_set and len(r0_set) == 3:
                    extra_d = next(iter(r0_set - pair_set))
                    removed = False
                    for t in PEERS[roofs[0]] & PEERS[roofs[1]]:
                        if t not in corners and cands[t, extra_d]:
                            cands[t, extra_d] = False
                            removed = True
                    if removed:
                        return True, "Unique Rectangle"

            # Hidden UR: diagonal bivalue floor + d_a locked along both houses of roof
            if len(bival) == 2 and np.array_equal(cands[bival[0]], cands[bival[1]]):
                b0, b1 = bival
                if (b0 // 9 != b1 // 9) and (b0 % 9 != b1 % 9):
                    d_a, d_b = list(np.where(cands[b0])[0])
                    roofs = [idx for idx in corners if idx not in bival]
                    if all(cands[rf, d_a] and cands[rf, d_b] for rf in roofs):
                        rf0 = roofs[0]
                        row_a = [c for c in ROWS[rf0 // 9] if cands[c, d_a]]
                        col_a = [c for c in COLS[rf0 % 9] if cands[c, d_a]]
                        if len(row_a) == 2 and len(col_a) == 2:
                            cands[rf0, d_b] = False
                            return True, "Hidden Unique Rectangle"

    # Extended UR (3x2 across 2 bands/stacks)
    for r1, r2 in combinations(range(9), 2):
        for c_trip in combinations(range(9), 3):
            if len({c // 3 for c in c_trip}) != 1:
                continue
            cells = [r * 9 + c for r in (r1, r2) for c in c_trip]
            if any(board[idx] > 0 for idx in cells):
                continue
            union_d = set().union(*(set(np.where(cands[idx])[0]) for idx in cells))
            if len(union_d) == 4:
                for sixth in cells:
                    others = [idx for idx in cells if idx != sixth]
                    other_u = set().union(*(set(np.where(cands[idx])[0]) for idx in others))
                    if len(other_u) == 3 and other_u.issubset(set(np.where(cands[sixth])[0])):
                        for d in other_u:
                            cands[sixth, d] = False
                        return True, "Extended Unique Rectangle"

    bivalues = [c for c in range(81) if cands[c].sum() == 2]
    pair_groups: dict[tuple[int, int], list[int]] = {}
    for c in bivalues:
        ds = tuple(np.where(cands[c])[0])
        pair_groups.setdefault((int(ds[0]), int(ds[1])), []).append(c)

    for (d1, d2), cells in pair_groups.items():
        if len(cells) < 5:
            continue
        # Bivalue Oddagon
        for start in cells:
            stack = [(nxt, [start, nxt]) for nxt in cells if nxt in PEERS[start]]
            while stack:
                curr, path = stack.pop()
                if len(path) >= 5 and len(path) % 2 == 1 and start in PEERS[curr]:
                    removed = False
                    for t in PEERS[start] & PEERS[curr]:
                        if t not in path:
                            for d in (d1, d2):
                                if cands[t, d]:
                                    cands[t, d] = False
                                    removed = True
                    if removed:
                        return True, "Bivalue Oddagon"
                if len(path) >= 7:
                    continue
                for nxt in cells:
                    if nxt not in path and nxt in PEERS[curr]:
                        stack.append((nxt, path + [nxt]))

        # Unique Loop (6-cell deadly loop; every touching house must hit 0 or 2 cells)
        if len(cells) >= 5:
            for c_sub in combinations(cells[:10], 5):
                for roof in range(81):
                    if roof not in c_sub and cands[roof, d1] and cands[roof, d2] and cands[roof].sum() > 2:
                        loop_set = list(c_sub) + [roof]
                        if all(sum(1 for x in loop_set if x in h) in (0, 2) for h in ALL_HOUSES):
                            cands[roof, d1] = False
                            cands[roof, d2] = False
                            return True, "Unique Loop"

    # BUG+1
    unsolved = [c for c in range(81) if cands[c].sum() >= 2]
    trivalues = [c for c in unsolved if cands[c].sum() == 3]
    if len(trivalues) == 1 and len(trivalues) + sum(1 for c in unsolved if cands[c].sum() == 2) == len(unsolved):
        bug_cell = trivalues[0]
        r_house = ROWS[bug_cell // 9]
        for d in np.where(cands[bug_cell])[0]:
            if sum(1 for c in r_house if cands[c, d]) == 3:
                for other_d in np.where(cands[bug_cell])[0]:
                    if other_d != d:
                        cands[bug_cell, other_d] = False
                return True, "BUG+1"

    # Tridagon (12 cells across 4 chute boxes; 11 hold 3 digits, 12th guard drops them)
    for b_pair in [(0, 1, 3, 4), (1, 2, 4, 5), (3, 4, 6, 7), (4, 5, 7, 8)]:
        chute_cells = [c for b in b_pair for c in BOXES[b] if board[c] == 0]
        if len(chute_cells) == 12:
            trid_digits = set().union(*(set(np.where(cands[c])[0]) for c in chute_cells))
            if len(trid_digits) == 4:
                for guard in chute_cells:
                    others = [c for c in chute_cells if c != guard]
                    u3 = set().union(*(set(np.where(cands[c])[0]) for c in others))
                    if len(u3) == 3 and u3.issubset(set(np.where(cands[guard])[0])):
                        for d in u3:
                            cands[guard, d] = False
                        return True, "Tridagon"

    # Unavoidable Sets (3 placed corners of a deadly rectangle -> 4th can't complete it)
    for r1, r2 in combinations(range(9), 2):
        for c1, c2 in combinations(range(9), 2):
            corners = [r1 * 9 + c1, r1 * 9 + c2, r2 * 9 + c1, r2 * 9 + c2]
            if len({CELL_BOX[idx] for idx in corners}) == 2:
                placed = [idx for idx in corners if board[idx] > 0]
                empty = [idx for idx in corners if board[idx] == 0]
                if len(placed) == 3 and len(empty) == 1:
                    vals = [int(board[idx]) - 1 for idx in placed]
                    for v in set(vals):
                        if vals.count(v) == 2:
                            other_v = next(x for x in vals if x != v)
                            if cands[empty[0], other_v]:
                                cands[empty[0], other_v] = False
                                return True, "Unavoidable Sets"

    return False, None


def _find_all_als(cands: np.ndarray, max_size: int = 4) -> list[ALS]:
    als_list: list[ALS] = []
    seen: set[tuple[int, ...]] = set()
    for h_idx, house in enumerate(ALL_HOUSES):
        empties = [c for c in house if cands[c].sum() >= 2]
        for k in range(1, min(max_size, len(empties)) + 1):
            for comb in combinations(empties, k):
                if comb in seen:
                    continue
                union_d = frozenset(int(d) for d in np.where(np.any(cands[list(comb)], axis=0))[0])
                if len(union_d) == k + 1:
                    seen.add(comb)
                    als_list.append(ALS(comb, union_d, h_idx))
    return als_list


def _check_als_family(cands: np.ndarray) -> tuple[bool, str | None]:
    als_list = _find_all_als(cands, max_size=4)
    if len(als_list) < 2:
        return False, None

    # restricted common candidates (RCC) between disjoint ALSes
    rcc_map: dict[tuple[int, int], list[int]] = {}
    for i, j in combinations(range(len(als_list)), 2):
        a, b = als_list[i], als_list[j]
        if set(a.cells) & set(b.cells):
            continue
        shared = a.digits & b.digits
        rccs = []
        for x in shared:
            ax = [c for c in a.cells if cands[c, x]]
            bx = [c for c in b.cells if cands[c, x]]
            if ax and bx and all(cb in PEERS[ca] for ca in ax for cb in bx):
                rccs.append(x)
        if rccs:
            rcc_map[(i, j)] = rccs
            rcc_map[(j, i)] = rccs

    # Doubly Linked ALS-XZ & ALS-XZ
    for (i, j), rccs in list(rcc_map.items()):
        if i > j:
            continue
        a, b = als_list[i], als_list[j]
        if len(rccs) >= 2:
            # 2 RCCs lock both sets, so remaining shared digits drop from common peers
            x, z = rccs[0], rccs[1]
            removed = False
            for d in (a.digits & b.digits) - {x, z}:
                ac = [c for c in a.cells if cands[c, d]]
                bc = [c for c in b.cells if cands[c, d]]
                for t in set.intersection(*(PEERS[c] for c in ac + bc)):
                    if t not in a.cells and t not in b.cells and cands[t, d]:
                        cands[t, d] = False
                        removed = True
            if removed:
                return True, "Doubly Linked ALS-XZ"

        if len(rccs) == 1:
            x = rccs[0]
            for z in (a.digits & b.digits) - {x}:
                ac = [c for c in a.cells if cands[c, z]]
                bc = [c for c in b.cells if cands[c, z]]
                for t in set.intersection(*(PEERS[c] for c in ac + bc)):
                    if t not in a.cells and t not in b.cells and cands[t, z]:
                        cands[t, z] = False
                        return True, "ALS-XZ"

    # ALS-XY-Wing: A-C linked on X, B-C linked on Y -> eliminate shared Z
    for c_idx in range(len(als_list)):
        neighbors = [n for (u, n) in rcc_map if u == c_idx]
        for a_idx, b_idx in combinations(neighbors, 2):
            a, b, c = als_list[a_idx], als_list[b_idx], als_list[c_idx]
            if set(a.cells) & set(b.cells):
                continue
            for x in rcc_map[(a_idx, c_idx)]:
                for y in rcc_map[(b_idx, c_idx)]:
                    if x == y:
                        continue
                    for z in (a.digits & b.digits) - {x, y}:
                        ac = [cell for cell in a.cells if cands[cell, z]]
                        bc = [cell for cell in b.cells if cands[cell, z]]
                        for t in set.intersection(*(PEERS[cell] for cell in ac + bc)):
                            if t not in a.cells and t not in b.cells and t not in c.cells and cands[t, z]:
                                cands[t, z] = False
                                return True, "ALS-XY-Wing"

    # 4-ALS chain
    for start in range(min(len(als_list), 25)):
        for n1 in [n for (u, n) in rcc_map if u == start]:
            for n2 in [n for (u, n) in rcc_map if u == n1 and n != start]:
                for end in [n for (u, n) in rcc_map if u == n2 and n not in (start, n1)]:
                    a, b = als_list[start], als_list[end]
                    if set(a.cells) & set(b.cells):
                        continue
                    r1 = rcc_map[(start, n1)][0]
                    r3 = rcc_map[(n2, end)][0]
                    for z in (a.digits & b.digits) - {r1, r3}:
                        ac = [cell for cell in a.cells if cands[cell, z]]
                        bc = [cell for cell in b.cells if cands[cell, z]]
                        for t in set.intersection(*(PEERS[cell] for cell in ac + bc)):
                            if t not in a.cells and t not in b.cells and cands[t, z]:
                                cands[t, z] = False
                                return True, "ALS Chain"

    # Death Blossom: stem cell + disjoint petal ALSes sharing Z
    for stem in range(81):
        s_digits = list(np.where(cands[stem])[0])
        if not (2 <= len(s_digits) <= 3):
            continue
        petals_by_d: dict[int, list[ALS]] = {}
        ok = True
        for d in s_digits:
            matching = [
                a for a in als_list
                if stem not in a.cells and d in a.digits and all(stem in PEERS[c] for c in a.cells if cands[c, d])
            ]
            if not matching:
                ok = False
                break
            petals_by_d[int(d)] = matching[:5]
        if not ok:
            continue
        for combo in product(*(petals_by_d[int(d)] for d in s_digits)):
            if len(set().union(*(set(a.cells) for a in combo))) != sum(len(a.cells) for a in combo):
                continue
            common_z = set.intersection(*(set(a.digits) for a in combo)) - set(int(d) for d in s_digits)
            for z in common_z:
                z_cells = [c for a in combo for c in a.cells if cands[c, z]]
                for t in set.intersection(*(PEERS[c] for c in z_cells)):
                    if t != stem and all(t not in a.cells for a in combo) and cands[t, z]:
                        cands[t, z] = False
                        return True, "Death Blossom"

    return False, None


def _check_sue_de_coq_and_alc(cands: np.ndarray) -> tuple[bool, str | None]:
    for b_idx, box in enumerate(BOXES):
        for line in [ROWS[r] for r in range((b_idx // 3) * 3, (b_idx // 3) * 3 + 3)] + [
            COLS[c] for c in range((b_idx % 3) * 3, (b_idx % 3) * 3 + 3)
        ]:
            inter = [c for c in box if c in line and cands[c].sum() >= 2]
            if len(inter) < 2:
                continue
            inter_d = set().union(*(set(np.where(cands[c])[0]) for c in inter))
            box_only = [c for c in box if c not in line and cands[c].sum() >= 2]
            line_only = [c for c in line if c not in box and cands[c].sum() >= 2]

            # Almost Locked Candidates
            for b_sub in combinations(box_only, 1):
                u_d = inter_d | set(np.where(cands[b_sub[0]])[0])
                if len(u_d) == len(inter) + 1:
                    removed = False
                    for t in line_only:
                        for d in u_d:
                            if cands[t, d]:
                                cands[t, d] = False
                                removed = True
                    if removed:
                        return True, "Almost Locked Candidates"

            # Sue de Coq: split intersection candidates across a box ALS and a line ALS
            if len(inter_d) >= len(inter) + 2:
                for b_k in range(1, min(3, len(box_only)) + 1):
                    for b_cells in combinations(box_only, b_k):
                        b_d = set().union(*(set(np.where(cands[c])[0]) for c in b_cells))
                        if not b_d.issubset(inter_d) or len(b_d) != b_k + 1:
                            continue
                        for l_k in range(1, min(3, len(line_only)) + 1):
                            for l_cells in combinations(line_only, l_k):
                                l_d = set().union(*(set(np.where(cands[c])[0]) for c in l_cells))
                                if not l_d.issubset(inter_d) or len(l_d) != l_k + 1:
                                    continue
                                if not (b_d & l_d) and (b_d | l_d) == inter_d and len(inter_d) == len(inter) + b_k + l_k:
                                    removed = False
                                    for t in box_only:
                                        if t not in b_cells:
                                            for d in b_d:
                                                if cands[t, d]:
                                                    cands[t, d] = False
                                                    removed = True
                                    for t in line_only:
                                        if t not in l_cells:
                                            for d in l_d:
                                                if cands[t, d]:
                                                    cands[t, d] = False
                                                    removed = True
                                    if removed:
                                        return True, "Sue de Coq"
    return False, None


def _check_sk_loop_and_msls(cands: np.ndarray) -> tuple[bool, str | None]:
    # SK Loop on 4 cross-intersection boxes
    for r1, r2 in [(0, 3), (0, 6), (3, 6), (1, 4), (1, 7), (4, 7), (2, 5), (2, 8), (5, 8)]:
        for c1, c2 in [(0, 3), (0, 6), (3, 6), (1, 4), (1, 7), (4, 7), (2, 5), (2, 8), (5, 8)]:
            b_tl = (r1 // 3) * 3 + (c1 // 3)
            b_tr = (r1 // 3) * 3 + (c2 // 3)
            b_br = (r2 // 3) * 3 + (c2 // 3)
            b_bl = (r2 // 3) * 3 + (c1 // 3)
            loop_cells = (
                [c for c in BOXES[b_tl] if c // 9 == r1 and c % 9 != c1]
                + [c for c in BOXES[b_tr] if c // 9 == r1 and c % 9 != c2]
                + [c for c in BOXES[b_tr] if c % 9 == c2 and c // 9 != r1]
                + [c for c in BOXES[b_br] if c % 9 == c2 and c // 9 != r2]
                + [c for c in BOXES[b_br] if c // 9 == r2 and c % 9 != c2]
                + [c for c in BOXES[b_bl] if c // 9 == r2 and c % 9 != c1]
                + [c for c in BOXES[b_bl] if c % 9 == c1 and c // 9 != r2]
                + [c for c in BOXES[b_tl] if c % 9 == c1 and c // 9 != r1]
            )
            if len(loop_cells) == 16 and all(cands[c].sum() >= 2 for c in loop_cells):
                sectors = [ROWS[r1], ROWS[r2], COLS[c1], COLS[c2], BOXES[b_tl], BOXES[b_tr], BOXES[b_br], BOXES[b_bl]]
                if sum(int(cands[c].sum()) for c in loop_cells) == 32:
                    removed = False
                    for sec in sectors:
                        sec_loop = [c for c in sec if c in loop_cells]
                        locked_d = set().union(*(set(np.where(cands[c])[0]) for c in sec_loop))
                        if len(locked_d) == len(sec_loop):
                            for t in sec:
                                if t not in loop_cells:
                                    for d in locked_d:
                                        if cands[t, d]:
                                            cands[t, d] = False
                                            removed = True
                    if removed:
                        return True, "SK Loop"

    # Multi-Sector Locked Sets
    for r_trip in combinations(range(9), 2):
        for c_trip in combinations(range(9), 2):
            cells = [r * 9 + c for r in r_trip for c in c_trip if cands[r * 9 + c].sum() >= 2]
            if len(cells) == 4:
                u_d = set().union(*(set(np.where(cands[c])[0]) for c in cells))
                if len(u_d) == 4:
                    removed = False
                    for h in [ROWS[r] for r in r_trip] + [COLS[c] for c in c_trip]:
                        for t in h:
                            if t not in cells:
                                for d in u_d:
                                    if cands[t, d]:
                                        cands[t, d] = False
                                        removed = True
                    if removed:
                        return True, "Multi-Sector Locked Sets"
    return False, None


def _check_remote_pairs_and_chute(cands: np.ndarray) -> tuple[bool, str | None]:
    bivalues = [c for c in range(81) if cands[c].sum() == 2]
    pair_groups: dict[tuple[int, int], list[int]] = {}
    for c in bivalues:
        ds = tuple(np.where(cands[c])[0])
        pair_groups.setdefault((int(ds[0]), int(ds[1])), []).append(c)

    for (d1, d2), cells in pair_groups.items():
        if len(cells) < 4:
            continue
        # Chute Remote Pairs
        for c1, c2 in combinations(cells, 2):
            if c2 in PEERS[c1]:
                continue
            r1, col1 = divmod(c1, 9)
            r2, col2 = divmod(c2, 9)
            if r1 // 3 == r2 // 3:  # horizontal chute
                b3 = (r1 // 3) * 3 + (3 - (col1 // 3) - (col2 // 3))
                third_row = next(r for r in range((r1 // 3) * 3, (r1 // 3) * 3 + 3) if r not in (r1, r2))
                third_cells = [c for c in BOXES[b3] if c // 9 == third_row]
                for absent_d, present_d in [(d1, d2), (d2, d1)]:
                    if not any(cands[c, absent_d] for c in third_cells):
                        removed = False
                        for t in PEERS[c1] & PEERS[c2]:
                            if cands[t, present_d]:
                                cands[t, present_d] = False
                                removed = True
                        if removed:
                            return True, "Chute Remote Pairs"

        # Remote Pairs (even-length chain >= 4)
        for start in cells:
            visited = {start: 0}
            q = deque([start])
            while q:
                curr = q.popleft()
                dist = visited[curr]
                if dist >= 3 and dist % 2 == 1:
                    removed = False
                    for t in PEERS[start] & PEERS[curr]:
                        if t not in visited:
                            for d in (d1, d2):
                                if cands[t, d]:
                                    cands[t, d] = False
                                    removed = True
                    if removed:
                        return True, "Remote Pairs"
                for nxt in cells:
                    if nxt not in visited and nxt in PEERS[curr]:
                        visited[nxt] = dist + 1
                        q.append(nxt)
    return False, None


def _check_xy_chain_and_aic(cands: np.ndarray) -> tuple[bool, str | None]:
    strong: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for cell in range(81):
        ds = list(np.where(cands[cell])[0])
        if len(ds) == 2:
            u, v = (cell, int(ds[0])), (cell, int(ds[1]))
            strong.setdefault(u, []).append(v)
            strong.setdefault(v, []).append(u)

    for d in range(9):
        for c1, c2, _ in _get_conjugate_pairs(cands, d):
            u, v = (c1, d), (c2, d)
            strong.setdefault(u, []).append(v)
            strong.setdefault(v, []).append(u)

    def weak_neighbors(node: tuple[int, int]) -> list[tuple[int, int]]:
        cell, d = node
        res = [(cell, int(d2)) for d2 in np.where(cands[cell])[0] if d2 != d and (cell, int(d2)) in strong]
        for p in PEERS[cell]:
            if cands[p, d] and (p, d) in strong:
                res.append((p, d))
        return res

    # cap DFS at 6 strong links (path length 8) and first 90 start nodes
    for start in list(strong.keys())[:90]:
        stack = [(nxt, False, [start, nxt]) for nxt in strong[start]]
        while stack:
            curr, need_strong, path = stack.pop()
            if len(path) >= 4 and not need_strong:
                s_cell, s_d = start
                e_cell, e_d = curr
                if s_d == e_d and s_cell != e_cell:
                    removed = False
                    for t in PEERS[s_cell] & PEERS[e_cell]:
                        if cands[t, s_d]:
                            cands[t, s_d] = False
                            removed = True
                    if removed:
                        is_xy = all(path[k][0] == path[k + 1][0] for k in range(0, len(path), 2))
                        return True, ("XY-Chain" if is_xy else "Alternating Inference Chains")
                elif s_cell == e_cell and s_d != e_d:
                    # loop back on start cell -> kill any other candidate in s_cell
                    removed = False
                    for other_d in range(9):
                        if other_d not in (s_d, e_d) and cands[s_cell, other_d]:
                            cands[s_cell, other_d] = False
                            removed = True
                    if removed:
                        return True, "Alternating Inference Chains"

            if len(path) >= 8:
                continue

            if need_strong:
                for nxt in strong.get(curr, ()):
                    if nxt not in path:
                        stack.append((nxt, False, path + [nxt]))
            else:
                for nxt in weak_neighbors(curr):
                    if nxt not in path:
                        stack.append((nxt, True, path + [nxt]))
    return False, None


def _check_aligned_exclusion(cands: np.ndarray) -> tuple[bool, str | None]:
    small = [c for c in range(81) if 2 <= cands[c].sum() <= 3]
    # APE
    for house in ALL_HOUSES:
        h_cells = [c for c in house if 2 <= cands[c].sum() <= 3]
        for c1, c2 in combinations(h_cells, 2):
            d1s = list(np.where(cands[c1])[0])
            d2s = list(np.where(cands[c2])[0])
            bival_peers = [p for p in (PEERS[c1] & PEERS[c2]) if cands[p].sum() == 2]
            if not bival_peers:
                continue
            valid_pairs = []
            for a in d1s:
                for b in d2s:
                    if a == b:
                        continue
                    # reject (a, b) if it empties any shared bivalue peer
                    wiped = any(set(np.where(cands[p])[0]).issubset({a, b}) for p in bival_peers)
                    if not wiped:
                        valid_pairs.append((a, b))
            if valid_pairs:
                allowed_1 = {a for a, _ in valid_pairs}
                for a in d1s:
                    if a not in allowed_1:
                        cands[c1, a] = False
                        return True, "Aligned Pair Exclusion"

        # ATE
        if len(h_cells) >= 3:
            for c1, c2, c3 in combinations(h_cells[:6], 3):
                d1s = list(np.where(cands[c1])[0])
                d2s = list(np.where(cands[c2])[0])
                d3s = list(np.where(cands[c3])[0])
                bival_peers = [p for p in (PEERS[c1] & PEERS[c2] & PEERS[c3]) if cands[p].sum() == 2]
                if not bival_peers:
                    continue
                valid_trips = []
                for a, b, c_val in product(d1s, d2s, d3s):
                    if len({a, b, c_val}) < 3:
                        continue
                    if not any(set(np.where(cands[p])[0]).issubset({a, b, c_val}) for p in bival_peers):
                        valid_trips.append((a, b, c_val))
                if valid_trips:
                    allowed_1 = {t[0] for t in valid_trips}
                    for a in d1s:
                        if a not in allowed_1:
                            cands[c1, a] = False
                            return True, "Aligned Triple Exclusion"
    return False, None


def _propagate_singles(cands_sim: np.ndarray) -> bool:
    # single-step propagation helper for forcing chains; False = contradiction
    changed = True
    while changed:
        changed = False
        for c in range(81):
            cnt = int(cands_sim[c].sum())
            if cnt == 0:
                return False
            if cnt == 1:
                d = int(np.where(cands_sim[c])[0][0])
                for p in PEERS[c]:
                    if cands_sim[p, d]:
                        cands_sim[p, d] = False
                        changed = True
        for h in ALL_HOUSES:
            for d in range(9):
                places = [c for c in h if cands_sim[c, d]]
                if len(places) == 0:
                    return False
                if len(places) == 1 and cands_sim[places[0]].sum() > 1:
                    cands_sim[places[0], :] = False
                    cands_sim[places[0], d] = True
                    changed = True
    return True


def _check_forcing_chains_and_nets(cands: np.ndarray) -> tuple[bool, str | None]:
    bivalues = [c for c in range(81) if cands[c].sum() == 2]
    for cell in bivalues[:18]:
        d1, d2 = list(np.where(cands[cell])[0])
        sim1, sim2 = cands.copy(), cands.copy()
        sim1[cell, :] = False
        sim1[cell, d1] = True
        sim2[cell, :] = False
        sim2[cell, d2] = True

        ok1 = _propagate_singles(sim1)
        ok2 = _propagate_singles(sim2)
        if not ok1:
            cands[cell, d1] = False
            return True, "Forcing Nets"
        if not ok2:
            cands[cell, d2] = False
            return True, "Forcing Nets"

        # if both branches kill the same candidate, it's impossible
        both_elim = cands & (~sim1) & (~sim2)
        if both_elim.any():
            t, td = np.argwhere(both_elim)[0]
            cands[int(t), int(td)] = False
            return True, "Forcing Chains"
    return False, None


def _check_geometric_and_pom(board: np.ndarray, cands: np.ndarray) -> tuple[bool, str | None]:
    # Gurth's Theorem: diagonal values fix sigma(d) = d on transpose-symmetric clue grids
    if np.array_equal(board.reshape(9, 9) > 0, (board.reshape(9, 9) > 0).T):
        diag_vals = [int(board[i * 9 + i]) for i in range(9) if board[i * 9 + i] > 0]
        if len(diag_vals) == len(set(diag_vals)):
            for r in range(9):
                for c in range(r + 1, 9):
                    u, v = r * 9 + c, c * 9 + r
                    if board[u] > 0 and board[v] == 0 and int(board[u]) in diag_vals:
                        d = int(board[u]) - 1
                        if cands[v, d] and cands[v].sum() > 1:
                            cands[v, :] = False
                            cands[v, d] = True
                            return True, "Gurth's Theorem"

    # Phistomefel Ring: 16 ring cells carry the same multiset as the 16 corner cells
    corner_cells = [c for box4 in PHISTOMEFEL_CORNERS for c in box4]
    if all(board[c] > 0 for c in corner_cells):
        corner_counts = {d: sum(1 for c in corner_cells if board[c] == d + 1) for d in range(9)}
        for d, req in corner_counts.items():
            ring_possible = [c for c in PHISTOMEFEL_RING if board[c] == d + 1 or cands[c, d]]
            if len(ring_possible) == req:
                removed = False
                for c in ring_possible:
                    if board[c] == 0 and cands[c].sum() > 1:
                        cands[c, :] = False
                        cands[c, d] = True
                        removed = True
                if removed:
                    return True, "Phistomefel Ring"

    # Fireworks
    for b_idx, box in enumerate(BOXES):
        for r in range((b_idx // 3) * 3, (b_idx // 3) * 3 + 3):
            for col in range((b_idx % 3) * 3, (b_idx % 3) * 3 + 3):
                p_center = r * 9 + col
                p_row = [c for c in ROWS[r] if c not in box and cands[c].sum() >= 2]
                p_col = [c for c in COLS[col] if c not in box and cands[c].sum() >= 2]
                if board[p_center] == 0 and len(p_row) == 1 and len(p_col) == 1:
                    tri = [p_center, p_row[0], p_col[0]]
                    outside = [c for c in (set(box) | set(ROWS[r]) | set(COLS[col])) if c not in tri]
                    fw_digits = [
                        d for d in range(9)
                        if all(cands[c, d] for c in tri) and not any(cands[c, d] for c in outside)
                    ]
                    if len(fw_digits) == 3:
                        removed = False
                        for c in tri:
                            for d in range(9):
                                if d not in fw_digits and cands[c, d]:
                                    cands[c, d] = False
                                    removed = True
                        if removed:
                            return True, "Fireworks"

    # Pattern Overlay Method (POM): skip when search tree exceeds 2500 templates
    for d in range(9):
        row_opts = [[c % 9 for c in ROWS[r] if cands[c, d]] for r in range(9)]
        if any(len(opts) == 0 for opts in row_opts):
            continue
        est_size = 1
        for opts in row_opts:
            est_size *= len(opts)
        if est_size > 2500:
            continue

        valid_masks = np.zeros(81, dtype=bool)
        def _dfs_pom(r: int, used_cols: int, used_boxes: int, current_cells: list[int]) -> None:
            if r == 9:
                for idx in current_cells:
                    valid_masks[idx] = True
                return
            for col in row_opts[r]:
                box_bit = 1 << ((r // 3) * 3 + (col // 3))
                col_bit = 1 << col
                if not (used_cols & col_bit) and not (used_boxes & box_bit):
                    _dfs_pom(r + 1, used_cols | col_bit, used_boxes | box_bit, current_cells + [r * 9 + col])

        _dfs_pom(0, 0, 0, [])
        if valid_masks.any():
            removed = False
            for idx in range(81):
                if cands[idx, d] and not valid_masks[idx]:
                    cands[idx, d] = False
                    removed = True
            if removed:
                return True, "Pattern Overlay Method"

    return False, None


def apply_candidate_eliminations(cands: np.ndarray, board: np.ndarray | None = None) -> tuple[bool, str | None]:
    """Run one logical elimination step in increasing difficulty order."""
    # Reconstruct placed digits from singletons if caller didn't pass the board
    if board is None:
        board = np.zeros(81, dtype=np.int64)
        for i in range(81):
            if cands[i].sum() == 1:
                board[i] = int(np.where(cands[i])[0][0]) + 1

    # basic
    for fn in [
        lambda: _check_pointing_pairs(cands),
        lambda: _check_box_line_reduction(cands),
        lambda: _check_naked_subset(cands, 2, "Naked Pair"),
        lambda: _check_hidden_subset(cands, 2, "Hidden Pair"),
        lambda: _check_naked_subset(cands, 3, "Naked Triple"),
    ]:
        ok, name = fn()
        if ok:
            return True, name

    # intermediate
    for fn in [
        lambda: _check_hidden_subset(cands, 3, "Hidden Triple"),
        lambda: _check_naked_subset(cands, 4, "Naked Quad"),
        lambda: _check_hidden_subset(cands, 4, "Hidden Quad"),
        lambda: _check_skyscraper(cands),
        lambda: _check_two_string_kite(cands),
    ]:
        ok, name = fn()
        if ok:
            return True, name

    # advanced
    for fn in [
        lambda: _check_fish_family(cands, 2, "X-Wing", "Finned X-Wing"),
        lambda: _check_empty_rectangle(cands),
        lambda: _check_bent_wings(cands),
        lambda: _check_remote_pairs_and_chute(cands),
        lambda: _check_turbot_fish(cands),
        lambda: _check_simple_and_multi_colouring(cands),
        lambda: _check_x_chain_and_cycles(cands),
        lambda: _check_3d_medusa(cands),
        lambda: _check_grouped_x_cycles(cands),
        lambda: _check_fish_family(cands, 3, "Swordfish", "Finned Swordfish"),
        lambda: _check_naked_subset(cands, 5, "Naked/Hidden Quintuples"),
        lambda: _check_hidden_subset(cands, 5, "Naked/Hidden Quintuples"),
        lambda: _check_sue_de_coq_and_alc(cands),
        lambda: _check_uniqueness_family(board, cands),
        lambda: _check_geometric_and_pom(board, cands),
    ]:
        ok, name = fn()
        if ok:
            return True, name

    # expert
    for fn in [
        lambda: _check_fish_family(cands, 4, "Jellyfish", "Finned Jellyfish"),
        lambda: _check_fish_family(cands, 3, "Franken Fish", "Franken Fish", allow_boxes=True),
        lambda: _check_fish_family(cands, 3, "Mutant Fish", "Mutant Fish", mutant=True),
        lambda: _check_fish_family(cands, 5, "Squirmbag"),
        lambda: _check_kraken_fish(cands),
        lambda: _check_broken_wing(cands),
        lambda: _check_als_family(cands),
        lambda: _check_sk_loop_and_msls(cands),
        lambda: _check_xy_chain_and_aic(cands),
        lambda: _check_aligned_exclusion(cands),
        lambda: _check_fish_family(cands, 6, "Whale"),
        lambda: _check_fish_family(cands, 7, "Leviathan"),
        lambda: _check_forcing_chains_and_nets(cands),
    ]:
        ok, name = fn()
        if ok:
            return True, name

    return False, None