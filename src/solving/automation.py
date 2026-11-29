import ctypes
import os
import shutil
import subprocess
import time
from src.solving.solver import SolveStep


def _score_sequence(
    seq: list[int],
    clues: list[int],
    solved: list[int],
    start_r: int = 0,
    start_c: int = 0,
) -> tuple[float, int, int]:
    row_cnt = [0] * 9
    col_cnt = [0] * 9
    box_cnt = [0] * 9
    for idx, val in enumerate(clues):
        if val > 0:
            r, c = divmod(idx, 9)
            row_cnt[r] += 1
            col_cnt[c] += 1
            box_cnt[(r // 3) * 3 + (c // 3)] += 1

    total_arrows = 0
    early_house_score = 0.0
    total_completed = 0
    curr_r, curr_c = start_r, start_c
    n = len(seq)

    for step_i, idx in enumerate(seq):
        r, c = divmod(idx, 9)
        b = (r // 3) * 3 + (c // 3)
        dist = abs(r - curr_r) + abs(c - curr_c)
        total_arrows += dist

        row_cnt[r] += 1
        col_cnt[c] += 1
        box_cnt[b] += 1

        completed = (
            int(row_cnt[r] == 9)
            + int(col_cnt[c] == 9)
            + int(box_cnt[b] == 9)
        )
        if completed > 0:
            total_completed += completed
            # reward closing houses earlier in the tour while keeping arrow distance low
            time_weight = 1.0 + 0.65 * ((n - step_i) / max(1, n))
            early_house_score += (completed ** 1.35) * 45.0 * time_weight

        curr_r, curr_c = r, c

    objective = early_house_score - (total_arrows * 14.0)
    return objective, total_arrows, total_completed


def build_max_score_order(
    clues: list[int],
    solved: list[int],
    trace: list[SolveStep] | None = None,
    beam_width: int = 24,
) -> list[tuple[int, int, int, str, str]]:
    """Beam search + 2-opt tour planner returning (cell_idx, digit, houses_completed, technique_name, tier)."""
    tech_map = {s.cell: (s.technique_name, s.tier) for s in (trace or [])}
    empties = [i for i, v in enumerate(clues) if v == 0]
    if not empties:
        return []

    init_row = [0] * 9
    init_col = [0] * 9
    init_box = [0] * 9
    for idx, val in enumerate(clues):
        if val > 0:
            r, c = divmod(idx, 9)
            init_row[r] += 1
            init_col[c] += 1
            init_box[(r // 3) * 3 + (c // 3)] += 1

    beam = [
        (
            0.0,
            0,
            0,
            (),
            frozenset(empties),
            tuple(init_row),
            tuple(init_col),
            tuple(init_box),
        )
    ]

    total_steps = len(empties)
    for step_i in range(total_steps):
        next_states: list[tuple[float, int, int, tuple[int, ...], frozenset[int], tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = []
        time_weight = 1.0 + 0.65 * ((total_steps - step_i) / max(1, total_steps))

        for sc, cr, cc, path, rem, r_cnt, c_cnt, b_cnt in beam:
            scored_cands: list[tuple[float, int]] = []
            for idx in rem:
                r, c = divmod(idx, 9)
                b = (r // 3) * 3 + (c // 3)
                dist = abs(r - cr) + abs(c - cc)
                comp = int(r_cnt[r] == 8) + int(c_cnt[c] == 8) + int(b_cnt[b] == 8)
                sat = r_cnt[r] + c_cnt[c] + b_cnt[b]
                local_h = comp * 50.0 + sat * 1.5 - dist * 14.0
                scored_cands.append((local_h, idx))
            scored_cands.sort(reverse=True)

            for _, idx in scored_cands[:10]:
                r, c = divmod(idx, 9)
                b = (r // 3) * 3 + (c // 3)
                dist = abs(r - cr) + abs(c - cc)

                nr = list(r_cnt)
                nc = list(c_cnt)
                nb = list(b_cnt)
                nr[r] += 1
                nc[c] += 1
                nb[b] += 1

                comp = int(nr[r] == 9) + int(nc[c] == 9) + int(nb[b] == 9)
                sat = nr[r] + nc[c] + nb[b]
                step_gain = (comp ** 1.35) * 45.0 * time_weight + sat * 0.4 - dist * 14.0

                next_states.append(
                    (
                        sc + step_gain,
                        r,
                        c,
                        path + (idx,),
                        rem - {idx},
                        tuple(nr),
                        tuple(nc),
                        tuple(nb),
                    )
                )

        next_states.sort(key=lambda x: x[0], reverse=True)
        seen: set[tuple[int, int, frozenset[int]]] = set()
        pruned = []
        for st in next_states:
            sig = (st[1], st[2], st[4])
            if sig not in seen:
                seen.add(sig)
                pruned.append(st)
                if len(pruned) >= beam_width:
                    break
        beam = pruned

    best_seq: list[int] = list(beam[0][3])
    best_obj, _, _ = _score_sequence(best_seq, clues, solved)

    improved = True
    while improved:
        improved = False
        for i in range(len(best_seq) - 2):
            for j in range(i + 2, len(best_seq)):
                cand_seq = best_seq[:i] + list(reversed(best_seq[i:j + 1])) + best_seq[j + 1:]
                obj, _, _ = _score_sequence(cand_seq, clues, solved)
                if obj > best_obj + 1e-6:
                    best_obj = obj
                    best_seq = cand_seq
                    improved = True

    board = list(clues)
    order: list[tuple[int, int, int, str, str]] = []
    for idx in best_seq:
        r, c = divmod(idx, 9)
        br, bc = (r // 3) * 3, (c // 3) * 3
        comp = (
            int(sum(1 for cc in range(9) if board[r * 9 + cc] > 0) == 8)
            + int(sum(1 for rr in range(9) if board[rr * 9 + c] > 0) == 8)
            + int(
                sum(
                    1
                    for dr in range(3)
                    for dc in range(3)
                    if board[(br + dr) * 9 + (bc + dc)] > 0
                )
                == 8
            )
        )
        digit = solved[idx]
        board[idx] = digit
        t_name, t_tier = tech_map.get(idx, ("Optimal Tour", "MaxScore"))
        order.append((idx, digit, comp, t_name, t_tier))

    return order


def _precise_wait(seconds: float) -> None:
    # Windows time.sleep ticks at ~15.6ms, so sleep the bulk and spin-wait the tail
    if seconds <= 0:
        return
    deadline = time.perf_counter() + seconds
    if seconds > 0.016:
        time.sleep(seconds - 0.015)
    while time.perf_counter() < deadline:
        pass


if os.name == "nt":
    _VK_MAP = {
        "left": 0x25,
        "up": 0x26,
        "right": 0x27,
        "down": 0x28,
        "space": 0x20,
        "1": 0x31,
        "2": 0x32,
        "3": 0x33,
        "4": 0x34,
        "5": 0x35,
        "6": 0x36,
        "7": 0x37,
        "8": 0x38,
        "9": 0x39,
    }
    _EXTENDED_KEYS = {"left", "up", "right", "down"}
    _KEYEVENTF_EXTENDEDKEY = 0x0001
    _KEYEVENTF_KEYUP = 0x0002

    class _KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", ctypes.c_ushort),
            ("wScan", ctypes.c_ushort),
            ("dwFlags", ctypes.c_ulong),
            ("time", ctypes.c_ulong),
            ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
        ]

    class _MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", ctypes.c_long),
            ("dy", ctypes.c_long),
            ("mouseData", ctypes.c_ulong),
            ("dwFlags", ctypes.c_ulong),
            ("time", ctypes.c_ulong),
            ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
        ]

    class _INPUT_UNION(ctypes.Union):
        _fields_ = [("ki", _KEYBDINPUT), ("mi", _MOUSEINPUT)]

    class _INPUT(ctypes.Structure):
        _fields_ = [("type", ctypes.c_ulong), ("union", _INPUT_UNION)]

    def _win32_send_key_sequence(keys: list[str]) -> None:
        # pack all keydown+keyup events into one SendInput call
        if not keys:
            return
        n_events = len(keys) * 2
        arr = (_INPUT * n_events)()
        extra = ctypes.c_ulong(0)
        for i, key_name in enumerate(keys):
            k = key_name.lower()
            vk = _VK_MAP[k]
            scan = ctypes.windll.user32.MapVirtualKeyW(vk, 0)
            ext = _KEYEVENTF_EXTENDEDKEY if k in _EXTENDED_KEYS else 0
            arr[2 * i] = _INPUT(1, _INPUT_UNION(ki=_KEYBDINPUT(vk, scan, ext, 0, ctypes.pointer(extra))))
            arr[2 * i + 1] = _INPUT(
                1, _INPUT_UNION(ki=_KEYBDINPUT(vk, scan, ext | _KEYEVENTF_KEYUP, 0, ctypes.pointer(extra)))
            )
        ctypes.windll.user32.SendInput(n_events, arr, ctypes.sizeof(_INPUT))


class SudokuGridInputter:
    def __init__(self, key_delay: float = 0.008):
        self.key_delay = key_delay
        if os.name == "nt":
            self.backend = "win32-burst"
        elif shutil.which("wtype"):
            self.backend = "wtype"
        elif shutil.which("ydotool"):
            self.backend = "ydotool"
        else:
            self.backend = "pyautogui"
            import pyautogui
            pyautogui.FAILSAFE = False
            pyautogui.PAUSE = 0.001

    def click_abs(self, x: int, y: int) -> None:
        if os.name == "nt":
            ctypes.windll.user32.SetCursorPos(int(x), int(y))
            _precise_wait(0.015)
            extra = ctypes.c_ulong(0)
            arr = (_INPUT * 2)()
            # 0x0002 = MOUSEEVENTF_LEFTDOWN, 0x0004 = MOUSEEVENTF_LEFTUP
            arr[0] = _INPUT(0, _INPUT_UNION(mi=_MOUSEINPUT(0, 0, 0, 0x0002, 0, ctypes.pointer(extra))))
            arr[1] = _INPUT(0, _INPUT_UNION(mi=_MOUSEINPUT(0, 0, 0, 0x0004, 0, ctypes.pointer(extra))))
            ctypes.windll.user32.SendInput(2, arr, ctypes.sizeof(_INPUT))
            _precise_wait(0.04)
            return
        if shutil.which("hyprctl"):
            subprocess.run(["hyprctl", "dispatch", "movecursor", str(x), str(y)], check=False)
            _precise_wait(0.02)
        if shutil.which("ydotool"):
            subprocess.run(["ydotool", "click", "0xC0"], check=False)
        elif not shutil.which("wtype"):
            import pyautogui
            pyautogui.click(x, y)
        _precise_wait(0.04)

    def press_move_burst(self, keys: list[str]) -> None:
        if not keys:
            return
        if self.backend == "win32-burst":
            _win32_send_key_sequence(keys)
            _precise_wait(self.key_delay)
        elif self.backend == "wtype":
            wtype_map = {"up": "Up", "down": "Down", "left": "Left", "right": "Right"}
            for key in keys:
                k = wtype_map.get(key.lower(), key)
                subprocess.run(["wtype", "-k", k], check=True)
            _precise_wait(self.key_delay)
        elif self.backend == "ydotool":
            # Linux evdev keycodes (103/105/106/108 = arrows, 2..10 = digits 1..9)
            code_map = {
                "up": "103", "left": "105", "right": "106", "down": "108",
                "1": "2", "2": "3", "3": "4", "4": "5", "5": "6",
                "6": "7", "7": "8", "8": "9", "9": "10",
            }
            for key in keys:
                kc = code_map[key.lower()]
                subprocess.run(["ydotool", "key", f"{kc}:1", f"{kc}:0"], check=True)
            _precise_wait(self.key_delay)
        else:
            import pyautogui
            pyautogui.press([k.lower() for k in keys], interval=0.002)
            _precise_wait(self.key_delay)

    def press_batch(self, keys: list[str]) -> None:
        self.press_move_burst(keys)

    def press(self, key: str, times: int = 1) -> None:
        self.press_move_burst([key] * times)

    def toggle_pause_in_browser(self, pause_btn_xy: tuple[int, int] | None = None) -> None:
        if pause_btn_xy is not None:
            self.click_abs(pause_btn_xy[0], pause_btn_xy[1])
        else:
            self.press_move_burst(["space"])
        _precise_wait(0.05)

    def _anchor_r1c1(
        self,
        abs_center: tuple[int, int] | None = None,
        r1c1_xy: tuple[int, int] | None = None,
    ) -> None:
        if abs_center is not None:
            self.click_abs(abs_center[0], abs_center[1])
        elif r1c1_xy is not None:
            self.click_abs(r1c1_xy[0], r1c1_xy[1])
            return
        # 8 ups + 8 lefts guarantees landing on R1C1 from anywhere on the 9x9 grid
        self.press_move_burst(["up"] * 8 + ["left"] * 8)

    @staticmethod
    def _build_move_keys(curr_r: int, curr_c: int, target_r: int, target_c: int, digit: int) -> list[str]:
        keys: list[str] = []
        dr = target_r - curr_r
        dc = target_c - curr_c
        if dr > 0:
            keys.extend(["down"] * dr)
        elif dr < 0:
            keys.extend(["up"] * (-dr))
        if dc > 0:
            keys.extend(["right"] * dc)
        elif dc < 0:
            keys.extend(["left"] * (-dc))
        keys.append(str(digit))
        return keys

    def fill_fast_adjacent(
        self,
        clues: list[int],
        solved: list[int],
        abs_center: tuple[int, int] | None = None,
        r1c1_xy: tuple[int, int] | None = None,
    ) -> None:
        self._anchor_r1c1(abs_center=abs_center, r1c1_xy=r1c1_xy)
        # walk row-by-row alternating direction (serpentine) to minimize arrow presses
        serpentine_empty: list[int] = []
        for r in range(9):
            cols = range(9) if (r % 2 == 0) else range(8, -1, -1)
            for c in cols:
                idx = r * 9 + c
                if clues[idx] == 0:
                    serpentine_empty.append(idx)

        curr_r, curr_c = 0, 0
        for idx in serpentine_empty:
            target_r, target_c = divmod(idx, 9)
            self.press_move_burst(self._build_move_keys(curr_r, curr_c, target_r, target_c, solved[idx]))
            curr_r, curr_c = target_r, target_c

    def fill_normal_by_trace(
        self,
        trace: list[SolveStep],
        abs_center: tuple[int, int] | None = None,
        r1c1_xy: tuple[int, int] | None = None,
    ) -> None:
        self._anchor_r1c1(abs_center=abs_center, r1c1_xy=r1c1_xy)
        curr_r, curr_c = 0, 0
        for step in trace:
            target_r, target_c = divmod(step.cell, 9)
            self.press_move_burst(self._build_move_keys(curr_r, curr_c, target_r, target_c, step.digit))
            curr_r, curr_c = target_r, target_c

    def fill_max_score(
        self,
        clues: list[int],
        solved: list[int],
        trace: list[SolveStep] | None = None,
        abs_center: tuple[int, int] | None = None,
        r1c1_xy: tuple[int, int] | None = None,
    ) -> None:
        schedule = build_max_score_order(clues, solved, trace=trace)
        self._anchor_r1c1(abs_center=abs_center, r1c1_xy=r1c1_xy)
        curr_r, curr_c = 0, 0
        for cell_idx, digit, _, _, _ in schedule:
            target_r, target_c = divmod(cell_idx, 9)
            self.press_move_burst(self._build_move_keys(curr_r, curr_c, target_r, target_c, digit))
            curr_r, curr_c = target_r, target_c