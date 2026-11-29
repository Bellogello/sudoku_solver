import ctypes
import json
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn as nn
import torch.nn.functional as F

if os.name == "nt":
    # avoid Windows DPI scaling offsetting window bboxes and mouse clicks
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


@dataclass
class DetectedBoard:
    clues: list[int]
    abs_center: tuple[int, int] | None
    screen_quad: np.ndarray | None
    warped_grid: np.ndarray


class TinyDigitCNN(nn.Module):
    """32x32 grayscale digit classifier (digits 1..9 -> classes 0..8)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 9),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _get_or_train_digit_cnn(weights_path: str = "checkpoints/digit_cnn.pt") -> TinyDigitCNN:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyDigitCNN().to(device)
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
        model.eval()
        return model

    # if weights aren't cached yet, bootstrap a synthetic classifier on local system fonts
    font_candidates = [
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    fonts: list[ImageFont.FreeTypeFont | ImageFont.ImageFont] = []
    for fp in font_candidates:
        if os.path.exists(fp):
            for sz in (34, 38, 42):
                fonts.append(ImageFont.truetype(fp, sz))
    if not fonts:
        fonts.append(ImageFont.load_default())

    xs_list: list[np.ndarray] = []
    ys_list: list[int] = []
    rng = np.random.default_rng(42)

    for _ in range(500):
        for d in range(1, 10):
            font = fonts[int(rng.integers(0, len(fonts)))]
            pil_img = Image.new("L", (64, 64), 0)
            draw = ImageDraw.Draw(pil_img)
            dx = int(rng.integers(-2, 3))
            dy = int(rng.integers(-2, 3))
            draw.text((20 + dx, 12 + dy), str(d), fill=255, font=font)
            arr = np.array(pil_img, dtype=np.uint8)

            ys0, xs0 = np.where(arr > 40)
            if len(ys0) == 0:
                continue
            crop0 = arr[ys0.min():ys0.max() + 1, xs0.min():xs0.max() + 1]
            scale_x = float(rng.uniform(0.85, 1.15))
            new_w = max(4, int(round(crop0.shape[1] * scale_x)))
            crop = cv2.resize(crop0, (new_w, crop0.shape[0]), interpolation=cv2.INTER_LINEAR)

            op = int(rng.integers(0, 3))
            if op == 1:
                crop = cv2.erode(crop, np.ones((2, 2), np.uint8), iterations=1)
            elif op == 2:
                crop = cv2.dilate(crop, np.ones((2, 2), np.uint8), iterations=1)

            h, w = crop.shape
            side = max(h, w) + 4
            sq = np.zeros((side, side), dtype=np.uint8)
            y_off = (side - h) // 2
            x_off = (side - w) // 2
            sq[y_off:y_off + h, x_off:x_off + w] = crop

            norm = cv2.resize(sq, (32, 32), interpolation=cv2.INTER_AREA)
            xs_list.append(norm.astype(np.float32) / 255.0)
            ys_list.append(d - 1)

    X = torch.from_numpy(np.array(xs_list)).unsqueeze(1).to(device)
    Y = torch.tensor(ys_list, dtype=torch.long, device=device)

    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    model.train()
    for _ in range(18):
        perm = torch.randperm(len(X), device=device)
        for i in range(0, len(X), 256):
            idx = perm[i:i + 256]
            opt.zero_grad()
            loss = F.cross_entropy(model(X[idx]), Y[idx])
            loss.backward()
            opt.step()

    model.eval()
    os.makedirs(os.path.dirname(weights_path) or ".", exist_ok=True)
    torch.save(model.state_dict(), weights_path)
    return model


class ScreenBoardDetector:
    def __init__(self):
        self.digit_cnn = _get_or_train_digit_cnn()
        self.device = next(self.digit_cnn.parameters()).device

    def select_and_capture_window(self) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
        bbox = self._list_and_focus_window()
        img = self._capture_region(bbox)
        return img, bbox

    def detect_from_window(self, debug_path: str | None = None) -> DetectedBoard:
        img, bbox = self.select_and_capture_window()
        clues, (rel_cx, rel_cy), rel_quad, warped = self.extract_board(img)
        if debug_path:
            cv2.imwrite(debug_path, warped)
        if bbox is not None:
            offset = np.array([bbox[0], bbox[1]], dtype=np.float32)
            abs_center = (bbox[0] + rel_cx, bbox[1] + rel_cy)
            screen_quad = rel_quad + offset
        else:
            abs_center = None
            screen_quad = rel_quad
        return DetectedBoard(
            clues=clues,
            abs_center=abs_center,
            screen_quad=screen_quad,
            warped_grid=warped,
        )

    @staticmethod
    def _list_and_focus_window() -> tuple[int, int, int, int] | None:
        # Hyprland/Wayland path; fall back to pygetwindow on Windows/X11
        if shutil.which("hyprctl"):
            raw = subprocess.check_output(["hyprctl", "clients", "-j"], text=True)
            clients = [c for c in json.loads(raw) if c.get("mapped") and c.get("title")]
            if not clients:
                raise RuntimeError("No mapped windows found via hyprctl.")

            print("\n=== Open Windows ===")
            for idx, c in enumerate(clients, start=1):
                print(f"  [{idx}] {c['class']}: {c['title'][:65]}")

            choice = int(input("\nEnter window number containing the Sudoku puzzle: ").strip()) - 1
            target = clients[choice]
            subprocess.run(["hyprctl", "dispatch", "focuswindow", f"address:{target['address']}"], check=True)
            time.sleep(0.35)
            x, y = target["at"]
            w, h = target["size"]
            return (x, y, w, h)

        import pygetwindow as gw

        wins = [
            w for w in gw.getAllWindows()
            if (w.title or "").strip() and w.width > 100 and w.height > 100
        ]
        print("\n=== Open Windows ===")
        for idx, w in enumerate(wins, start=1):
            print(f"  [{idx}] {(w.title or '')[:70]}")

        choice = int(input("\nEnter window number containing the Sudoku puzzle: ").strip()) - 1
        target = wins[choice]
        try:
            target.activate()
        except Exception:
            pass
        time.sleep(0.4)

        left = max(0, target.left)
        top = max(0, target.top)
        width = target.width - (left - target.left)
        height = target.height - (top - target.top)
        return (left, top, width, height)

    @staticmethod
    def _capture_region(bbox: tuple[int, int, int, int] | None) -> np.ndarray:
        if shutil.which("grim"):
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                tmp_path = tmp.name
            try:
                if bbox is not None:
                    x, y, w, h = bbox
                    subprocess.run(["grim", "-g", f"{x},{y} {w}x{h}", tmp_path], check=True)
                else:
                    subprocess.run(["grim", tmp_path], check=True)
                img = cv2.imread(tmp_path)
                if img is None:
                    raise RuntimeError("Failed to read captured screenshot from grim.")
                return img
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

        import mss

        with mss.MSS() as sct:
            if bbox is not None:
                x, y, w, h = bbox
                monitor = {"left": max(0, x), "top": max(0, y), "width": w, "height": h}
            else:
                monitor = sct.monitors[1]
            shot = np.array(sct.grab(monitor))
            return cv2.cvtColor(shot, cv2.COLOR_BGRA2BGR)

    def extract_board(
        self, img: np.ndarray
    ) -> tuple[list[int], tuple[int, int], np.ndarray, np.ndarray]:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 4
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(thresh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)

        # 540 = 9 * 60px per cell (matches _score_9x9_gridness line spacing)
        side = 540
        dst = np.array([[0, 0], [side - 1, 0], [side - 1, side - 1], [0, side - 1]], dtype="float32")

        best_quad = None
        best_warped = None
        best_grid_score = -1.0

        img_area = float(img.shape[0] * img.shape[1])
        for cnt in contours[:30]:
            area = cv2.contourArea(cnt)
            if area < img_area * 0.05 or area > img_area * 0.92:
                continue
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            if len(approx) != 4:
                continue

            rect = self._order_corners(approx.reshape(4, 2).astype("float32"))
            w_top = np.linalg.norm(rect[1] - rect[0])
            h_left = np.linalg.norm(rect[3] - rect[0])
            aspect = w_top / max(1.0, h_left)
            if not (0.88 <= aspect <= 1.15):
                continue

            M = cv2.getPerspectiveTransform(rect, dst)
            warped = cv2.warpPerspective(gray, M, (side, side))
            g_score = self._score_9x9_gridness(warped)
            if g_score > best_grid_score:
                best_grid_score = g_score
                best_quad = rect
                best_warped = warped
            if g_score >= 0.85:
                break

        if best_quad is None or best_warped is None or best_grid_score < 0.4:
            raise RuntimeError(f"Could not locate a valid 9x9 Sudoku grid (score={best_grid_score:.2f}).")

        center_x = int(best_quad[:, 0].mean())
        center_y = int(best_quad[:, 1].mean())

        clues: list[int] = [0] * 81
        crops_to_classify: list[np.ndarray] = []
        crop_indices: list[int] = []

        cell_sz = side // 9
        margin = 9  # trim cell edges so grid borders don't touch the digit

        for idx in range(81):
            r, c = divmod(idx, 9)
            y1, y2 = r * cell_sz + margin, (r + 1) * cell_sz - margin
            x1, x2 = c * cell_sz + margin, (c + 1) * cell_sz - margin
            cell_gray = best_warped[y1:y2, x1:x2]

            cell_min, cell_max = int(cell_gray.min()), int(cell_gray.max())
            if (cell_max - cell_min) < 35:  # low contrast -> empty cell
                continue

            cell_inv = np.clip(
                (cell_max - cell_gray.astype(np.float32)) / max(1.0, float(cell_max - cell_min)) * 255.0,
                0,
                255,
            ).astype(np.uint8)
            _, mask = cv2.threshold(cell_inv, 110, 255, cv2.THRESH_BINARY)

            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
            clean_mask = np.zeros_like(mask)
            h_cell, w_cell = mask.shape
            for lbl in range(1, num_labels):
                w_box = stats[lbl, cv2.CC_STAT_WIDTH]
                h_box = stats[lbl, cv2.CC_STAT_HEIGHT]
                area = stats[lbl, cv2.CC_STAT_AREA]
                # keep digit strokes; drop tiny noise specks and stray border lines
                if area >= 18 and h_box >= 14 and w_box >= 3 and w_box <= (w_cell - 4) and h_box <= (h_cell - 2):
                    clean_mask[labels == lbl] = 255

            ys, xs = np.where(clean_mask > 0)
            if len(ys) < 18:
                continue

            digit_crop = np.where(clean_mask > 0, cell_inv, 0)[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            h, w = digit_crop.shape
            sq_side = max(h, w) + 4
            sq = np.zeros((sq_side, sq_side), dtype=np.uint8)
            y_off = (sq_side - h) // 2
            x_off = (sq_side - w) // 2
            sq[y_off:y_off + h, x_off:x_off + w] = digit_crop

            norm = cv2.resize(sq, (32, 32), interpolation=cv2.INTER_AREA)
            crops_to_classify.append(norm.astype(np.float32) / 255.0)
            crop_indices.append(idx)

        if crops_to_classify:
            batch = torch.from_numpy(np.array(crops_to_classify)).unsqueeze(1).to(self.device)
            with torch.no_grad():
                preds = self.digit_cnn(batch).argmax(dim=-1).cpu().tolist()
            for idx, pred_d in zip(crop_indices, preds):
                clues[idx] = int(pred_d) + 1

        return clues, (center_x, center_y), best_quad, best_warped

    @staticmethod
    def _order_corners(pts: np.ndarray) -> np.ndarray:
        # TL, TR, BR, BL order expected by getPerspectiveTransform
        rect = np.zeros((4, 2), dtype="float32")
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]
        return rect

    @staticmethod
    def _score_9x9_gridness(warped_gray: np.ndarray) -> float:
        # check whether internal 1/9th grid lines actually show up in Canny edges
        edges = cv2.Canny(warped_gray, 50, 150)
        line_hits = 0
        for k in range(1, 9):
            pos = k * 60
            if (edges[pos - 3:pos + 4, 20:-20].mean() / 255.0) > 0.18:
                line_hits += 1
            if (edges[20:-20, pos - 3:pos + 4].mean() / 255.0) > 0.18:
                line_hits += 1
        return line_hits / 16.0