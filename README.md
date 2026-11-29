# Recursive Sudoku AI Solver & Real-Time Screen Automator

An end-to-end Sudoku reasoning and browser automation pipeline powered by a weight-tied **Recursive Sudoku Transformer** (`RMSNorm` + `QKNormAttention` + `SwiGLU`), a deterministic **Minimum Remaining Values (MRV)** exact fallback solver, human-style logical technique attribution across **74 Sudoku rules**, and sub-second **Win32 / Wayland** grid input automation.

---

## Model Evolution (3 Iterations)

This project evolved across three training iterations to progress from raw grid completion to human-interpretable logical step attribution:

| Model Iteration | Training Environment | Training Script (`src/training/`) | Dataset & Augmentations | Technique Supervision | Saved Checkpoint |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Model 1 (`v1`)** | Local GPU (CUDA) | `train_local_digits.py` | `sapientinc/sudoku-extreme` + GPU symmetry transforms | **None** (digit cross-entropy loss only) | *Not retained (local baseline)* |
| **Model 2 (`v2`)** | Kaggle GPU (T4 ×2) | `train_kaggle_8tech.py` | `250k` boards × `20` epochs (`5M` augmented boards), `batch_size=256`, `lr=1.5e-3`, `tech_weight=0.25` | **8 Core Techniques** (vectorized house/candidate inference) | `checkpoints/best_model2_8tech.pt` |
| **Model 3 (`v3`)** | Kaggle GPU (T4 ×2) | `train_kaggle_74tech.py` | `150k` GPU-prelabeled boards × `15` epochs (`2.25M` augmented boards), `batch_size=512`, `lr=2.0e-3`, `tech_weight=0.30` | **74 Logical Techniques** (vectorized GPU rule & elimination engine) | `checkpoints/best_model3_74tech.pt` |

---

## Model Architecture (`RecursiveSudokuTransformer`)

Instead of a shallow single-pass classifier or a massive auto-regressive LLM, the solver uses a compact weight-tied **dual-state recurrent transformer** (`d_model=256`, `n_heads=8`, `n_layers=2`, `mlp_ratio=4`) trained at `16` recurrent steps and scaled up to `24–64` steps at inference:

1. **Grid, Spatial & Candidate Conditioning (`[B, 81, 256]`)**
   - Combines a learned **digit embedding** (`0..9`), **2D factorized spatial embeddings** (`row_emb + col_emb + box_emb`), and a linear projection of the **9-bit legal candidate mask** (`cand_proj`) into the anchor representation $x_{\text{clues}}$.

2. **Dual-State Weight-Tied Reasoning Core (`(y, z)` Recurrence)**
   - Maintains a persistent board belief state $y_t$ (initialized from $x_{\text{clues}}$) and a working scratchpad state $z_t$ (initialized to zeros).
   - At each recurrent step $t$, a shared 2-layer **Pre-RMSNorm Transformer** using **QK-Normalized Multi-Head Attention** (`QKNormAttention`) and **SwiGLU** feed-forward blocks computes:

     $$z_{t} = \text{Core}(x_{\text{clues}} + y_{t-1} + z_{t-1}), \qquad y_{t} = \text{RMSNorm}(y_{t-1} + z_{t})$$

   - During training, **recurrent state corruption (`corrupt_prob=0.05`)** randomly perturbs cells in $y_{t-1}$ so the model learns self-correction and constraint recovery across recurrence depth.

3. **Dual Prediction Heads & Deep Supervision**
   - **Digit Head (`to_logits: 256 -> 9`)**: Predicts per-cell digit distributions at every step $t \in \{1 \dots T\}$, weighted linearly by step depth ($w_t = t / T$).
   - **Technique Head (`to_technique: 256 -> 74`)**: Classifies which of the **74 human Sudoku rules** justifies each placement, enabling technique-ordered execution (`--mode normal` vs. `--mode hard`).

4. **Hybrid Verification & Exact Fallback (`src/core/search.py`)**
   - At inference, if the transformer's final argmax leaves any unresolved conflict on extreme-difficulty boards, the solver runs confidence-guided **hypothesis pinning** followed by a deterministic **MRV backtracking solver (`exact_solve_board`)** so every valid puzzle resolves cleanly without mistakes.

---

## Core Pipeline Components

### 1. Strict Validity Verification (`src/core/evaluate.py`)

Validates solved `[B, 81]` grids across rows, columns, 3×3 boxes, and clue preservation:

```python
def is_valid_sudoku(preds: torch.Tensor, clues: torch.Tensor | None = None) -> torch.Tensor:
    B = preds.shape[0]
    device = preds.device
    in_range = ((preds >= 1) & (preds <= 9)).all(dim=1)
    clues_ok = ((preds == clues) | (~(clues > 0))).all(dim=1) if clues is not None else torch.ones(B, dtype=torch.bool, device=device)

    grid = preds.view(B, 9, 9)
    target = torch.arange(1, 10, device=device).view(1, 1, 9)
    rows_ok = (grid.sort(dim=2).values == target).all(dim=(1, 2))
    cols_ok = (grid.sort(dim=1).values == target).all(dim=(1, 2))
    boxes = grid.view(B, 3, 3, 3, 3).permute(0, 1, 3, 2, 4).reshape(B, 9, 9)
    boxes_ok = (boxes.sort(dim=2).values == target).all(dim=(1, 2))
    return in_range & clues_ok & rows_ok & cols_ok & boxes_ok
```

### 2. Hybrid Inference & Technique Trace (`src/solving/solver.py`)

Combines the `RecursiveSudokuTransformer` forward pass, hypothesis pinning, and `exact_solve_board` fallback with candidate rollback protection during step-by-step explanation generation:

- Runs `apply_candidate_eliminations(cands)` and rolls back `cands` if any heuristic rule removes a verified digit from `final_solution`.
- Supports both standard easiest-first tracing (`prefer_hard=False`) and rarity-weighted technique ordering (`prefer_hard=True`).

### 3. Tour Optimization & Hardware Input Dispatch (`src/solving/automation.py`)

- **Beam Search + 2-Opt Planner (`build_max_score_order`)**: Searches over empty-cell tours (`beam_width=24`) and polishes segments with 2-opt reversals to minimize total arrow keystrokes while closing rows, columns, and 3×3 boxes early in the run to preserve higher time-multiplier bonuses on Sudoku.com.
- **Atomic Win32 `SendInput` Bursts (`_win32_send_key_sequence`)**: Dispatches each cell's arrow steps + digit as a single hardware scan-coded `SendInput` syscall array with hybrid sleep/spin timing (`_precise_wait`), typically filling 55–60 cells in ~0.7–1.2 seconds (with `wtype`, `ydotool`, and `pyautogui` fallbacks on Linux).

---

## Features

- **4 Execution & Input Modes**
  - **[1] Fast solve**: Single-burst serpentine sweep over empty cells only.
  - **[2] Normal solve**: Standard easiest-first human deduction order.
  - **[3] Max score**: Beam search + 2-opt shortest tour with early house closures.
  - **[4] Hard / Rare**: Prioritizes the rarest, highest-tier logical deductions first (ALS Chain, Forcing Nets, etc.).
- **Real-Time Screen Detection** (`src/solving/detector.py`): Captures the target browser/application window, locates the 9×9 Sudoku grid, extracts all 81 cells, and classifies given clues.
- **Granular Performance Telemetry** (`src/solving/screen_solve.py`): Separates Screen Detection, Pure AI Solve Time, Tour Optimizer, and Input Typing speed (cells/s) in milliseconds and seconds.

---

## Project Structure

```text
sudoku_solver/
├── checkpoints/
│   ├── best_model2_8tech.pt        # Kaggle Model 2 weights (8-technique supervision)
│   └── best_model3_74tech.pt       # Kaggle Model 3 weights (74-technique supervision)
├── src/
│   ├── core/
│   │   ├── evaluate.py             # Strict batch Sudoku validity verification
│   │   ├── geometry.py             # Peer topology & candidate mask computation
│   │   ├── model.py                # RecursiveSudokuTransformer architecture
│   │   ├── search.py               # Hypothesis pinning & MRV exact_solve_board
│   │   └── techniques.py           # 74 logical rules & candidate eliminations
│   ├── training/
│   │   ├── __init__.py
│   │   ├── train_local_digits.py   # Model 1: Local GPU training (digit-only baseline)
│   │   ├── train_kaggle_8tech.py   # Model 2: Kaggle T4 x2 training (8 techniques)
│   │   └── train_kaggle_74tech.py  # Model 3: Kaggle T4 x2 training (74 techniques)
│   └── solving/
│       ├── automation.py           # Beam/2-opt tour planner & Win32/Wayland inputter
│       ├── detector.py             # Window capture & 9x9 grid clue extraction
│       ├── screen_solve.py         # Interactive CLI runner & live board visualizer
│       └── solver.py               # SudokuAISolver inference & explanation stream
├── requirements.txt
└── README.md
```

---

## Installation

1. Clone the repository and create a virtual environment:

   ```bash
   git clone <your-repo-url>
   cd sudoku_solver
   python -m venv .venv
   ```

2. Activate the virtual environment:

   - **Windows (PowerShell):**

     ```powershell
     .venv\Scripts\Activate.ps1
     ```

   - **Linux / macOS:**

     ```bash
     source .venv/bin/activate
     ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Model checkpoints: place `best_model3_74tech.pt` (and optionally `best_model2_8tech.pt`) inside `checkpoints/`.

---

## Training

All training scripts live in `src/training/` and support automatic GPU symmetry augmentation (transpose, band/stack permutations, and digit relabeling) plus `nn.DataParallel` on multi-GPU setups:

```bash
# 1. Model 1: Local GPU baseline (digit-only loss, no technique supervision)
python -m src.training.train_local_digits

# 2. Model 2: Kaggle multi-task training (8 grouped logical techniques)
python -m src.training.train_kaggle_8tech

# 3. Model 3: Kaggle multi-task training (full 74 logical techniques)
python -m src.training.train_kaggle_74tech
```

---

## Training Results

### Model 2 (`best_model2_8tech.pt`): Kaggle T4 ×2

`1,640,320` parameters, `250,000` training boards, `2,048` validation boards, `20` epochs at ~676 s/epoch (~3.8 h total). Validation metrics are the raw transformer output (greedy argmax), before hypothesis pinning or the MRV fallback.

| Epoch | Train Loss | Val Solve Rate | Val Cell Acc |
| :---: | :---: | :---: | :---: |
| 1 | 0.8068 | 2.69% | 56.28% |
| 2 | 0.5905 | 19.73% | 67.89% |
| 5 | 0.4241 | 45.80% | 76.51% |
| 10 | 0.3612 | 55.71% | 79.87% |
| 15 | 0.3180 | 63.38% | 83.17% |
| **18 (best)** | 0.3000 | **66.16%** | 84.34% |
| 20 | 0.2957 | 66.11% | **84.52%** |

The best checkpoint (epoch 18, 66.16% solve rate) is the one saved to disk. Solve rate was still climbing slowly at the end of training, flattening around 66%.

---

## Usage

Open a Sudoku puzzle in your browser (such as Sudoku.com) with the 9×9 grid visible on screen, then run:

```bash
python -m src.solving.screen_solve --checkpoint checkpoints/best_model3_74tech.pt
```

Select one of the four input modes (**[1] Fast**, **[2] Normal**, **[3] Max score**, or **[4] Hard / Rare**) and choose the browser window when prompted.

### CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--mode {fast,normal,score,hard}` | Interactive prompt | Bypass the prompt and launch directly into the chosen mode. |
| `--key-delay <float>` | `0.008` | Delay in seconds between per-cell keystroke bursts. |
| `--step-delay <float>` | `0.02` | Delay in seconds between live ASCII board frames in the CLI. |
| `--compact` | `False` | Print 1-line step logs instead of full 9×9 ASCII grids per move. |
| `--pause` | `False` | Click the Sudoku.com pause button while streaming CLI steps, then resume before typing. |
| `--dry-run` | `False` | Detect and solve the board in the terminal without sending mouse/keyboard inputs. |
| `--no-click` | `False` | Skip auto-clicking the grid center before anchoring to R1C1. |
| `--checkpoint <path>` | `checkpoints/best_model3_74tech.pt` | Path to a trained model checkpoint (e.g., `checkpoints/best_model2_8tech.pt`). |
| `--steps <int>` | `64` | Number of recurrent transformer refinement steps. |
| `--debug-image <path>` | `None` | Save the cropped 9×9 detected board image for inspection. |

### Common Commands

```bash
# Max Score mode with compact output for fastest end-to-end execution
python -m src.solving.screen_solve --checkpoint checkpoints/best_model3_74tech.pt --mode score --compact

# Compare against the 8-technique Kaggle model
python -m src.solving.screen_solve --checkpoint checkpoints/best_model2_8tech.pt --mode normal --compact

# Dry run (detect + solve + inspect technique breakdown without typing)
python -m src.solving.screen_solve --checkpoint checkpoints/best_model3_74tech.pt --dry-run
```

---

## Sample Output

```text
=== Detected Puzzle ===
  +---------+---------+---------+
  | .  9  . | .  5  . | .  .  1 |
  | .  .  . | .  .  . | .  9  3 |
  | 1  .  . | .  6  . | 2  .  . |
  +---------+---------+---------+
  | 2  .  . | .  7  . | 8  .  . |
  | .  .  4 | .  .  5 | 1  .  . |
  | .  .  . | .  .  . | .  .  . |
  +---------+---------+---------+
  | 9  .  . | .  .  3 | .  .  . |
  | 7  .  . | .  .  8 | 5  .  . |
  | .  2  . | .  .  4 | 3  8  . |
  +---------+---------+---------+
Detected 23 clues (58 cells to solve) in 138.4 ms.

=== Timing Breakdown ===
  - Screen Detection : 138.4 ms
  - AI Solve Time    : 41.2 ms
  - Tour Optimizer   : 109.6 ms
  - Input Typing     : 794.5 ms (58 cells @ 73.0 cells/s | win32-burst)
  - Total Solve+Type : 945.3 ms
```