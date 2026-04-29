"""
N-tuple Network agent for 2048.

Idea: divide the 4×4 board into overlapping cell patterns (tuples).
For each possible tile-combination in a tuple, store a learned value in a table.
V(state) = sum of table values across all tuples.

No neural network — just large arrays indexed by patterns.
Faster and stronger than DQN for 2048.
"""

import numpy as np
import pickle

LEVELS = 16   # tile classes: 0=empty, k=tile 2^k  (k=1→2, …, k=15→32768)

# Base 4-tuple patterns (cell indices on 4×4 board, row-major 0-15).
# Symmetry expansion (below) generates all rotations + mirrors automatically.
BASE_TUPLES = [
    [0, 1, 2, 3],    # top row       → + symmetries covers all rows & columns
    [0, 1, 4, 5],    # top-left 2×2  → + symmetries covers all 2×2 squares
    [0, 1, 2, 4],    # L-shape
    [0, 1, 5, 9],    # long diagonal
]

# ── symmetry helpers ──────────────────────────────────────────────────────────

def _rot90(idx: int) -> int:
    r, c = divmod(idx, 4)
    return c * 4 + (3 - r)

def _fliph(idx: int) -> int:
    r, c = divmod(idx, 4)
    return r * 4 + (3 - c)

def _expand(base_tuples):
    """Return (lut_id, cell_indices) pairs for all unique symmetric variants."""
    pairs = []
    for lid, base in enumerate(base_tuples):
        seen = set()
        t = list(base)
        for _ in range(4):
            for variant in (t, [_fliph(i) for i in t]):
                key = tuple(variant)
                if key not in seen:
                    seen.add(key)
                    pairs.append((lid, variant[:]))
            t = [_rot90(i) for i in t]
    return pairs

_PAIRS    = _expand(BASE_TUPLES)
_LUT_SIZE = LEVELS ** 4   # 65 536 entries per table (4 cells × 16 levels)

# ── encoding ──────────────────────────────────────────────────────────────────

def _encode(flat, idxs) -> int:
    """Convert tile values at tuple positions into a single LUT index."""
    code = 0
    for i in idxs:
        v = int(flat[i])
        code = code * LEVELS + (v.bit_length() - 1 if v > 0 else 0)
    return code

# ── agent ─────────────────────────────────────────────────────────────────────

class NTupleAgent:
    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.luts  = [np.zeros(_LUT_SIZE, dtype=np.float64) for _ in BASE_TUPLES]

    def value(self, board) -> float:
        flat = board.flatten()
        return float(sum(self.luts[lid][_encode(flat, t)] for lid, t in _PAIRS))

    def act(self, env) -> int:
        """Greedy: pick action that maximises immediate reward + next-state value."""
        best_v = float("-inf")
        best_a = None
        for a in env.valid_actions():
            new_board, gained = env._apply(a)
            v = gained + self.value(new_board)
            if v > best_v:
                best_v = v
                best_a = a
        return best_a

    def learn(self, board, reward: float, next_board, done: bool):
        """TD(0) update."""
        v_s  = self.value(board)
        v_s1 = 0.0 if done else self.value(next_board)
        delta = reward + v_s1 - v_s
        upd   = self.alpha * delta / len(_PAIRS)
        flat  = board.flatten()
        for lid, t in _PAIRS:
            self.luts[lid][_encode(flat, t)] += upd

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self.luts, f)

    def load(self, path: str):
        with open(path, "rb") as f:
            self.luts = pickle.load(f)
