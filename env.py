import numpy as np


class Game2048:
    """2048 game environment."""

    def __init__(self):
        self.board = np.zeros((4, 4), dtype=np.int32)
        self.score = 0
        self.done = False

    def reset(self):
        self.board = np.zeros((4, 4), dtype=np.int32)
        self.score = 0
        self.done = False
        self._add_tile()
        self._add_tile()
        return self._state()

    def step(self, action):
        """action: 0=up, 1=down, 2=left, 3=right"""
        new_board, gained = self._apply(action)

        if np.array_equal(new_board, self.board):
            # Invalid move — board unchanged
            return self._state(), 0.0, self.done, {}

        self.board = new_board
        self.score += gained
        self._add_tile()
        self.done = len(self.valid_actions()) == 0
        return self._state(), float(gained), self.done, {}

    def valid_actions(self):
        return [a for a in range(4) if not np.array_equal(self._apply(a)[0], self.board)]

    def max_tile(self):
        return int(self.board.max())

    # ── internal ──────────────────────────────────────────────

    def _state(self):
        # One-hot: 16 cells × 16 tile-classes = 256-dim
        # class 0 = empty, class k = tile 2^k  (k=1→2, k=2→4, ..., k=15→32768)
        state = np.zeros(16 * 16, dtype=np.float32)
        for i, v in enumerate(self.board.flatten()):
            idx = int(np.log2(v)) if v > 0 else 0
            state[i * 16 + idx] = 1.0
        return state

    def _add_tile(self):
        empties = list(zip(*np.where(self.board == 0)))
        if empties:
            r, c = empties[np.random.randint(len(empties))]
            self.board[r, c] = 2 if np.random.random() < 0.9 else 4

    def _merge(self, line):
        tiles = line[line != 0]
        score = 0
        out = []
        i = 0
        while i < len(tiles):
            if i + 1 < len(tiles) and tiles[i] == tiles[i + 1]:
                val = tiles[i] * 2
                out.append(val)
                score += val
                i += 2
            else:
                out.append(tiles[i])
                i += 1
        result = np.zeros(4, dtype=np.int32)
        result[: len(out)] = out
        return result, score

    def _apply(self, action):
        b = self.board.copy()
        total = 0
        if action == 0:    # up — treat each column left-to-right
            for c in range(4):
                b[:, c], s = self._merge(b[:, c])
                total += s
        elif action == 1:  # down — reverse column, merge, reverse back
            for c in range(4):
                b[::-1, c], s = self._merge(b[::-1, c])
                total += s
        elif action == 2:  # left
            for r in range(4):
                b[r, :], s = self._merge(b[r, :])
                total += s
        elif action == 3:  # right
            for r in range(4):
                b[r, ::-1], s = self._merge(b[r, ::-1])
                total += s
        return b, total
