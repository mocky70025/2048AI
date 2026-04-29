"""
N-tuple Network training for 2048.
Usage:  python ntuple_train.py
"""

import numpy as np
import matplotlib.pyplot as plt

from env import Game2048
from ntuple_agent import NTupleAgent


N_EPISODES = 50_000
LOG_EVERY  = 1_000
SMOOTH     = 500
MODEL_PATH = "ntuple_model.pkl"


def train():
    env   = Game2048()
    agent = NTupleAgent(alpha=0.1)

    scores    = []
    max_tiles = []

    for ep in range(1, N_EPISODES + 1):
        env.reset()

        while not env.done:
            board  = env.board.copy()
            action = agent.act(env)
            _, reward, done, _ = env.step(action)
            next_board = env.board.copy()

            agent.learn(board, reward, next_board, done)

        scores.append(env.score)
        max_tiles.append(env.max_tile())

        if ep % LOG_EVERY == 0:
            avg_s  = np.mean(scores[-LOG_EVERY:])
            avg_t  = np.mean(max_tiles[-LOG_EVERY:])
            best   = int(max(max_tiles[-LOG_EVERY:]))
            r2048  = sum(1 for t in max_tiles[-LOG_EVERY:] if t >= 2048)
            r4096  = sum(1 for t in max_tiles[-LOG_EVERY:] if t >= 4096)
            print(
                f"Ep {ep:6d} | "
                f"avg score {avg_s:8.0f} | "
                f"avg tile {avg_t:6.0f} | "
                f"best {best:5d} | "
                f"2048達成: {r2048:3d}回 | "
                f"4096達成: {r4096:3d}回"
            )

    agent.save(MODEL_PATH)
    print(f"\nモデルを {MODEL_PATH} に保存しました")
    _plot(scores, max_tiles)


def _plot(scores, max_tiles):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    def mv(data):
        return np.convolve(data, np.ones(SMOOTH) / SMOOTH, mode="valid")

    axes[0].plot(mv(scores))
    axes[0].set_title(f"Score ({SMOOTH}-ep avg)")
    axes[0].set_xlabel("Episode")

    axes[1].plot(mv(max_tiles))
    axes[1].set_title(f"Max Tile ({SMOOTH}-ep avg)")
    axes[1].set_xlabel("Episode")

    plt.tight_layout()
    plt.savefig("ntuple_result.png")
    print("グラフを ntuple_result.png に保存しました")


if __name__ == "__main__":
    train()
