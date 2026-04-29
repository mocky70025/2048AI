"""
DQN training for 2048.
Usage:  python train.py
"""

import numpy as np
import matplotlib.pyplot as plt
import torch

from env import Game2048
from agent import DQNAgent


N_EPISODES  = 10_000
LOG_EVERY   = 200
SMOOTH      = 100
LEARN_EVERY = 4     # call learn() every N steps (speeds up ~4x, quality unchanged)
MODEL_PATH = "model.pth"


def train():
    env   = Game2048()
    agent = DQNAgent()

    scores    = []
    max_tiles = []

    step = 0
    for ep in range(1, N_EPISODES + 1):
        state = env.reset()

        while not env.done:
            valid = env.valid_actions()
            if not valid:
                break

            action = agent.act(state, valid)
            next_state, reward, done, _ = env.step(action)

            # log2 shaping: normalizes reward scale (4-merge→2, 1024-merge→10)
            shaped = np.log2(reward + 1)
            agent.buffer.push(state, action, shaped, next_state, done)

            step += 1
            if step % LEARN_EVERY == 0:
                agent.learn()

            state = next_state

        agent.step_epsilon()   # ε decay once per episode
        scores.append(env.score)
        max_tiles.append(env.max_tile())

        if ep % LOG_EVERY == 0:
            avg_s = np.mean(scores[-LOG_EVERY:])
            avg_t = np.mean(max_tiles[-LOG_EVERY:])
            best  = int(max(max_tiles[-LOG_EVERY:]))
            print(
                f"Ep {ep:5d} | "
                f"avg score {avg_s:8.0f} | "
                f"avg tile {avg_t:6.0f} | "
                f"best tile {best:5d} | "
                f"ε {agent.epsilon:.3f}"
            )

    torch.save(agent.policy.state_dict(), MODEL_PATH)
    print(f"\nモデルを {MODEL_PATH} に保存しました")
    _plot(scores, max_tiles)


def _plot(scores, max_tiles):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    def moving_avg(data):
        return np.convolve(data, np.ones(SMOOTH) / SMOOTH, mode="valid")

    axes[0].plot(moving_avg(scores))
    axes[0].set_title(f"Score ({SMOOTH}-ep avg)")
    axes[0].set_xlabel("Episode")

    axes[1].plot(moving_avg(max_tiles))
    axes[1].set_title(f"Max Tile ({SMOOTH}-ep avg)")
    axes[1].set_xlabel("Episode")

    plt.tight_layout()
    out = "training_result.png"
    plt.savefig(out)
    print(f"グラフを {out} に保存しました")


if __name__ == "__main__":
    train()
