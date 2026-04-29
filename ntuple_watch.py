"""
Watch the trained N-tuple agent play 2048.
Usage:  python ntuple_watch.py
"""

import sys
import time

from env import Game2048
from ntuple_agent import NTupleAgent


MODEL_PATH = "ntuple_model.pkl"
DELAY      = 0.10
N_GAMES    = 5
ACTIONS    = ["↑ UP  ", "↓ DOWN ", "← LEFT ", "→ RIGHT"]


def _draw(board, score, step, action_name):
    print("\033[H\033[J", end="")
    print(f"  Score: {score:<10} Step: {step:<6} Action: {action_name}")
    print("  ┌" + "──────┬" * 3 + "──────┐")
    for i, row in enumerate(board):
        cells = "│".join(f"\033[1m{v:^6}\033[0m" if v else "      " for v in row)
        print(f"  │{cells}│")
        if i < 3:
            print("  ├" + "──────┼" * 3 + "──────┤")
    print("  └" + "──────┴" * 3 + "──────┘")


def play(agent, game_num, total):
    env = Game2048()
    env.reset()
    step = 0
    action_name = "------"

    print(f"\n  ── Game {game_num}/{total} ──")
    time.sleep(0.8)

    while not env.done:
        _draw(env.board, env.score, step, action_name)
        time.sleep(DELAY)

        valid = env.valid_actions()
        if not valid:
            break
        action = agent.act(env)
        action_name = ACTIONS[action]
        env.step(action)
        step += 1

    _draw(env.board, env.score, step, action_name)
    print(f"\n  ゲーム終了 — Score: {env.score}  最大タイル: {env.max_tile()}")
    time.sleep(2.0)


def main():
    try:
        agent = NTupleAgent()
        agent.load(MODEL_PATH)
    except FileNotFoundError:
        print(f"エラー: '{MODEL_PATH}' が見つかりません。先に ntuple_train.py を実行してください。")
        sys.exit(1)

    print(f"モデル '{MODEL_PATH}' を読み込みました。{N_GAMES}ゲーム観戦します。")
    time.sleep(1.0)

    for i in range(1, N_GAMES + 1):
        play(agent, i, N_GAMES)

    print("\n観戦終了")


if __name__ == "__main__":
    main()
