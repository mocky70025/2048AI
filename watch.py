"""
Watch the trained DQN agent play 2048.
Usage:  python watch.py
"""

import sys
import time
import torch

from env import Game2048
from model import DQNNet


MODEL_PATH = "model.pth"
DELAY      = 0.12   # seconds between moves
N_GAMES    = 5
ACTIONS    = ["↑ UP  ", "↓ DOWN ", "← LEFT ", "→ RIGHT"]


def _draw(board, score, step, action_name):
    print("\033[H\033[J", end="")   # clear terminal
    print(f"  Score: {score:<10} Step: {step:<6} Action: {action_name}")
    print("  ┌" + "──────┬" * 3 + "──────┐")
    for i, row in enumerate(board):
        cells = "│".join(f"\033[1m{v:^6}\033[0m" if v else "      " for v in row)
        print(f"  │{cells}│")
        if i < 3:
            print("  ├" + "──────┼" * 3 + "──────┤")
    print("  └" + "──────┴" * 3 + "──────┘")


def _best_action(net, state, valid_actions, device):
    import torch
    s = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        q = net(s).squeeze()
    masked = torch.full((4,), float("-inf"))
    for a in valid_actions:
        masked[a] = q[a]
    return int(masked.argmax())


def watch(net, device, game_num, total):
    env = Game2048()
    state = env.reset()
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
        action = _best_action(net, state, valid, device)
        action_name = ACTIONS[action]
        state, _, _, _ = env.step(action)
        step += 1

    _draw(env.board, env.score, step, action_name)
    print(f"\n  ゲーム終了 — Score: {env.score}  最大タイル: {env.max_tile()}")
    time.sleep(2.0)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        net = DQNNet().to(device)
        net.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        net.eval()
    except FileNotFoundError:
        print(f"エラー: '{MODEL_PATH}' が見つかりません。先に train.py を実行してください。")
        sys.exit(1)

    print(f"モデル '{MODEL_PATH}' を読み込みました。{N_GAMES}ゲーム観戦します。")
    time.sleep(1.0)

    for i in range(1, N_GAMES + 1):
        watch(net, device, i, N_GAMES)

    print("\n観戦終了")


if __name__ == "__main__":
    main()
