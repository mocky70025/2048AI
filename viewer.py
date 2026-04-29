"""
2048 AI GUI viewer — Pygame
Usage:
  python viewer.py           # N-tuple (default, strongest)
  python viewer.py --dqn     # DQN model

Controls:
  SPACE      pause / resume
  ↑ / ↓     speed up / down
  N          new game
  Q / Esc    quit
"""

import sys
import argparse
import pygame
import torch

from env import Game2048

# ── colours (real 2048 palette) ───────────────────────────────────────────────

def _c(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))

TILE_STYLE = {
    0:     (_c("cdc1b4"), _c("776e65")),
    2:     (_c("eee4da"), _c("776e65")),
    4:     (_c("ede0c8"), _c("776e65")),
    8:     (_c("f2b179"), _c("f9f6f2")),
    16:    (_c("f59563"), _c("f9f6f2")),
    32:    (_c("f67c5f"), _c("f9f6f2")),
    64:    (_c("f65e3b"), _c("f9f6f2")),
    128:   (_c("edcf72"), _c("f9f6f2")),
    256:   (_c("edcc61"), _c("f9f6f2")),
    512:   (_c("edc850"), _c("f9f6f2")),
    1024:  (_c("edc53f"), _c("f9f6f2")),
    2048:  (_c("edc22e"), _c("f9f6f2")),
    4096:  (_c("3c3a32"), _c("f9f6f2")),
    8192:  (_c("3c3a32"), _c("f9f6f2")),
}

C_BG       = _c("faf8ef")
C_BOARD    = _c("bbada0")
C_TEXT     = _c("776e65")
C_SUBTEXT  = _c("a09080")
C_GAMEOVER = _c("f65e3b")

# ── layout ────────────────────────────────────────────────────────────────────

W, H     = 480, 580
BX, BY   = 20, 105        # board origin
BW       = W - BX * 2     # board width/height = 440
PAD      = 8
TILE     = (BW - PAD * 5) // 4   # ≈ 100

ACTIONS  = ["↑ UP", "↓ DOWN", "← LEFT", "→ RIGHT"]

# ── model loading ─────────────────────────────────────────────────────────────

def load_ntuple():
    from ntuple_agent import NTupleAgent
    agent = NTupleAgent()
    agent.load("ntuple_model.pkl")
    return agent

def load_dqn():
    from model import DQNNet
    net = DQNNet()
    net.load_state_dict(torch.load("model.pth", map_location="cpu"))
    net.eval()
    return net

def ntuple_act(agent, env):
    return agent.act(env)

def dqn_act(net, env):
    import numpy as np
    s = torch.tensor(env._state(), dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        q = net(s).squeeze()
    valid = env.valid_actions()
    masked = torch.full((4,), float("-inf"))
    for a in valid:
        masked[a] = q[a]
    return int(masked.argmax())

# ── drawing ───────────────────────────────────────────────────────────────────

def draw_tile(screen, val, x, y, fonts):
    bg, fg = TILE_STYLE.get(val, TILE_STYLE[8192])
    pygame.draw.rect(screen, bg, (x, y, TILE, TILE), border_radius=6)
    if val:
        f = fonts["sm"] if val >= 1024 else fonts["lg"]
        surf = f.render(str(val), True, fg)
        screen.blit(surf, surf.get_rect(center=(x + TILE // 2, y + TILE // 2)))

def draw(screen, env, fonts, game_num, last_action, speed, paused, label):
    screen.fill(C_BG)

    # title
    screen.blit(fonts["title"].render("2048 AI", True, C_TEXT), (BX, 12))

    # score
    screen.blit(fonts["ui"].render(f"Score: {env.score:,}", True, C_TEXT), (BX, 52))
    screen.blit(fonts["ui"].render(f"Best tile: {env.max_tile()}", True, C_TEXT), (BX + 180, 52))

    # info bar
    action_str = ACTIONS[last_action] if last_action >= 0 else "---"
    info = f"Game {game_num}   {action_str}   {speed} moves/s   [{label}]"
    screen.blit(fonts["ui"].render(info, True, C_SUBTEXT), (BX, 80))

    # board background
    pygame.draw.rect(screen, C_BOARD, (BX, BY, BW, BW), border_radius=8)

    # tiles
    for r in range(4):
        for c in range(4):
            x = BX + PAD + c * (TILE + PAD)
            y = BY + PAD + r * (TILE + PAD)
            draw_tile(screen, int(env.board[r, c]), x, y, fonts)

    # footer
    BY2 = BY + BW + 10
    if paused:
        screen.blit(fonts["lg"].render("PAUSED", True, C_TEXT),
                    fonts["lg"].render("PAUSED", True, C_TEXT).get_rect(center=(W // 2, BY2 + 20)))
    elif env.done:
        screen.blit(fonts["lg"].render(f"Game Over  max: {env.max_tile()}", True, C_GAMEOVER),
                    fonts["lg"].render(f"Game Over  max: {env.max_tile()}", True, C_GAMEOVER).get_rect(center=(W // 2, BY2 + 20)))
    else:
        hint = "SPACE: pause   ↑↓: speed   N: new game   Q: quit"
        screen.blit(fonts["hint"].render(hint, True, C_SUBTEXT),
                    fonts["hint"].render(hint, True, C_SUBTEXT).get_rect(center=(W // 2, BY2 + 20)))

    pygame.display.flip()

# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dqn", action="store_true", help="use DQN model instead of N-tuple")
    parser.add_argument("--speed", type=int, default=6)
    args = parser.parse_args()

    use_dqn = args.dqn
    label   = "DQN" if use_dqn else "N-tuple"

    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption(f"2048 AI — {label}")
    clock  = pygame.time.Clock()

    def make_font(name, size, bold=False):
        for fam in (name, "Arial", "Helvetica"):
            try:
                return pygame.font.SysFont(fam, size, bold=bold)
            except Exception:
                pass
        return pygame.font.Font(None, size)

    fonts = {
        "title": make_font("Arial", 34, bold=True),
        "lg":    make_font("Arial", 32, bold=True),
        "sm":    make_font("Arial", 22, bold=True),
        "ui":    make_font("Arial", 19),
        "hint":  make_font("Arial", 15),
    }

    try:
        model  = load_dqn() if use_dqn else load_ntuple()
        act_fn = dqn_act    if use_dqn else ntuple_act
    except FileNotFoundError as e:
        print(f"エラー: {e}")
        print("先に train.py または ntuple_train.py を実行してください。")
        sys.exit(1)

    env         = Game2048()
    env.reset()
    speed       = args.speed
    paused      = False
    game_num    = 1
    last_action = -1
    last_ms     = pygame.time.get_ticks()

    while True:
        clock.tick(60)
        now = pygame.time.get_ticks()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    pygame.quit(); sys.exit()
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_UP:
                    speed = min(speed + 2, 60)
                elif event.key == pygame.K_DOWN:
                    speed = max(speed - 2, 1)
                elif event.key == pygame.K_n:
                    env.reset(); last_action = -1; game_num += 1; last_ms = now

        interval = 1000 // speed   # ms per move

        if not paused:
            if env.done:
                if now - last_ms > 1800:
                    env.reset(); game_num += 1; last_action = -1; last_ms = now
            elif now - last_ms >= interval:
                valid = env.valid_actions()
                if valid:
                    last_action = act_fn(model, env)
                    env.step(last_action)
                last_ms = now

        draw(screen, env, fonts, game_num, last_action, speed, paused, label)


if __name__ == "__main__":
    main()
