import torch
import torch.nn as nn


class DQNNet(nn.Module):
    """
    Dueling DQN.
    Input:  256-dim one-hot board state (16 cells × 16 tile classes)
    Output: 4 Q-values  Q(s,a) = V(s) + A(s,a) - mean(A(s,·))

    Dueling の利点:
      - V(s): この盤面がどれだけ良いか（行動によらない）
      - A(s,a): その行動がどれだけ V より良いか
      → 動かしても盤面が変わらない状況で V を正確に学べる
    """

    def __init__(self, state_size: int = 256, hidden: int = 512, n_actions: int = 4):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(state_size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.value = nn.Sequential(
            nn.Linear(hidden, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )
        self.advantage = nn.Sequential(
            nn.Linear(hidden, 256),
            nn.ReLU(),
            nn.Linear(256, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.feature(x)
        v = self.value(f)
        a = self.advantage(f)
        return v + (a - a.mean(dim=1, keepdim=True))
