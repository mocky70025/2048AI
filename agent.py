import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn

from model import DQNNet


class ReplayBuffer:
    def __init__(self, capacity: int = 20_000):
        self.buf = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buf.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buf, batch_size)
        s, a, r, ns, d = zip(*batch)
        return (
            np.array(s, dtype=np.float32),
            np.array(a, dtype=np.int64),
            np.array(r, dtype=np.float32),
            np.array(ns, dtype=np.float32),
            np.array(d, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buf)


class DQNAgent:
    """
    Standard DQN with:
      - Experience Replay
      - Target Network (hard update every `target_update` steps)
      - ε-greedy exploration
      - Invalid action masking
    """

    def __init__(
        self,
        state_size: int = 256,
        n_actions: int = 4,
        lr: float = 5e-4,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.9997,  # per-episode decay (reaches ~0.05 in 10000 episodes)
        buffer_size: int = 50_000,
        batch_size: int = 128,
        target_update: int = 500,
    ):
        self.n_actions = n_actions
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update = target_update
        self._steps = 0

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.policy = DQNNet(state_size, 512, n_actions).to(self.device)
        self.target = DQNNet(state_size, 512, n_actions).to(self.device)
        self.target.load_state_dict(self.policy.state_dict())
        self.target.eval()

        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size)

    # ── action selection ──────────────────────────────────────

    def act(self, state: np.ndarray, valid_actions: list[int]) -> int:
        if random.random() < self.epsilon:
            return random.choice(valid_actions)

        s = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q = self.policy(s).squeeze()

        # Mask invalid actions with -inf so they're never chosen
        masked = torch.full((self.n_actions,), float("-inf"))
        for a in valid_actions:
            masked[a] = q[a]
        return int(masked.argmax())

    # ── learning ──────────────────────────────────────────────

    def learn(self) -> float | None:
        if len(self.buffer) < self.batch_size:
            return None

        s, a, r, ns, d = self.buffer.sample(self.batch_size)
        s  = torch.tensor(s).to(self.device)
        a  = torch.tensor(a).to(self.device)
        r  = torch.tensor(r).to(self.device)
        ns = torch.tensor(ns).to(self.device)
        d  = torch.tensor(d).to(self.device)

        q_pred = self.policy(s).gather(1, a.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            # Double DQN: policy_net selects action, target_net evaluates it
            # → prevents Q値の過大評価 (overestimation bias)
            next_actions = self.policy(ns).argmax(1, keepdim=True)
            q_next = self.target(ns).gather(1, next_actions).squeeze(1)
            q_target = r + self.gamma * q_next * (1.0 - d)

        loss = nn.SmoothL1Loss()(q_pred, q_target)  # Huber loss — more stable than MSE
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self._steps += 1
        if self._steps % self.target_update == 0:
            self.target.load_state_dict(self.policy.state_dict())

        return loss.detach().item()

    def step_epsilon(self):
        """Call once per episode to decay ε."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
