import random
from collections import deque

import numpy as np
import torch

from .constants import (
    AGENT_BATCH_SIZE,
    AGENT_EPSILON_DECAY,
    AGENT_EPSILON_MIN,
    AGENT_EPSILON_START,
    AGENT_GAMMA,
    AGENT_LR,
    AGENT_MAX_MEMORY,
)
from .model import Linear_QNet, QTrainer


class DQNAgent:
    """DQN agent with replay memory and epsilon-greedy exploration."""

    def __init__(self):
        self.epsilon = AGENT_EPSILON_START
        self.memory = deque(maxlen=AGENT_MAX_MEMORY)
        self.model = Linear_QNet()
        self.trainer = QTrainer(self.model, lr=AGENT_LR, gamma=AGENT_GAMMA)

    def get_action(self, state):
        """Epsilon-greedy action selection. Returns action index (0, 1, or 2)."""
        if random.random() < self.epsilon:
            return random.randint(0, 2)

        state_tensor = torch.tensor(state, dtype=torch.float)
        with torch.no_grad():
            prediction = self.model(state_tensor)
        return int(torch.argmax(prediction).item())

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def train_short_memory(self, state, action, reward, next_state, done):
        """Online single-step training after every environment step."""
        self.trainer.train_step(state, action, reward, next_state, done)

    def train_long_memory(self):
        """Batch replay training at the end of each episode."""
        if len(self.memory) > AGENT_BATCH_SIZE:
            sample = random.sample(self.memory, AGENT_BATCH_SIZE)
        else:
            sample = list(self.memory)

        states, actions, rewards, next_states, dones = zip(*sample)
        self.trainer.train_step(
            np.array(states),
            np.array(actions),
            np.array(rewards),
            np.array(next_states),
            dones,
        )

    def decay_epsilon(self):
        """Decay epsilon after each episode, floored at minimum."""
        self.epsilon = max(
            AGENT_EPSILON_MIN, self.epsilon * AGENT_EPSILON_DECAY
        )
