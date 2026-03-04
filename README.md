# Snake RL

A Snake game powered by a Deep Q-Network (DQN) agent, built with PyTorch and Pygame. Play it yourself, watch the AI play, or go head-to-head against the trained agent in split-screen mode.

![Training Progress](training_progress.png)

## How It Works

### Environment

The game runs on a 20x20 grid. The snake starts at the center facing right with a length of 3. Each step, the agent chooses one of three relative actions: go **straight**, turn **right**, or turn **left**. The episode ends if the snake hits a wall, collides with itself, or goes 100 steps without eating.

### State Representation

The agent sees an 11-dimensional binary state vector:

| Index | Feature |
|-------|---------|
| 0-2 | Danger straight, right, left (collision one step ahead) |
| 3-6 | Current direction (one-hot: right, down, left, up) |
| 7-10 | Food direction (right, down, left, up) |

### DQN Architecture

A simple two-layer feed-forward network:

```
Input (11) → Linear (256) → ReLU → Linear (3) → Q-values
```

The agent uses **epsilon-greedy** exploration (starting at 1.0, decaying by 0.995 per episode to a minimum of 0.01). A **replay memory** of 100,000 transitions supports batch training at the end of each episode alongside online single-step updates.

### Training

The agent trains over 2,000 episodes using the Adam optimizer (lr=0.001) with MSE loss on the Bellman target (gamma=0.9). The best-scoring model is saved automatically.

**Rewards:**
- Eat food: +10
- Die (wall/self/timeout): -10
- Each step: 0

## Setup

```bash
pip install -r requirements.txt
```

Requires Python 3.8+ with PyTorch, Pygame, Matplotlib, and NumPy.

## Usage

### Train the agent

```bash
python3 train.py                  # 2000 episodes, headless
python3 train.py -n 5000          # more episodes
python3 train.py --render         # watch training live
python3 train.py --render --fps 60  # faster rendering
```

Saves `models/best_model.pth`, `models/final_model.pth`, and `training_progress.png`.

### Play as a human

```bash
python3 play_human.py
```

Arrow keys to steer, R to restart, Q/Esc to quit.

### Watch the trained agent

```bash
python3 play_trained.py
python3 play_trained.py --model models/best_model.pth --games 10 --fps 15
```

### Human vs Agent (split-screen)

```bash
python3 play_vs_agent.py
python3 play_vs_agent.py --model models/best_model.pth --fps 15
```

Two snakes side by side — you control the green snake on the left with arrow keys, the blue snake on the right is the trained DQN agent. When both snakes die, the winner is announced and a new round starts automatically. The footer tracks wins across rounds.

Controls: arrow keys to steer, R to restart both, Q/Esc to quit.

### Random baseline

```bash
python3 play_random.py
```

## Project Structure

```
snake_rl/
  snake_rl/           # Core package
    __init__.py
    constants.py      # Grid size, colors, hyperparameters
    snake_env.py      # Game environment (gym-like API)
    renderer.py       # Pygame single-window renderer
    model.py          # Linear_QNet + QTrainer
    agent.py          # DQNAgent with replay memory
  train.py            # Training loop
  play_human.py       # Human play mode
  play_trained.py     # Watch trained agent
  play_vs_agent.py    # Human vs Agent split-screen
  play_random.py      # Random baseline
  models/             # Saved model weights
  requirements.txt
```
