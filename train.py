"""Training script for DQN Snake agent."""

import argparse
from collections import deque

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from snake_rl import SnakeEnv, DQNAgent, Renderer


def plot_progress(scores, mean_scores, filename="training_progress.png"):
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(scores, alpha=0.3, label="Score")
    plt.plot(mean_scores, label="Mean(100)")
    plt.xlabel("Episode")
    plt.ylabel("Score")
    plt.title("Training Progress")
    plt.legend()

    plt.subplot(1, 2, 2)
    if len(scores) >= 100:
        plt.plot(mean_scores[99:], label="Mean(100)")
        plt.xlabel("Episode")
        plt.ylabel("Mean Score")
        plt.title("Rolling Average (last 100)")
        plt.legend()

    plt.tight_layout()
    plt.savefig(filename, dpi=100)
    plt.close()


def train(num_episodes=2000, render=False, fps=30):
    import pygame

    env = SnakeEnv()
    agent = DQNAgent()
    renderer = Renderer(env, fps=fps) if render else None

    scores = []
    mean_scores = []
    recent = deque(maxlen=100)
    best_score = 0
    running = True

    for episode in range(1, num_episodes + 1):
        state = env.reset()

        while not env.done:
            # Handle pygame events in render mode
            if renderer:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                    elif event.type == pygame.KEYDOWN:
                        if event.key in (pygame.K_q, pygame.K_ESCAPE):
                            running = False
                if not running:
                    break

            action = agent.get_action(state)
            next_state, reward, done, info = env.step(action)

            agent.train_short_memory(state, action, reward, next_state, done)
            agent.remember(state, action, reward, next_state, done)

            state = next_state

            if renderer:
                renderer.draw()
                renderer.tick()

        if not running:
            break

        # End of episode
        agent.train_long_memory()
        agent.decay_epsilon()

        score = info["score"]
        scores.append(score)
        recent.append(score)
        mean_score = sum(recent) / len(recent)
        mean_scores.append(mean_score)

        # Save best model
        if score > best_score:
            best_score = score
            agent.model.save("models/best_model.pth")

        # Log every 10 episodes
        if episode % 10 == 0:
            print(
                f"Ep {episode:>5d} | "
                f"Score: {score:>3d} | "
                f"Best: {best_score:>3d} | "
                f"Mean(100): {mean_score:>6.1f} | "
                f"Eps: {agent.epsilon:.3f} | "
                f"Mem: {len(agent.memory):>6d}"
            )

        # Save plot every 50 episodes
        if episode % 50 == 0:
            plot_progress(scores, mean_scores)

        # Brief pause between episodes in render mode so you see game-over
        if renderer:
            pygame.time.wait(300)

    # Final saves
    if renderer:
        renderer.close()
    agent.model.save("models/final_model.pth")
    plot_progress(scores, mean_scores)
    print(f"\nTraining complete. Best score: {best_score}")
    print("Models saved to models/best_model.pth and models/final_model.pth")
    print("Plot saved to training_progress.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DQN Snake agent")
    parser.add_argument(
        "-n", type=int, default=2000, help="Number of episodes (default: 2000)"
    )
    parser.add_argument(
        "--render", action="store_true", help="Watch the agent train visually"
    )
    parser.add_argument(
        "--fps", type=int, default=30, help="Frames per second in render mode (default: 30)"
    )
    args = parser.parse_args()
    train(num_episodes=args.n, render=args.render, fps=args.fps)
