"""Random agent — validates the SnakeEnv API and establishes a baseline."""

import argparse
import random

from snake_rl import SnakeEnv, Action, Renderer


def run_headless(num_episodes: int = 100):
    env = SnakeEnv()
    scores = []
    steps_list = []

    for _ in range(num_episodes):
        env.reset()
        total_steps = 0
        while not env.done:
            action = random.choice(list(Action))
            _, _, done, info = env.step(action)
            total_steps += 1
        scores.append(info["score"])
        steps_list.append(total_steps)

    print(f"Episodes: {num_episodes}")
    print(f"Avg score: {sum(scores) / len(scores):.2f}")
    print(f"Max score: {max(scores)}")
    print(f"Avg steps: {sum(steps_list) / len(steps_list):.1f}")


def run_visual():
    env = SnakeEnv()
    renderer = Renderer(env, fps=15)
    import pygame

    env.reset()
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_q:
                running = False

        if not env.done:
            action = random.choice(list(Action))
            env.step(action)
        else:
            # Auto-restart after a short pause
            pygame.time.wait(500)
            env.reset()

        renderer.draw()
        renderer.tick()

    renderer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Random Snake agent")
    parser.add_argument("--render", action="store_true", help="Watch the agent play")
    parser.add_argument("-n", type=int, default=100, help="Number of episodes (headless)")
    args = parser.parse_args()

    if args.render:
        run_visual()
    else:
        run_headless(args.n)
