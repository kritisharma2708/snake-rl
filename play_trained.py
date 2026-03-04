"""Watch a trained DQN agent play Snake visually."""

import argparse

import pygame
import torch

from snake_rl import SnakeEnv, Renderer
from snake_rl.model import Linear_QNet


def play(model_path="models/best_model.pth", num_games=5, fps=10):
    model = Linear_QNet.load(model_path)
    env = SnakeEnv()
    renderer = Renderer(env, fps=fps)

    games_played = 0
    total_score = 0
    state = env.reset()
    running = True

    while running and games_played < num_games:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    running = False

        if not running:
            break

        if not env.done:
            state_tensor = torch.tensor(state, dtype=torch.float)
            with torch.no_grad():
                prediction = model(state_tensor)
            action = int(torch.argmax(prediction).item())
            state, reward, done, info = env.step(action)
        else:
            score = info["score"]
            total_score += score
            games_played += 1
            print(f"Game {games_played}: Score {score}")

            if games_played < num_games:
                state = env.reset()

        renderer.draw()
        renderer.tick()

    renderer.close()

    if games_played > 0:
        print(f"\nAverage score: {total_score / games_played:.1f} over {games_played} games")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Watch trained Snake agent")
    parser.add_argument(
        "--model", default="models/best_model.pth", help="Path to model weights"
    )
    parser.add_argument(
        "--games", type=int, default=5, help="Number of games to play (default: 5)"
    )
    parser.add_argument(
        "--fps", type=int, default=10, help="Frames per second (default: 10)"
    )
    args = parser.parse_args()
    play(model_path=args.model, num_games=args.games, fps=args.fps)
