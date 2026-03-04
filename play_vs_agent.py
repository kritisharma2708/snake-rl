"""Side-by-side Human vs Agent Snake."""

import argparse

import pygame
import torch

from snake_rl import SnakeEnv, Direction, Action
from snake_rl.constants import (
    BLOCK_SIZE,
    WINDOW_SIZE,
    FPS,
    COLOR_BG,
    COLOR_GRID,
    COLOR_FOOD,
    COLOR_TEXT,
    COLOR_SNAKE_HEAD,
    COLOR_SNAKE_BODY,
)
from snake_rl.model import Linear_QNet
from play_human import get_action_from_key

# Agent snake colors (blue)
AGENT_HEAD = (0, 100, 200)
AGENT_BODY = (0, 70, 160)

# Layout constants
PANEL = WINDOW_SIZE  # 400
DIVIDER_W = 4
PAD_X = 10
HEADER_H = 30
FOOTER_H = 40
WIN_W = PAD_X + PANEL + DIVIDER_W + PANEL + PAD_X  # 824
WIN_H = HEADER_H + PANEL + FOOTER_H  # 470

COLOR_GOLD = (255, 215, 0)


# ------------------------------------------------------------------
# Drawing helpers (standalone, offset-aware)
# ------------------------------------------------------------------


def draw_grid(screen, ox, oy):
    for x in range(0, PANEL + 1, BLOCK_SIZE):
        pygame.draw.line(screen, COLOR_GRID, (ox + x, oy), (ox + x, oy + PANEL))
    for y in range(0, PANEL + 1, BLOCK_SIZE):
        pygame.draw.line(screen, COLOR_GRID, (ox, oy + y), (ox + PANEL, oy + y))


def draw_snake(screen, env, ox, oy, head_color, body_color):
    for i, seg in enumerate(env.snake):
        rect = pygame.Rect(
            ox + seg.x * BLOCK_SIZE, oy + seg.y * BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE
        )
        color = head_color if i == 0 else body_color
        pygame.draw.rect(screen, color, rect)
        inner = rect.inflate(-4, -4)
        lighter = tuple(min(c + 40, 255) for c in color)
        pygame.draw.rect(screen, lighter, inner)


def draw_food(screen, env, ox, oy):
    cx = ox + env.food.x * BLOCK_SIZE + BLOCK_SIZE // 2
    cy = oy + env.food.y * BLOCK_SIZE + BLOCK_SIZE // 2
    pygame.draw.circle(screen, COLOR_FOOD, (cx, cy), BLOCK_SIZE // 2 - 2)


def draw_score(screen, env, ox, oy, font):
    text = font.render(f"Score: {env.score}", True, COLOR_TEXT)
    screen.blit(text, (ox + 5, oy + 5))


def draw_game_over(screen, env, ox, oy, waiting=False):
    overlay = pygame.Surface((PANEL, PANEL), pygame.SRCALPHA)
    overlay.fill((0, 0, 0, 180))
    screen.blit(overlay, (ox, oy))

    big = pygame.font.SysFont("arial", 36)
    med = pygame.font.SysFont("arial", 18)

    go = big.render("GAME OVER", True, COLOR_TEXT)
    screen.blit(go, (ox + PANEL // 2 - go.get_width() // 2, oy + PANEL // 2 - 40))

    info = f"Score: {env.score}"
    if waiting:
        info += "  |  Waiting..."
    t = med.render(info, True, COLOR_TEXT)
    screen.blit(t, (ox + PANEL // 2 - t.get_width() // 2, oy + PANEL // 2 + 10))


def draw_panel(screen, env, ox, oy, head_color, body_color, font, waiting=False):
    pygame.draw.rect(screen, COLOR_BG, (ox, oy, PANEL, PANEL))
    draw_grid(screen, ox, oy)
    draw_food(screen, env, ox, oy)
    draw_snake(screen, env, ox, oy, head_color, body_color)
    draw_score(screen, env, ox, oy, font)
    if env.done:
        draw_game_over(screen, env, ox, oy, waiting=waiting)


def draw_header(screen, font):
    h = font.render("HUMAN", True, COLOR_SNAKE_HEAD)
    screen.blit(h, (PAD_X + PANEL // 2 - h.get_width() // 2, 6))

    a = font.render("AGENT", True, AGENT_HEAD)
    right_cx = PAD_X + PANEL + DIVIDER_W + PANEL // 2
    screen.blit(a, (right_cx - a.get_width() // 2, 6))


def draw_divider(screen):
    pygame.draw.rect(
        screen, COLOR_GRID, (PAD_X + PANEL, 0, DIVIDER_W, HEADER_H + PANEL)
    )


def draw_footer(screen, font, rounds, human_wins, agent_wins):
    fy = HEADER_H + PANEL
    pygame.draw.rect(screen, (30, 30, 30), (0, fy, WIN_W, FOOTER_H))
    ties = rounds - human_wins - agent_wins
    text = f"Rounds: {rounds}  |  Human: {human_wins}  |  Agent: {agent_wins}  |  Ties: {ties}"
    t = font.render(text, True, COLOR_TEXT)
    screen.blit(t, (WIN_W // 2 - t.get_width() // 2, fy + FOOTER_H // 2 - t.get_height() // 2))


def draw_round_result(screen, winner):
    big = pygame.font.SysFont("arial", 48)
    msg = {"human": "HUMAN WINS!", "agent": "AGENT WINS!", "tie": "TIE!"}[winner]
    t = big.render(msg, True, COLOR_GOLD)
    screen.blit(t, (WIN_W // 2 - t.get_width() // 2, HEADER_H + PANEL // 2 - t.get_height() // 2))


# ------------------------------------------------------------------
# Main loop
# ------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Human vs Agent Snake")
    parser.add_argument(
        "--model",
        default="models/best_model.pth",
        help="Path to model weights (default: models/best_model.pth)",
    )
    parser.add_argument(
        "--fps", type=int, default=10, help="Frames per second (default: 10)"
    )
    args = parser.parse_args()

    model = Linear_QNet.load(args.model)

    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("Snake: Human vs Agent")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("arial", 20)

    human_env = SnakeEnv()
    agent_env = SnakeEnv()
    human_env.reset()
    agent_state = agent_env.reset()
    pending_action = Action.STRAIGHT

    rounds = 0
    human_wins = 0
    agent_wins = 0
    winner = None       # None | "human" | "agent" | "tie"
    banner_timer = 0    # frames remaining for winner banner

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    running = False
                elif event.key == pygame.K_r:
                    human_env.reset()
                    agent_state = agent_env.reset()
                    pending_action = Action.STRAIGHT
                    winner = None
                    banner_timer = 0
                elif not human_env.done and winner is None:
                    act = get_action_from_key(event.key, human_env.direction)
                    if act is not None:
                        pending_action = act

        if not running:
            break

        # --- Banner pause then auto-restart ---
        if winner is not None:
            banner_timer += 1
            if banner_timer >= args.fps * 2:
                human_env.reset()
                agent_state = agent_env.reset()
                pending_action = Action.STRAIGHT
                winner = None
                banner_timer = 0
        else:
            # Step human
            if not human_env.done:
                human_env.step(pending_action)
                pending_action = Action.STRAIGHT

            # Step agent
            if not agent_env.done:
                t = torch.tensor(agent_state, dtype=torch.float)
                with torch.no_grad():
                    pred = model(t)
                action = int(torch.argmax(pred).item())
                agent_state, _, _, _ = agent_env.step(action)

            # Both dead → determine winner
            if human_env.done and agent_env.done and winner is None:
                rounds += 1
                if human_env.score > agent_env.score:
                    winner = "human"
                    human_wins += 1
                elif agent_env.score > human_env.score:
                    winner = "agent"
                    agent_wins += 1
                else:
                    winner = "tie"

        # --- Draw ---
        screen.fill(COLOR_BG)
        draw_header(screen, font)
        draw_divider(screen)

        h_ox, h_oy = PAD_X, HEADER_H
        a_ox, a_oy = PAD_X + PANEL + DIVIDER_W, HEADER_H

        draw_panel(
            screen, human_env, h_ox, h_oy,
            COLOR_SNAKE_HEAD, COLOR_SNAKE_BODY, font,
            waiting=human_env.done and not agent_env.done,
        )
        draw_panel(
            screen, agent_env, a_ox, a_oy,
            AGENT_HEAD, AGENT_BODY, font,
            waiting=agent_env.done and not human_env.done,
        )

        draw_footer(screen, font, rounds, human_wins, agent_wins)

        if winner is not None:
            draw_round_result(screen, winner)

        pygame.display.flip()
        clock.tick(args.fps)

    pygame.quit()


if __name__ == "__main__":
    main()
