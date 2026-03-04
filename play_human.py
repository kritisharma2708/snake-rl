"""Play Snake with arrow keys. Demonstrates the renderer + env together."""

import pygame

from snake_rl import SnakeEnv, Direction, Action, Renderer


def get_action_from_key(key: int, current_dir: Direction):
    """Map an arrow key to a relative action based on current direction."""
    key_to_abs = {
        pygame.K_RIGHT: Direction.RIGHT,
        pygame.K_DOWN: Direction.DOWN,
        pygame.K_LEFT: Direction.LEFT,
        pygame.K_UP: Direction.UP,
    }
    if key not in key_to_abs:
        return None

    target = key_to_abs[key]
    if target == current_dir:
        return Action.STRAIGHT
    elif target == Direction((current_dir + 1) % 4):
        return Action.TURN_RIGHT
    elif target == Direction((current_dir - 1) % 4):
        return Action.TURN_LEFT
    else:
        # Reverse direction — ignore (go straight instead)
        return Action.STRAIGHT


def main():
    env = SnakeEnv()
    renderer = Renderer(env)
    env.reset()

    running = True
    pending_action: Action = Action.STRAIGHT

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    running = False
                elif event.key == pygame.K_r:
                    env.reset()
                    pending_action = Action.STRAIGHT
                else:
                    action = get_action_from_key(event.key, env.direction)
                    if action is not None:
                        pending_action = action

        if not env.done:
            env.step(pending_action)
            pending_action = Action.STRAIGHT  # default to straight next frame

        renderer.draw()
        renderer.tick()

    renderer.close()


if __name__ == "__main__":
    main()
