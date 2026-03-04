import pygame

from .constants import (
    BLOCK_SIZE,
    WINDOW_SIZE,
    FPS,
    COLOR_BG,
    COLOR_GRID,
    COLOR_SNAKE_HEAD,
    COLOR_SNAKE_BODY,
    COLOR_FOOD,
    COLOR_TEXT,
)


class Renderer:
    """Pygame visualizer for SnakeEnv. Reads state, never modifies it."""

    def __init__(self, env, fps: int = FPS):
        pygame.init()
        self.env = env
        self.fps = fps
        self.screen = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE))
        pygame.display.set_caption("Snake RL")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("arial", 18)

    def draw(self):
        """Render the current env state to the screen."""
        self.screen.fill(COLOR_BG)
        self._draw_grid()
        self._draw_food()
        self._draw_snake()
        self._draw_score()
        if self.env.done:
            self._draw_game_over()
        pygame.display.flip()

    def tick(self):
        """Cap the frame rate."""
        self.clock.tick(self.fps)

    def close(self):
        pygame.quit()

    # ------------------------------------------------------------------
    # Drawing helpers
    # ------------------------------------------------------------------

    def _draw_grid(self):
        for x in range(0, WINDOW_SIZE, BLOCK_SIZE):
            pygame.draw.line(self.screen, COLOR_GRID, (x, 0), (x, WINDOW_SIZE))
        for y in range(0, WINDOW_SIZE, BLOCK_SIZE):
            pygame.draw.line(self.screen, COLOR_GRID, (0, y), (WINDOW_SIZE, y))

    def _draw_snake(self):
        for i, segment in enumerate(self.env.snake):
            rect = pygame.Rect(
                segment.x * BLOCK_SIZE, segment.y * BLOCK_SIZE,
                BLOCK_SIZE, BLOCK_SIZE,
            )
            color = COLOR_SNAKE_HEAD if i == 0 else COLOR_SNAKE_BODY
            pygame.draw.rect(self.screen, color, rect)
            # Inner lighter square for texture
            inner = rect.inflate(-4, -4)
            lighter = tuple(min(c + 40, 255) for c in color)
            pygame.draw.rect(self.screen, lighter, inner)

    def _draw_food(self):
        center = (
            self.env.food.x * BLOCK_SIZE + BLOCK_SIZE // 2,
            self.env.food.y * BLOCK_SIZE + BLOCK_SIZE // 2,
        )
        pygame.draw.circle(self.screen, COLOR_FOOD, center, BLOCK_SIZE // 2 - 2)

    def _draw_score(self):
        text = self.font.render(f"Score: {self.env.score}", True, COLOR_TEXT)
        self.screen.blit(text, (5, 5))

    def _draw_game_over(self):
        overlay = pygame.Surface((WINDOW_SIZE, WINDOW_SIZE), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 180))
        self.screen.blit(overlay, (0, 0))

        big_font = pygame.font.SysFont("arial", 36)
        game_over = big_font.render("GAME OVER", True, COLOR_TEXT)
        score_text = self.font.render(
            f"Score: {self.env.score}  |  Press R to restart", True, COLOR_TEXT
        )
        self.screen.blit(
            game_over,
            (WINDOW_SIZE // 2 - game_over.get_width() // 2, WINDOW_SIZE // 2 - 40),
        )
        self.screen.blit(
            score_text,
            (WINDOW_SIZE // 2 - score_text.get_width() // 2, WINDOW_SIZE // 2 + 10),
        )
