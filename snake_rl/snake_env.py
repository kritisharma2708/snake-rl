from __future__ import annotations

import random
from enum import IntEnum
from typing import NamedTuple, Optional

from .constants import GRID_SIZE, REWARD_EAT, REWARD_DIE, REWARD_STEP, MAX_STEPS_PER_FOOD


class Direction(IntEnum):
    """Clockwise ordering so turn-right = (dir + 1) % 4."""
    RIGHT = 0
    DOWN = 1
    LEFT = 2
    UP = 3


class Action(IntEnum):
    STRAIGHT = 0
    TURN_RIGHT = 1
    TURN_LEFT = 2


class Point(NamedTuple):
    x: int
    y: int


# Direction vectors indexed by Direction value
_DIR_VECTORS = {
    Direction.RIGHT: Point(1, 0),
    Direction.DOWN: Point(0, 1),
    Direction.LEFT: Point(-1, 0),
    Direction.UP: Point(0, -1),
}


class SnakeEnv:
    """Core Snake game with a Gym-like RL interface.

    All coordinates are in grid cells (0..GRID_SIZE-1).
    Rendering is handled externally by Renderer — this class never opens a window.
    """

    def __init__(self, grid_size: int = GRID_SIZE, seed: Optional[int] = None):
        self.grid_size = grid_size
        self._rng = random.Random(seed)
        # Public read-only state (set in reset)
        self.snake: list[Point] = []
        self.direction: Direction = Direction.RIGHT
        self.food: Point = Point(0, 0)
        self.score: int = 0
        self.steps: int = 0
        self.steps_since_food: int = 0
        self.done: bool = True
        self.reset()

    # ------------------------------------------------------------------
    # Public RL interface
    # ------------------------------------------------------------------

    def reset(self) -> list[int]:
        """Reset the environment. Returns initial state (11 ints)."""
        mid = self.grid_size // 2
        self.direction = Direction.RIGHT
        self.snake = [
            Point(mid, mid),
            Point(mid - 1, mid),
            Point(mid - 2, mid),
        ]
        self.score = 0
        self.steps = 0
        self.steps_since_food = 0
        self.done = False
        self._place_food()
        return self.get_state()

    def step(self, action: int) -> tuple[list[int], float, bool, dict]:
        """Take one step. Returns (state, reward, done, info)."""
        if self.done:
            raise RuntimeError("Episode is done. Call reset() first.")

        # Resolve new direction from relative action
        self.direction = self._resolve_direction(action)

        # Move the snake
        self._move()
        self.steps += 1
        self.steps_since_food += 1

        # Check collisions
        reward = REWARD_STEP
        if self._is_collision(self.snake[0]):
            reward = REWARD_DIE
            self.done = True
        elif self.steps_since_food >= MAX_STEPS_PER_FOOD:
            reward = REWARD_DIE
            self.done = True
        elif self.snake[0] == self.food:
            self.score += 1
            reward = REWARD_EAT
            self.steps_since_food = 0
            self._grow()
            self._place_food()

        info = {"score": self.score, "steps": self.steps}
        return self.get_state(), reward, self.done, info

    def get_state(self) -> list[int]:
        """Compute the 11-value boolean state representation.

        [0-2]  danger straight, danger right, danger left
        [3-6]  direction one-hot: right, down, left, up
        [7-10] food relative: right, down, left, up
        """
        head = self.snake[0]

        # Direction vectors for straight, right, left
        dir_s = _DIR_VECTORS[self.direction]
        dir_r = _DIR_VECTORS[Direction((self.direction + 1) % 4)]
        dir_l = _DIR_VECTORS[Direction((self.direction - 1) % 4)]

        state = [
            # Danger
            int(self._is_collision(Point(head.x + dir_s.x, head.y + dir_s.y))),
            int(self._is_collision(Point(head.x + dir_r.x, head.y + dir_r.y))),
            int(self._is_collision(Point(head.x + dir_l.x, head.y + dir_l.y))),
            # Direction one-hot
            int(self.direction == Direction.RIGHT),
            int(self.direction == Direction.DOWN),
            int(self.direction == Direction.LEFT),
            int(self.direction == Direction.UP),
            # Food relative position
            int(self.food.x > head.x),   # food is right
            int(self.food.y > head.y),   # food is down
            int(self.food.x < head.x),   # food is left
            int(self.food.y < head.y),   # food is up
        ]
        return state

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _resolve_direction(self, action: int) -> Direction:
        if action == Action.STRAIGHT:
            return self.direction
        elif action == Action.TURN_RIGHT:
            return Direction((self.direction + 1) % 4)
        else:  # TURN_LEFT
            return Direction((self.direction - 1) % 4)

    def _move(self):
        """Advance the head by one cell; drop the tail."""
        head = self.snake[0]
        d = _DIR_VECTORS[self.direction]
        new_head = Point(head.x + d.x, head.y + d.y)
        self.snake.insert(0, new_head)
        self.snake.pop()

    def _grow(self):
        """Add a segment at the tail (duplicate last element)."""
        self.snake.append(self.snake[-1])

    def _is_collision(self, point: Point) -> bool:
        """Check if a point hits a wall or the snake's body."""
        if point.x < 0 or point.x >= self.grid_size:
            return True
        if point.y < 0 or point.y >= self.grid_size:
            return True
        if point in self.snake[1:]:
            return True
        return False

    def _place_food(self):
        """Place food on a random empty cell."""
        occupied = set(self.snake)
        while True:
            p = Point(
                self._rng.randint(0, self.grid_size - 1),
                self._rng.randint(0, self.grid_size - 1),
            )
            if p not in occupied:
                self.food = p
                return
