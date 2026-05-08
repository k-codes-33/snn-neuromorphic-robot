"""
Advanced 2D simulation environment with:
- Dynamic obstacles
- Goal system
- Reward zones
- Danger zones
- Animated environment
"""

import pygame
import numpy as np
import random


# ──────────────────────────────────────────────────────────────────────────────
# Colors
# ──────────────────────────────────────────────────────────────────────────────

WALL_COLOR      = (60, 60, 80)
OBSTACLE_COLOR  = (100, 80, 60)

GOAL_COLOR      = (40, 180, 100)

FLOOR_COLOR     = (20, 22, 30)
GRID_COLOR      = (30, 33, 45)

REWARD_COLOR    = (80, 120, 255)
DANGER_COLOR    = (220, 70, 70)


# ──────────────────────────────────────────────────────────────────────────────
# Obstacle
# ──────────────────────────────────────────────────────────────────────────────

class Obstacle:

    def __init__(self, x, y, w, h, dynamic=False):

        self.rect = pygame.Rect(x, y, w, h)

        self.dynamic = dynamic

        # Dynamic movement
        self.vx = random.choice([-1, 1]) * random.uniform(0.2, 0.8)
        self.vy = random.choice([-1, 1]) * random.uniform(0.2, 0.8)

    def update(self, world_w, world_h):

        if not self.dynamic:
            return

        self.rect.x += self.vx
        self.rect.y += self.vy

        # Bounce from walls
        if self.rect.left < 20 or self.rect.right > world_w - 20:
            self.vx *= -1

        if self.rect.top < 20 or self.rect.bottom > world_h - 20:
            self.vy *= -1

    def draw(self, surface):

        pygame.draw.rect(surface, OBSTACLE_COLOR, self.rect)

        pygame.draw.rect(
            surface,
            (140, 110, 80),
            self.rect,
            2
        )


# ──────────────────────────────────────────────────────────────────────────────
# Goal
# ──────────────────────────────────────────────────────────────────────────────

class Goal:

    def __init__(self, x, y, radius=20):

        self.x = x
        self.y = y

        self.radius = radius

        self.pulse = 0

    def update(self):

        self.pulse = (self.pulse + 0.05) % (2 * np.pi)

    def draw(self, surface):

        r = int(self.radius + 4 * np.sin(self.pulse))

        alpha_surf = pygame.Surface(
            (r * 2 + 4, r * 2 + 4),
            pygame.SRCALPHA
        )

        pygame.draw.circle(
            alpha_surf,
            (*GOAL_COLOR, 80),
            (r + 2, r + 2),
            r + 2
        )

        pygame.draw.circle(
            alpha_surf,
            (*GOAL_COLOR, 200),
            (r + 2, r + 2),
            r
        )

        surface.blit(
            alpha_surf,
            (self.x - r - 2, self.y - r - 2)
        )

    def contains(self, x, y):

        return (
            (x - self.x) ** 2 +
            (y - self.y) ** 2
        ) < self.radius ** 2


# ──────────────────────────────────────────────────────────────────────────────
# Environment
# ──────────────────────────────────────────────────────────────────────────────

class Environment:

    def __init__(self, width, height, panel_width=260):

        self.width = width
        self.height = height

        self.panel_width = panel_width

        self.world_w = width - panel_width
        self.world_h = height

        self.obstacles = []
        self.goals = []

        # AI learning zones
        self.reward_zones = []
        self.danger_zones = []

        self._build_world()

    # ──────────────────────────────────────────────────────────────────────────
    # Build World
    # ──────────────────────────────────────────────────────────────────────────

    def _build_world(self):

        W = self.world_w
        H = self.world_h

        t = 15

        # Border walls
        self.obstacles = [

            Obstacle(0, 0, W, t),
            Obstacle(0, H - t, W, t),

            Obstacle(0, 0, t, H),
            Obstacle(W - t, 0, t, H),
        ]

        # Interior maze
        interior = [

            (120, 100, 60, 120, False),
            (280, 180, 80, 25, False),

            (200, 320, 25, 100, True),

            (350, 80, 25, 160, False),

            (430, 260, 120, 25, True),

            (500, 100, 25, 120, False),

            (100, 440, 160, 25, False),

            (350, 380, 80, 80, True),

            (520, 380, 25, 140, False),

            (200, 520, 120, 25, False),

            (420, 500, 100, 25, True),

            (620, 200, 25, 200, False),

            (620, 80, 80, 25, True),
        ]

        for x, y, w, h, dynamic in interior:

            self.obstacles.append(
                Obstacle(x, y, w, h, dynamic)
            )

        # Goals
        goal_positions = [
            (650, 500),
            (660, 130),
            (70, 300)
        ]

        for gx, gy in goal_positions:

            self.goals.append(
                Goal(gx, gy)
            )

        # Reward zones
        self.reward_zones = [

            pygame.Rect(300, 300, 80, 80),
            pygame.Rect(520, 120, 60, 60)
        ]

        # Danger zones
        self.danger_zones = [

            pygame.Rect(500, 150, 100, 100),
            pygame.Rect(150, 500, 80, 80)
        ]

    # ──────────────────────────────────────────────────────────────────────────
    # Goal Randomizer
    # ──────────────────────────────────────────────────────────────────────────

    def randomize_goal(self, goal_idx):

        margin = 60

        self.goals[goal_idx].x = random.randint(
            margin,
            self.world_w - margin
        )

        self.goals[goal_idx].y = random.randint(
            margin,
            self.world_h - margin
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Utilities
    # ──────────────────────────────────────────────────────────────────────────

    def all_rects(self):

        return [o.rect for o in self.obstacles]

    # ──────────────────────────────────────────────────────────────────────────
    # Update
    # ──────────────────────────────────────────────────────────────────────────

    def update(self):

        # Animate goals
        for g in self.goals:
            g.update()

        # Update dynamic obstacles
        for o in self.obstacles:
            o.update(self.world_w, self.world_h)

    # ──────────────────────────────────────────────────────────────────────────
    # Drawing
    # ──────────────────────────────────────────────────────────────────────────

    def draw_floor(self, surface):

        surface.fill(FLOOR_COLOR)

        # Grid
        for x in range(0, self.world_w, 40):

            pygame.draw.line(
                surface,
                GRID_COLOR,
                (x, 0),
                (x, self.world_h)
            )

        for y in range(0, self.world_h, 40):

            pygame.draw.line(
                surface,
                GRID_COLOR,
                (0, y),
                (self.world_w, y)
            )

    def draw(self, surface):

        self.draw_floor(surface)

        # Reward zones
        for rz in self.reward_zones:

            pygame.draw.rect(
                surface,
                REWARD_COLOR,
                rz,
                2
            )

        # Danger zones
        for dz in self.danger_zones:

            pygame.draw.rect(
                surface,
                DANGER_COLOR,
                dz,
                2
            )

        # Goals
        for g in self.goals:
            g.draw(surface)

        # Obstacles
        for o in self.obstacles:
            o.draw(surface)

    # ──────────────────────────────────────────────────────────────────────────
    # Goal Detection
    # ──────────────────────────────────────────────────────────────────────────

    def check_goal(self, x, y):

        for i, g in enumerate(self.goals):

            if g.contains(x, y):
                return i

        return -1