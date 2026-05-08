"""
Advanced Neuromorphic Robot Simulation
Features:
- Goal-seeking navigation
- Reinforcement rewards
- Spatial memory
- Dynamic obstacles
- Reward & danger zones
- SNN visualization
- Autonomous exploration
"""

import pygame
import numpy as np
import math
import sys
import random

from environment import Environment
from robot import Robot
from snn import NeuromorphicBrain


# ──────────────────────────────────────────────────────────────────────────────
# Colors
# ──────────────────────────────────────────────────────────────────────────────

BG_PANEL     = (14, 16, 24)
PANEL_BORDER = (40, 45, 65)

TEXT_COL     = (200, 210, 230)

ACCENT       = (80, 160, 255)

GREEN        = (60, 220, 120)
RED          = (255, 80, 80)
YELLOW       = (255, 200, 50)

NEURON_COLS = [
    (60, 160, 255),
    (80, 220, 160),
    (255, 160, 60),
    (255, 80, 100)
]


# ──────────────────────────────────────────────────────────────────────────────
# Simulation
# ──────────────────────────────────────────────────────────────────────────────

class Simulation:

    def __init__(self, width=900, height=650):

        pygame.init()

        self.W = width
        self.H = height

        self.PANEL_W = 260
        self.WORLD_W = width - self.PANEL_W

        self.screen = pygame.display.set_mode((width, height))

        pygame.display.set_caption(
            "Advanced Neuromorphic Robot Simulation"
        )

        self.clock = pygame.time.Clock()

        self.fps = 60

        # Fonts
        self.font_sm = pygame.font.SysFont(
            "monospace",
            11
        )

        self.font_md = pygame.font.SysFont(
            "monospace",
            13,
            bold=True
        )

        self.font_title = pygame.font.SysFont(
            "monospace",
            18,
            bold=True
        )

        # Environment
        self.env = Environment(
            width,
            height,
            self.PANEL_W
        )

        # Brain
        self.brain = NeuromorphicBrain()

        # Robot
        self.robot = Robot(
            80,
            80,
            self.brain
        )

        # Stats
        self.tick = 0
        self.goals_reached = 0

        # UI states
        self.paused = False
        self.show_help = True
        self.show_memory = True

    # ──────────────────────────────────────────────────────────────────────
    # Main Loop
    # ──────────────────────────────────────────────────────────────────────

    def run(self):

        while True:

            self._handle_events()

            if not self.paused:
                self._update()

            self._draw()

            self.clock.tick(self.fps)

    # ──────────────────────────────────────────────────────────────────────
    # Events
    # ──────────────────────────────────────────────────────────────────────

    def _handle_events(self):

        for event in pygame.event.get():

            if event.type == pygame.QUIT:

                pygame.quit()
                sys.exit()

            if event.type == pygame.KEYDOWN:

                if event.key == pygame.K_ESCAPE:

                    pygame.quit()
                    sys.exit()

                if event.key == pygame.K_SPACE:

                    self.paused = not self.paused

                if event.key == pygame.K_r:

                    self._reset()

                if event.key == pygame.K_h:

                    self.show_help = not self.show_help

                if event.key == pygame.K_m:

                    self.show_memory = not self.show_memory

    # ──────────────────────────────────────────────────────────────────────
    # Reset
    # ──────────────────────────────────────────────────────────────────────

    def _reset(self):

        self.brain = NeuromorphicBrain()

        self.robot = Robot(
            80,
            80,
            self.brain
        )

        self.tick = 0
        self.goals_reached = 0

    # ──────────────────────────────────────────────────────────────────────
    # Update
    # ──────────────────────────────────────────────────────────────────────

    def _update(self):

        self.tick += 1

        # Environment update
        self.env.update()

        # Current goal
        current_goal = (
            self.env.goals[0]
            if len(self.env.goals) > 0
            else None
        )

        # Robot update
        self.robot.update(
            self.env.all_rects(),
            self.WORLD_W,
            self.H,
            current_goal
        )

        # Robot rectangle
        robot_rect = pygame.Rect(
            self.robot.x - self.robot.radius,
            self.robot.y - self.robot.radius,
            self.robot.radius * 2,
            self.robot.radius * 2
        )

        # Reward zones
        for rz in self.env.reward_zones:

            if rz.colliderect(robot_rect):

                self.robot.reward += 0.2
                self.robot.score += 1

        # Danger zones
        for dz in self.env.danger_zones:

            if dz.colliderect(robot_rect):

                self.robot.reward -= 0.3

        # Goal check
        goal_idx = self.env.check_goal(
            self.robot.x,
            self.robot.y
        )

        if goal_idx >= 0:

            self.goals_reached += 1

            # Goal reward
            self.robot.reward += 10
            self.robot.score += 100

            # Speed boost
            self.robot.speed += 0.5

            # Randomize goal
            self.env.randomize_goal(goal_idx)

            # Small direction variation
            self.robot.angle += random.uniform(
                -0.5,
                0.5
            )

    # ──────────────────────────────────────────────────────────────────────
    # Draw
    # ──────────────────────────────────────────────────────────────────────

    def _draw(self):

        # World
        world_surface = pygame.Surface(
            (self.WORLD_W, self.H)
        )

        self.env.draw(world_surface)

        # Optional memory rendering
        if not self.show_memory:
            self.robot.memory = []

        self.robot.draw(world_surface)

        self.screen.blit(world_surface, (0, 0))

        # Side panel
        self._draw_panel()

        # Help overlay
        if self.show_help:
            self._draw_help()

        # Pause overlay
        if self.paused:
            self._draw_paused()

        pygame.display.flip()

    # ──────────────────────────────────────────────────────────────────────
    # Panel
    # ──────────────────────────────────────────────────────────────────────

    def _draw_panel(self):

        px = self.WORLD_W

        panel = pygame.Surface(
            (self.PANEL_W, self.H)
        )

        panel.fill(BG_PANEL)

        pygame.draw.line(
            panel,
            PANEL_BORDER,
            (0, 0),
            (0, self.H),
            2
        )

        y = 10

        # Brain
        y = self._draw_section_title(
            panel,
            "NEUROMORPHIC BRAIN",
            y
        )

        y = self._draw_layer_bars(
            panel,
            "SENSORY",
            self.brain.sensory.get_rates(),
            y,
            NEURON_COLS[0]
        )

        y = self._draw_layer_bars(
            panel,
            "ASSOCIATION",
            self.brain.association.get_rates(),
            y,
            NEURON_COLS[1]
        )

        y = self._draw_layer_bars(
            panel,
            "MOTOR",
            self.brain.motor.get_rates(),
            y,
            NEURON_COLS[2]
        )

        # Motor commands
        y += 8

        y = self._draw_section_title(
            panel,
            "MOTOR COMMANDS",
            y
        )

        mo = self.robot.motor_output

        for label, key, col in [

            ("← LEFT", 'left', ACCENT),

            ("→ RIGHT", 'right', ACCENT),

            ("↑ FWD", 'forward', GREEN),

            ("■ BRAKE", 'brake', RED),

        ]:

            val = mo.get(key, 0.0)

            y = self._draw_bar(
                panel,
                label,
                val,
                y,
                col
            )

        # Sensors
        y += 8

        y = self._draw_section_title(
            panel,
            "SENSOR DISTANCES",
            y
        )

        sensor_labels = [
            "F",
            "FR",
            "FL",
            "R",
            "L",
            "BR",
            "BL",
            "B"
        ]

        dists = [
            s.current_dist
            for s in self.robot.sensors
        ]

        max_d = 240.0

        for lab, d in zip(sensor_labels, dists):

            rate = 1.0 - d / max_d

            col = self._heatmap(rate)

            y = self._draw_bar(
                panel,
                lab,
                rate,
                y,
                col,
                fmt=f"{d:.0f}px"
            )

        # Stats
        y += 8

        y = self._draw_section_title(
            panel,
            "STATS",
            y
        )

        stats = [

            f"Tick       {self.tick}",

            f"Goals      {self.goals_reached}",

            f"Score      {self.robot.score}",

            f"Reward     {self.robot.reward:.2f}",

            f"Speed      {self.robot.speed:+.2f}",

            f"Angle      {math.degrees(self.robot.angle):.1f}°",

            f"Steps      {self.robot.steps}",

            f"Stuck      {self.robot.stuck_timer}",

            f"MemoryPts  {len(self.robot.memory)}"
        ]

        for line in stats:

            surf = self.font_sm.render(
                line,
                True,
                TEXT_COL
            )

            panel.blit(surf, (10, y))

            y += 16

        # Oscilloscope
        y += 6

        y = self._draw_section_title(
            panel,
            "SPIKE OSCILLOSCOPE",
            y
        )

        y = self._draw_oscilloscope(
            panel,
            y
        )

        self.screen.blit(panel, (px, 0))

    # ──────────────────────────────────────────────────────────────────────
    # UI Helpers
    # ──────────────────────────────────────────────────────────────────────

    def _draw_section_title(self, surf, title, y):

        s = self.font_md.render(
            title,
            True,
            ACCENT
        )

        surf.blit(s, (10, y))

        pygame.draw.line(
            surf,
            PANEL_BORDER,
            (10, y + 16),
            (self.PANEL_W - 10, y + 16)
        )

        return y + 22

    def _draw_bar(self, surf, label, value, y, color, fmt=None):

        lbl = self.font_sm.render(
            label,
            True,
            TEXT_COL
        )

        surf.blit(lbl, (10, y + 1))

        bar_x = 55
        bar_y = y + 3

        bar_w = self.PANEL_W - 75
        bar_h = 10

        pygame.draw.rect(
            surf,
            (30, 35, 50),
            (bar_x, bar_y, bar_w, bar_h)
        )

        fill = int(
            bar_w * np.clip(value, 0, 1)
        )

        if fill > 0:

            pygame.draw.rect(
                surf,
                color,
                (bar_x, bar_y, fill, bar_h)
            )

        if fmt:

            vs = self.font_sm.render(
                fmt,
                True,
                (150, 160, 180)
            )

            surf.blit(
                vs,
                (bar_x + bar_w + 2, y + 1)
            )

        return y + 14

    def _draw_layer_bars(self, surf, label, rates, y, color):

        s = self.font_sm.render(
            label,
            True,
            (140, 150, 170)
        )

        surf.blit(s, (10, y))

        y += 13

        bar_x = 10

        n = len(rates)

        w = (self.PANEL_W - 22) // n - 1

        for i, r in enumerate(rates):

            h = int(
                20 * np.clip(r, 0, 1)
            )

            pygame.draw.rect(
                surf,
                (30, 35, 50),
                (bar_x + i * (w + 1), y, w, 20)
            )

            if h > 0:

                pygame.draw.rect(
                    surf,
                    color,
                    (
                        bar_x + i * (w + 1),
                        y + 20 - h,
                        w,
                        h
                    )
                )

        return y + 24

    def _draw_oscilloscope(self, surf, y):

        h = 60
        w = self.PANEL_W - 20

        pygame.draw.rect(
            surf,
            (18, 22, 35),
            (10, y, w, h)
        )

        pygame.draw.rect(
            surf,
            PANEL_BORDER,
            (10, y, w, h),
            1
        )

        log = self.brain.spike_log[-w:]

        for i, entry in enumerate(log):

            mr = entry['motor']

            for j, (val, col) in enumerate(
                zip(mr, NEURON_COLS)
            ):

                py_ = y + h - int(
                    val * (h // 4) * (j + 1) % h
                )

                if 0 < py_ < y + h:

                    pygame.draw.circle(
                        surf,
                        col,
                        (10 + i, py_),
                        1
                    )

        return y + h + 4

    # ──────────────────────────────────────────────────────────────────────
    # Help
    # ──────────────────────────────────────────────────────────────────────

    def _draw_help(self):

        lines = [

            "[SPACE] Pause",

            "[R] Reset",

            "[H] Toggle Help",

            "[M] Toggle Memory",

            "[ESC] Quit"
        ]

        xs = 10

        ys = self.H - 14 * len(lines) - 5

        for line in lines:

            s = self.font_sm.render(
                line,
                True,
                (120, 130, 150)
            )

            self.screen.blit(s, (xs, ys))

            ys += 14

    # ──────────────────────────────────────────────────────────────────────
    # Pause Overlay
    # ──────────────────────────────────────────────────────────────────────

    def _draw_paused(self):

        s = self.font_title.render(
            "— PAUSED —",
            True,
            YELLOW
        )

        r = s.get_rect(
            center=(self.WORLD_W // 2, 30)
        )

        self.screen.blit(s, r)

    # ──────────────────────────────────────────────────────────────────────
    # Heatmap
    # ──────────────────────────────────────────────────────────────────────

    @staticmethod
    def _heatmap(v):

        v = np.clip(v, 0, 1)

        r = int(255 * v)
        g = int(255 * (1 - v))

        return (r, g, 50)


# ──────────────────────────────────────────────────────────────────────────────
# Run
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    sim = Simulation()

    sim.run()