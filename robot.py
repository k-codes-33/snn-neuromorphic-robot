"""
Advanced intelligent robot with:
- Goal-seeking AI
- Anti-stuck escape system
- Reinforcement reward behavior
- Spatial memory
- Curiosity exploration
- Smarter obstacle avoidance
- Dynamic autonomous navigation
"""

import pygame
import numpy as np
import math
import random


# ──────────────────────────────────────────────────────────────────────────────
# Colors
# ──────────────────────────────────────────────────────────────────────────────

SENSOR_COLOR  = (80, 220, 160)

ROBOT_BODY    = (60, 160, 240)
ROBOT_OUTLINE = (120, 200, 255)

SPIKE_COLOR   = (255, 200, 50)

MEMORY_COLOR  = (100, 120, 255)


# ──────────────────────────────────────────────────────────────────────────────
# Distance Sensor
# ──────────────────────────────────────────────────────────────────────────────

class DistanceSensor:

    def __init__(self, angle_offset, max_range=240):

        self.angle_offset = angle_offset

        self.max_range = max_range

        self.current_dist = max_range

        self.hit_point = None

    def cast(self, robot_x, robot_y, robot_angle, obstacles):

        angle = robot_angle + self.angle_offset

        dx = math.cos(angle)
        dy = math.sin(angle)

        best_dist = self.max_range
        best_hit = None

        for step in range(1, int(self.max_range), 3):

            tx = robot_x + dx * step
            ty = robot_y + dy * step

            pt = pygame.Rect(tx - 1, ty - 1, 2, 2)

            hit = any(o.colliderect(pt) for o in obstacles)

            if hit:

                best_dist = step
                best_hit = (tx, ty)

                break

        self.current_dist = best_dist
        self.hit_point = best_hit

        return best_dist

    def draw(self, surface, robot_x, robot_y, robot_angle, active=False):

        angle = robot_angle + self.angle_offset

        end_x = robot_x + math.cos(angle) * self.current_dist
        end_y = robot_y + math.sin(angle) * self.current_dist

        alpha_s = pygame.Surface(surface.get_size(), pygame.SRCALPHA)

        opacity = 220 if active else 60

        c = (*SENSOR_COLOR[:3], opacity)

        pygame.draw.line(
            alpha_s,
            c,
            (int(robot_x), int(robot_y)),
            (int(end_x), int(end_y)),
            1
        )

        surface.blit(alpha_s, (0, 0))

        if self.hit_point:

            r = 4 if active else 2

            pygame.draw.circle(
                surface,
                SPIKE_COLOR if active else SENSOR_COLOR,
                (int(self.hit_point[0]), int(self.hit_point[1])),
                r
            )


# ──────────────────────────────────────────────────────────────────────────────
# Robot
# ──────────────────────────────────────────────────────────────────────────────

class Robot:

    def __init__(self, x, y, brain):

        self.x = float(x)
        self.y = float(y)

        self.angle = 0.0

        self.radius = 14

        self.brain = brain

        # Movement
        self.speed = 2.0

        self.angular_velocity = 0.0

        self.max_speed = 3.2
        self.max_omega = 0.09

        # Anti-stuck
        self.last_x = self.x
        self.last_y = self.y

        self.stuck_timer = 0

        # Reward learning
        self.reward = 0

        # Spatial memory
        self.memory = []

        # Sensors
        angles = [

            0,

            math.pi / 4,
            -math.pi / 4,

            math.pi / 2,
            -math.pi / 2,

            3 * math.pi / 4,
            -3 * math.pi / 4,

            math.pi
        ]

        self.sensors = [
            DistanceSensor(a, max_range=240)
            for a in angles
        ]

        # Outputs
        self.motor_output = {}

        # Visuals
        self.trail = []

        self.score = 0
        self.steps = 0

        self.spike_flash = 0

    # ──────────────────────────────────────────────────────────────────────────
    # Sensing
    # ──────────────────────────────────────────────────────────────────────────

    def sense(self, obstacles):

        return [
            s.cast(self.x, self.y, self.angle, obstacles)
            for s in self.sensors
        ]

    # ──────────────────────────────────────────────────────────────────────────
    # Update
    # ──────────────────────────────────────────────────────────────────────────

    def update(self, obstacles, world_w, world_h, goal=None):

        self.steps += 1

        distances = self.sense(obstacles)

        # SNN step
        self.motor_output = self.brain.step(distances)

        left = self.motor_output['left']
        right = self.motor_output['right']

        fwd = self.motor_output['forward']
        brake = self.motor_output['brake']

        # Base movement
        target_speed = max(
            1.0,
            (fwd * 1.6 - brake * 0.3)
        ) * self.max_speed

        turn = (right - left) * self.max_omega

        self.speed = 0.90 * self.speed + 0.10 * target_speed

        self.speed *= 0.985

        self.angular_velocity = turn

        # Prevent endless spinning
        self.angular_velocity *= 0.95

        # ──────────────────────────────────────────────────────────────────
        # GOAL SEEKING
        # ──────────────────────────────────────────────────────────────────

        if goal is not None:

            dx = goal.x - self.x
            dy = goal.y - self.y

            target_angle = math.atan2(dy, dx)

            angle_diff = (
                (target_angle - self.angle + math.pi)
                % (2 * math.pi)
            ) - math.pi

            # Stronger goal steering
            self.angle += angle_diff * 0.03

        # ──────────────────────────────────────────────────────────────────
        # OBSTACLE AVOIDANCE
        # ──────────────────────────────────────────────────────────────────

        front = distances[0]

        front_left = distances[1]
        front_right = distances[2]

        left_side = distances[3]
        right_side = distances[4]

        # Strong front collision prevention
        if front < 60:

            self.angle += random.uniform(-2.0, 2.0)

            self.speed *= 0.3

        # Side corrections
        if front_left < 70 or left_side < 45:

            self.angle += 0.10

        if front_right < 70 or right_side < 45:

            self.angle -= 0.10

        # Curiosity exploration
        if front > 180:

            self.angle += random.uniform(-0.02, 0.02)

        # Integrate movement
        self.angle += self.angular_velocity

        new_x = self.x + math.cos(self.angle) * self.speed
        new_y = self.y + math.sin(self.angle) * self.speed

        # Collision
        rect = pygame.Rect(
            new_x - self.radius,
            new_y - self.radius,
            self.radius * 2,
            self.radius * 2
        )

        collision = any(
            o.colliderect(rect)
            for o in obstacles
        )

        if not collision:

            self.x = new_x
            self.y = new_y

        else:

            # Escape bounce
            self.speed = -2.5

            self.angle += random.uniform(-2.8, 2.8)

            self.reward -= 1

        # ──────────────────────────────────────────────────────────────────
        # REINFORCEMENT REWARD
        # ──────────────────────────────────────────────────────────────────

        if goal is not None:

            old_dist = math.hypot(
                goal.x - self.last_x,
                goal.y - self.last_y
            )

            new_dist = math.hypot(
                goal.x - self.x,
                goal.y - self.y
            )

            if new_dist < old_dist:

                self.reward += 0.05

            else:

                self.reward -= 0.02

        # ──────────────────────────────────────────────────────────────────
        # ANTI-STUCK SYSTEM
        # ──────────────────────────────────────────────────────────────────

        movement = math.hypot(
            self.x - self.last_x,
            self.y - self.last_y
        )

        if movement < 1:

            self.stuck_timer += 1

        else:

            self.stuck_timer = 0

        # Escape behaviour
        if self.stuck_timer > 20:

            self.angle += random.uniform(
                -math.pi,
                math.pi
            )

            self.speed = -3.5

            self.reward -= 2

            self.stuck_timer = 0

        # Store previous position
        self.last_x = self.x
        self.last_y = self.y

        # ──────────────────────────────────────────────────────────────────
        # SPATIAL MEMORY
        # ──────────────────────────────────────────────────────────────────

        self.memory.append((
            int(self.x),
            int(self.y)
        ))

        if len(self.memory) > 1200:

            self.memory.pop(0)

        # World bounds
        self.x = np.clip(
            self.x,
            self.radius + 16,
            world_w - self.radius - 16
        )

        self.y = np.clip(
            self.y,
            self.radius + 16,
            world_h - self.radius - 16
        )

        # Trail
        self.trail.append((
            int(self.x),
            int(self.y)
        ))

        if len(self.trail) > 350:

            self.trail.pop(0)

        # Spike effect
        if any(self.motor_output.get('spikes', [])):

            self.spike_flash = 8

    # ──────────────────────────────────────────────────────────────────────────
    # Draw
    # ──────────────────────────────────────────────────────────────────────────

    def draw(self, surface):

        # Spatial memory map
        memory_surface = pygame.Surface(
            surface.get_size(),
            pygame.SRCALPHA
        )

        for pt in self.memory[::6]:

            pygame.draw.circle(
                memory_surface,
                (*MEMORY_COLOR, 18),
                pt,
                2
            )

        surface.blit(memory_surface, (0, 0))

        # Trail
        if len(self.trail) > 2:

            trail_surf = pygame.Surface(
                surface.get_size(),
                pygame.SRCALPHA
            )

            for i, pt in enumerate(self.trail):

                alpha = int(
                    120 * i / len(self.trail)
                )

                r = max(
                    1,
                    int(3 * i / len(self.trail))
                )

                pygame.draw.circle(
                    trail_surf,
                    (100, 180, 255, alpha),
                    pt,
                    r
                )

            surface.blit(trail_surf, (0, 0))

        # Sensors
        for s in self.sensors:

            active = s.current_dist < 60

            s.draw(
                surface,
                self.x,
                self.y,
                self.angle,
                active
            )

        # Spike glow
        if self.spike_flash > 0:

            glow = pygame.Surface(
                (80, 80),
                pygame.SRCALPHA
            )

            pygame.draw.circle(
                glow,
                (255, 220, 50, 60),
                (40, 40),
                38
            )

            surface.blit(
                glow,
                (int(self.x) - 40, int(self.y) - 40)
            )

            self.spike_flash -= 1

        # Body
        pygame.draw.circle(
            surface,
            ROBOT_BODY,
            (int(self.x), int(self.y)),
            self.radius
        )

        pygame.draw.circle(
            surface,
            ROBOT_OUTLINE,
            (int(self.x), int(self.y)),
            self.radius,
            2
        )

        # Direction line
        tip_x = self.x + math.cos(self.angle) * self.radius
        tip_y = self.y + math.sin(self.angle) * self.radius

        pygame.draw.line(
            surface,
            (255, 255, 255),
            (int(self.x), int(self.y)),
            (int(tip_x), int(tip_y)),
            3
        )