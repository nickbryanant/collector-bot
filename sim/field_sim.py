"""Closed-loop field simulator for Collector Bot.

Renders an overhead camera view of the field -- red cubes, the robot with its
ArUco marker (ID 0) on top, and the opponent-zone marker (ID 23) -- and moves
the simulated robot according to the one-letter commands it receives over the
(fake) serial link. Commands take effect after a configurable latency, like a
real camera -> PC -> Bluetooth -> STM32 chain.

Image coordinates: x right, y down. Heading 0 points along +x; turning right
(clockwise on screen, seen from above) increases the heading angle.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

W, H = 1280, 720
YELLOW = (30, 190, 210)      # BGR
BLUE = (190, 110, 30)
CUBE = (40, 40, 170)
BODY = (55, 55, 55)


def marker_patch(marker_id: int, side: int, border: int) -> np.ndarray:
    m = cv2.aruco.generateImageMarker(DICT, marker_id, side)
    p = np.full((side + 2 * border, side + 2 * border), 255, np.uint8)
    p[border:border + side, border:border + side] = m
    return cv2.cvtColor(p, cv2.COLOR_GRAY2BGR)


def paste_rotated(canvas, patch, cx, cy, heading):
    """Paste patch centred at (cx, cy) with its top edge facing `heading` (rad)."""
    ph, pw = patch.shape[:2]
    # Unrotated, the top edge faces -y, i.e. heading -pi/2.
    delta = heading + math.pi / 2                    # clockwise on screen
    d = int(math.ceil(math.hypot(pw, ph))) + 2
    M = cv2.getRotationMatrix2D((pw / 2, ph / 2), -math.degrees(delta), 1.0)
    M[0, 2] += d / 2 - pw / 2
    M[1, 2] += d / 2 - ph / 2
    warped = cv2.warpAffine(patch, M, (d, d), flags=cv2.INTER_LINEAR)
    mask = cv2.warpAffine(np.full((ph, pw), 255, np.uint8), M, (d, d),
                          flags=cv2.INTER_NEAREST) > 127
    x0, y0 = int(round(cx - d / 2)), int(round(cy - d / 2))
    xa, ya = max(x0, 0), max(y0, 0)
    xb, yb = min(x0 + d, canvas.shape[1]), min(y0 + d, canvas.shape[0])
    if xa >= xb or ya >= yb:
        return
    roi = canvas[ya:yb, xa:xb]
    sub_m = mask[ya - y0:yb - y0, xa - x0:xb - x0]
    roi[sub_m] = warped[ya - y0:yb - y0, xa - x0:xb - x0][sub_m]


def rotated_rect(cx, cy, length, width, heading):
    c, s = math.cos(heading), math.sin(heading)
    pts = []
    for a, b in ((length / 2, width / 2), (length / 2, -width / 2),
                 (-length / 2, -width / 2), (-length / 2, width / 2)):
        pts.append((cx + a * c - b * s, cy + a * s + b * c))
    return np.array(pts, np.int32)


@dataclass
class Cube:
    x: float
    y: float
    angle: float
    collected_at: float | None = None


@dataclass
class FieldSim:
    seed: int = 0
    n_cubes: int = 8
    dt: float = 1 / 30
    speed: float = 120.0          # px/s when driving forward
    turn_rate: float = 150.0      # deg/s when turning
    latency_frames: int = 2       # frames between a command being sent and acting
    noise: float = 4.0            # camera noise (std of pixel noise)
    dropout: float = 0.0          # chance per frame that the robot marker is unreadable
    robot_len: float = 110
    robot_wid: float = 90
    marker_side: int = 60
    marker_border: int = 10
    zone: tuple = (1120, 600)     # opponent-zone marker centre (blue half)
    zone_marker_side: int = 70

    t: float = 0.0
    cubes: list = field(default_factory=list)

    def __post_init__(self):
        rng = np.random.default_rng(self.seed)
        self.rng = rng
        self.x, self.y = float(rng.uniform(250, 450)), float(rng.uniform(200, 300))
        self.heading = float(rng.uniform(-math.pi, math.pi))
        self.cubes = []
        while len(self.cubes) < self.n_cubes:
            cx, cy = rng.uniform(80, W - 220), rng.uniform(70, H - 70)
            if math.hypot(cx - self.x, cy - self.y) < 140:
                continue
            if math.hypot(cx - self.zone[0], cy - self.zone[1]) < 120:
                continue
            if any(math.hypot(cx - c.x, cy - c.y) < 60 for c in self.cubes):
                continue
            self.cubes.append(Cube(cx, cy, float(rng.uniform(0, 90))))
        self.pending = [("S", 0.0)]
        self.active = "S"
        self.received = []          # (time, command) for every byte received
        self.robot_patch = marker_patch(0, self.marker_side, self.marker_border)
        self.zone_patch = marker_patch(23, self.zone_marker_side, 12)
        self.base = np.zeros((H, W, 3), np.uint8)
        self.base[: H // 2] = YELLOW
        self.base[H // 2:] = BLUE
        self.path = 0.0
        # Camera noise: a small bank of pre-generated frames, applied with
        # saturating add/subtract (much faster than fresh noise every frame).
        self.noise_bank = []
        for _ in range(6):
            n = rng.normal(0, self.noise, (H, W, 3))
            self.noise_bank.append((np.clip(n, 0, 255).astype(np.uint8),
                                    np.clip(-n, 0, 255).astype(np.uint8)))
        self.frame_no = 0

    # ---- serial side -------------------------------------------------------
    def receive(self, data: bytes):
        for ch in data.decode("ascii", "replace"):
            self.received.append((self.t, ch))
            self.pending.append((ch, self.t + self.latency_frames * self.dt))

    # ---- physics -----------------------------------------------------------
    def step(self):
        self.t += self.dt
        while self.pending and self.pending[0][1] <= self.t:
            self.active = self.pending.pop(0)[0]
        if self.active == "F":
            dx = math.cos(self.heading) * self.speed * self.dt
            dy = math.sin(self.heading) * self.speed * self.dt
            nx = min(max(self.x + dx, 75), W - 75)
            ny = min(max(self.y + dy, 75), H - 75)
            self.path += math.hypot(nx - self.x, ny - self.y)
            self.x, self.y = nx, ny
        elif self.active == "R":
            self.heading += math.radians(self.turn_rate) * self.dt
        elif self.active == "L":
            self.heading -= math.radians(self.turn_rate) * self.dt
        self.heading = (self.heading + math.pi) % (2 * math.pi) - math.pi
        self._interact()

    def _interact(self):
        """Collect cubes at the front roller; push any other cube the body touches."""
        c, s = math.cos(self.heading), math.sin(self.heading)
        half_l, half_w, cube_half = self.robot_len / 2, self.robot_wid / 2, 13
        for cube in self.cubes:
            if cube.collected_at is not None:
                continue
            dx, dy = cube.x - self.x, cube.y - self.y
            u = dx * c + dy * s            # along the heading
            v = -dx * s + dy * c           # sideways
            # Brush roller spans the front edge, slightly narrower than the body.
            if half_l - 10 <= u <= half_l + 16 and abs(v) <= half_w - 8:
                cube.collected_at = self.t
                continue
            hl, hw = half_l + cube_half, half_w + cube_half
            if abs(u) < hl and abs(v) < hw:      # overlapping the body: pushed out
                if hl - abs(u) < hw - abs(v):
                    u = math.copysign(hl, u)
                else:
                    v = math.copysign(hw, v)
                cube.x = min(max(self.x + u * c - v * s, 15), W - 15)
                cube.y = min(max(self.y + u * s + v * c, 15), H - 15)

    # ---- camera ------------------------------------------------------------
    def render(self) -> np.ndarray:
        img = self.base.copy()
        paste_rotated(img, self.zone_patch, *self.zone, 0.0)
        for c in self.cubes:
            if c.collected_at is None:
                box = cv2.boxPoints(((c.x, c.y), (26, 26), c.angle)).astype(np.int32)
                cv2.fillConvexPoly(img, box, CUBE, lineType=cv2.LINE_AA)
        body = rotated_rect(self.x, self.y, self.robot_len, self.robot_wid, self.heading)
        cv2.fillConvexPoly(img, body, BODY, lineType=cv2.LINE_AA)
        paste_rotated(img, self.robot_patch, self.x, self.y, self.heading)
        if self.dropout and self.rng.random() < self.dropout:
            # Smear the marker (motion blur / glare) so this frame can't be decoded.
            r = int(self.marker_side * 0.75)
            x0, y0 = int(self.x) - r, int(self.y) - r
            roi = img[max(y0, 0):int(self.y) + r, max(x0, 0):int(self.x) + r]
            roi[:] = cv2.blur(roi, (25, 25))
        if self.noise:
            pos, neg = self.noise_bank[self.frame_no % len(self.noise_bank)]
            img = cv2.subtract(cv2.add(img, pos), neg)
        self.frame_no += 1
        return cv2.GaussianBlur(img, (3, 3), 0)

    # ---- results -----------------------------------------------------------
    def collected(self) -> int:
        return sum(c.collected_at is not None for c in self.cubes)

    def dist_to_zone(self) -> float:
        return math.hypot(self.x - self.zone[0], self.y - self.zone[1])
