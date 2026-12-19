#!/usr/bin/env python3
"""Collector Bot -- overhead-camera vision and control.

An overhead USB camera watches the field. Every frame this script

  1. finds the red cubes by colour (HSV threshold),
  2. finds the robot by the ArUco marker on its top (ID 0, DICT_4X4_50) and
     reads the robot's position and heading from the marker's corners,
  3. steers the robot to a cube with one-letter commands sent over HC-05
     Bluetooth serial to the robot's STM32, and
  4. after GO_TO_ZONE_AFTER seconds of match time, stops collecting and
     drives to the opponent-zone marker (ID 23), then stops there.

Commands sent to the robot:  F forward   L turn left   R turn right   S stop

Keys:  SPACE  start / pause (the match clock pauses too)
       Q/Esc  quit (the robot is sent S first)

Usage:
    python bot.py                          # camera 2, HC-05 on COM6
    python bot.py --camera 0 --port COM5
    python bot.py --no-serial              # vision only; print the commands
    python bot.py --video match.mp4        # replay a recording
"""
from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass

import cv2
import numpy as np

try:
    import serial
except ImportError:          # only needed when talking to the robot
    serial = None

# =============================================================================
# SETTINGS
# =============================================================================
# Markers (print them with make_marker.py)
ROBOT_MARKER_ID = 0          # on top of the robot; the marker's top edge = robot front
ZONE_MARKER_ID = 23          # placed in the opponent zone

# Match
GO_TO_ZONE_AFTER = 80.0      # s of match time; then drive to the opponent zone
ZONE_REACHED_PX = 50         # robot centre this close to the zone marker = arrived

# Steering. Angles are between the robot's heading and the line to its target.
MAX_ANGLE_FORWARD = 25       # drive forward when the target is within this (deg)
TURN_UNTIL_ANGLE = 20        # once turning, keep turning until within this (deg)
CUBE_COLLECT_DISTANCE = 60   # px from the robot centre; shown as CLOSE TO CUBE
MARKER_HOLD_S = 0.15         # keep the last robot pose through a marker dropout this short

# Red cubes. OpenCV HSV: H 0-179, S and V 0-255. Red wraps around, so two ranges.
RED_RANGES = (((0, 110, 50), (10, 255, 255)),
              ((170, 110, 50), (180, 255, 255)))
CUBE_MIN_AREA = 100          # px^2
CUBE_ASPECT = (0.6, 1.8)     # allowed width/height of a cube's bounding box

# Camera and Bluetooth
CAMERA_INDEX = 2
FRAME_SIZE = (1280, 720)
SERIAL_PORT = "COM6"
BAUD = 9600
RECONNECT_EVERY_S = 2.0      # retry a lost HC-05 at most this often (never blocks the loop)
CAMERA_GIVE_UP_S = 3.0       # quit if the camera returns nothing for this long

WINDOW = "Robot Vision"

# Match states
COLLECT, GO_TO_ZONE, IN_ZONE = "COLLECT", "GO_TO_ZONE", "IN_ZONE"


# =============================================================================
# VISION
# =============================================================================
@dataclass(frozen=True)
class Cube:
    x: int          # bounding box
    y: int
    w: int
    h: int

    @property
    def center(self) -> tuple[int, int]:
        return self.x + self.w // 2, self.y + self.h // 2


def detect_cubes(frame: np.ndarray) -> list[Cube]:
    """Red cubes in a BGR frame."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = None
    for lo, hi in RED_RANGES:
        m = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        mask = m if mask is None else cv2.bitwise_or(mask, m)
    mask = cv2.GaussianBlur(mask, (7, 7), 0)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, np.ones((4, 4), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cubes = []
    for cnt in contours:
        if cv2.contourArea(cnt) < CUBE_MIN_AREA:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        if h == 0 or not CUBE_ASPECT[0] <= w / h <= CUBE_ASPECT[1]:
            continue
        cubes.append(Cube(x, y, w, h))
    return cubes


def make_detector() -> cv2.aruco.ArucoDetector:
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    return cv2.aruco.ArucoDetector(dictionary, params)


def detect_markers(frame: np.ndarray, detector) -> dict[int, np.ndarray]:
    """ArUco marker id -> its 4 corners (float32, shape 4x2), in OpenCV order:
    top-left, top-right, bottom-right, bottom-left of the printed marker."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners, strict=True)}


def marker_pose(pts: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]]:
    """(centre, front) of a marker: front is the middle of its top edge."""
    center = ((pts[0][0] + pts[2][0]) / 2, (pts[0][1] + pts[2][1]) / 2)
    front = ((pts[0][0] + pts[1][0]) / 2, (pts[0][1] + pts[1][1]) / 2)
    return center, front


def marker_center(pts: np.ndarray) -> tuple[float, float]:
    return float(pts[:, 0].mean()), float(pts[:, 1].mean())


def dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def angle_to(center, front, target) -> float:
    """Signed angle in degrees from the robot's heading to the target.
    Positive = target is clockwise on screen = turn right."""
    hx, hy = front[0] - center[0], front[1] - center[1]
    tx, ty = target[0] - center[0], target[1] - center[1]
    if (hx == 0 and hy == 0) or (tx == 0 and ty == 0):
        return 0.0
    return math.degrees(math.atan2(hx * ty - hy * tx, hx * tx + hy * ty))


# =============================================================================
# DECISIONS
# =============================================================================
@dataclass
class Decision:
    command: str | None                  # None = send nothing (paused)
    target: tuple[float, float] | None = None
    angle: float | None = None
    distance: float | None = None
    note: str = ""


class MatchClock:
    """Match time that stands still while the match is paused."""

    def __init__(self):
        self.started = False
        self.elapsed_before = 0.0        # time banked before the current run
        self.run_start = None            # monotonic time the current run began

    def resume(self, now: float):
        self.started = True
        if self.run_start is None:
            self.run_start = now

    def pause(self, now: float):
        if self.run_start is not None:
            self.elapsed_before += now - self.run_start
            self.run_start = None

    def elapsed(self, now: float) -> float:
        running = now - self.run_start if self.run_start is not None else 0.0
        return self.elapsed_before + running


class Brain:
    """Turns what the camera sees into a drive command."""

    def __init__(self):
        self.state = COLLECT
        self.turning = False             # mid-turn: keep turning down to TURN_UNTIL_ANGLE
        self.pose = None                 # (centre, front) of the robot
        self.pose_time = -math.inf
        self.zone = None                 # last seen zone-marker centre (it does not move)

    def observe(self, now: float, markers: dict[int, np.ndarray]):
        """Update the robot pose and zone position. Safe to call while paused."""
        if ROBOT_MARKER_ID in markers:
            self.pose = marker_pose(markers[ROBOT_MARKER_ID])
            self.pose_time = now
        elif now - self.pose_time > MARKER_HOLD_S:
            self.pose = None
        if ZONE_MARKER_ID in markers:
            # Remembered: the robot's own body covers this marker as it arrives.
            self.zone = marker_center(markers[ZONE_MARKER_ID])

    def decide(self, elapsed: float, cubes: list[Cube]) -> Decision:
        if self.state == COLLECT and elapsed >= GO_TO_ZONE_AFTER:
            self.state = GO_TO_ZONE
            self.turning = False
        if self.state == IN_ZONE:
            return Decision("S", note="in zone")
        if self.pose is None:
            self.turning = False
            return Decision("S", note="robot marker not seen")
        center, front = self.pose

        if self.state == GO_TO_ZONE:
            if self.zone is None:
                return Decision("S", note="zone marker not seen yet")
            d = dist(center, self.zone)
            if d < ZONE_REACHED_PX:
                self.state = IN_ZONE
                return Decision("S", self.zone, distance=d, note="in zone")
            return self._steer(center, front, self.zone, d)

        if not cubes:
            self.turning = False
            return Decision("S", note="no cubes")
        cube = min((c.center for c in cubes), key=lambda c: dist(center, c))
        return self._steer(center, front, cube, dist(center, cube))

    def _steer(self, center, front, target, d) -> Decision:
        angle = angle_to(center, front, target)
        limit = TURN_UNTIL_ANGLE if self.turning else MAX_ANGLE_FORWARD
        if abs(angle) < limit:
            self.turning = False
            command = "F"
        else:
            self.turning = True
            command = "R" if angle > 0 else "L"
        return Decision(command, target, angle, d)


# =============================================================================
# BLUETOOTH
# =============================================================================
class Link:
    """One-letter commands to the robot over the HC-05.

    A command only counts as sent once it has actually been written, so a
    write that fails on a dropped link is retried, never silently forgotten.
    Reconnects are rate-limited and never sleep, so the vision loop keeps
    running while the link is down.
    """

    def __init__(self, port: str, baud: int, enabled: bool = True):
        self.port, self.baud, self.enabled = port, baud, enabled
        self.ser = None
        self.sent = None
        self.next_try = 0.0
        if enabled:
            if serial is None:
                raise SystemExit("pyserial is not installed: pip install pyserial "
                                 "(or run with --no-serial)")
            self._connect()

    def _connect(self):
        now = time.monotonic()
        if now < self.next_try:
            return
        self.next_try = now + RECONNECT_EVERY_S
        try:
            self.ser = serial.Serial(self.port, self.baud, timeout=0, write_timeout=0.2)
        except (serial.SerialException, OSError, ValueError) as exc:
            self.ser = None
            print(f"Could not open {self.port}: {exc}")
            return
        self.sent = None             # new link: send the current command again
        print(f"Connected to HC-05 on {self.port}")

    def _drop(self):
        try:
            self.ser.close()
        except (serial.SerialException, OSError):
            pass
        self.ser = None
        self.sent = None

    def send(self, command: str):
        if command == self.sent:
            return
        if not self.enabled:
            self.sent = command
            print(f"-> {command}")
            return
        if self.ser is None:
            self._connect()
            if self.ser is None:
                return
        try:
            self.ser.write(command.encode("ascii"))
        except (serial.SerialException, OSError) as exc:
            print(f"Bluetooth write failed ({exc}); reconnecting")
            self._drop()
            return
        self.sent = command
        print(f"-> {command}")

    def close(self):
        """Stop the robot and close the port."""
        if self.ser is None and self.enabled:
            self.next_try = 0.0
            self._connect()
        if self.ser is not None:
            try:
                self.ser.write(b"S")
                self.ser.flush()
            except (serial.SerialException, OSError):
                pass
            self._drop()


# =============================================================================
# DISPLAY
# =============================================================================
GREEN, RED, BLUE = (0, 255, 0), (0, 0, 255), (255, 0, 0)
YELLOW, WHITE = (0, 255, 255), (255, 255, 255)


def ipt(p) -> tuple[int, int]:
    return int(round(p[0])), int(round(p[1]))


def text(img, s, org, scale=0.6, color=WHITE, thick=2):
    cv2.putText(img, s, ipt(org), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2)
    cv2.putText(img, s, ipt(org), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)


def draw(img, brain: Brain, cubes, markers, decision: Decision, running, elapsed):
    for cube in cubes:
        cv2.rectangle(img, (cube.x, cube.y), (cube.x + cube.w, cube.y + cube.h), RED, 2)

    if ZONE_MARKER_ID in markers:
        color = YELLOW if brain.state == GO_TO_ZONE else (200, 200, 200)
        cv2.polylines(img, [markers[ZONE_MARKER_ID].astype(np.int32)], True, color, 3)
    if brain.zone is not None:
        text(img, "ZONE", (brain.zone[0] - 25, brain.zone[1] - 45), 0.7, YELLOW)
        if ZONE_MARKER_ID not in markers:
            cv2.circle(img, ipt(brain.zone), 12, YELLOW, 2)   # remembered, hidden

    if brain.pose is not None:
        center, front = brain.pose
        if decision.target is not None:
            color = YELLOW if brain.state == GO_TO_ZONE else GREEN
            cv2.line(img, ipt(center), ipt(decision.target), color, 2)
        cv2.circle(img, ipt(center), 8, GREEN, -1)
        cv2.line(img, ipt(center), ipt(front), BLUE, 2)
        cv2.circle(img, ipt(front), 5, BLUE, -1)
        x, y = center
        text(img, f"ROBOT ID:{ROBOT_MARKER_ID}", (x + 12, y), 0.7, GREEN)
        if decision.distance is not None:
            text(img, f"Dist: {decision.distance:.0f}px", (x + 12, y + 28), 0.6, GREEN)
        if decision.angle is not None:
            text(img, f"Angle: {decision.angle:+.1f} deg", (x + 12, y + 54), 0.6, YELLOW)
        if (brain.state == COLLECT and decision.distance is not None
                and decision.distance < CUBE_COLLECT_DISTANCE):
            tx, ty = decision.target
            text(img, "CLOSE TO CUBE!", (tx - 60, ty - 25), 0.7, YELLOW)

    status = "RUNNING" if running else "PAUSED - SPACE to start"
    text(img, f"{brain.state}   {status}", (20, 40), 0.9, GREEN if running else RED)
    remaining = max(GO_TO_ZONE_AFTER - elapsed, 0.0)
    text(img, f"TIME {elapsed:5.1f}s   zone in {remaining:4.1f}s", (20, 75), 0.7)
    if decision.command:
        text(img, f"CMD: {decision.command}   {decision.note}", (20, 108), 0.7, YELLOW)
    if brain.state == IN_ZONE:
        h, w = img.shape[:2]
        text(img, "IN ZONE - STOPPED", (w // 2 - 170, h // 2), 1.3, RED, 3)


# =============================================================================
# MAIN LOOP
# =============================================================================
def open_camera(args) -> cv2.VideoCapture:
    if args.video:
        return cv2.VideoCapture(args.video)
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_SIZE[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_SIZE[1])
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)    # manual exposure (DirectShow / V4L2)
    cap.set(cv2.CAP_PROP_EXPOSURE, -6)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)          # newest frame, not a stale buffered one
    return cap


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Collector Bot vision and control")
    ap.add_argument("--camera", type=int, default=CAMERA_INDEX, help="camera index")
    ap.add_argument("--video", help="read this video file instead of a camera")
    ap.add_argument("--port", default=SERIAL_PORT, help="HC-05 serial port")
    ap.add_argument("--baud", type=int, default=BAUD)
    ap.add_argument("--no-serial", action="store_true",
                    help="don't connect to the robot; print the commands instead")
    ap.add_argument("--autostart", action="store_true", help="start without pressing SPACE")
    ap.add_argument("--headless", action="store_true",
                    help="no window (for replays and tests); implies --autostart")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    link = Link(args.port, args.baud, enabled=not args.no_serial)
    cap = open_camera(args)
    detector = make_detector()
    brain, clock = Brain(), MatchClock()
    running = False
    last_frame_time = time.monotonic()

    def set_running(on: bool, now: float):
        nonlocal running
        running = on
        if on:
            clock.resume(now)
        else:
            clock.pause(now)
            link.send("S")
        print("RUNNING" if on else "PAUSED")

    if args.autostart or args.headless:
        set_running(True, time.monotonic())
    print("SPACE = start / pause    Q = quit")

    try:
        while True:
            ok, frame = cap.read()
            now = time.monotonic()
            if not ok:
                if args.video:
                    break
                link.send("S")                       # never drive blind
                if now - last_frame_time > CAMERA_GIVE_UP_S:
                    print("Camera error: no frames")
                    break
                if not args.headless and cv2.waitKey(10) & 0xFF in (ord("q"), 27):
                    break
                continue
            last_frame_time = now

            if not args.headless:
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord(" "):
                    set_running(not running, now)

            # Detect on the clean frame, before anything is drawn on it.
            markers = detect_markers(frame, detector)
            brain.observe(now, markers)
            cubes = detect_cubes(frame) if brain.state == COLLECT else []
            elapsed = clock.elapsed(now)

            if running:
                decision = brain.decide(elapsed, cubes)
                link.send(decision.command)
            else:
                decision = Decision(None)

            if not args.headless:
                draw(frame, brain, cubes, markers, decision, running, elapsed)
                cv2.imshow(WINDOW, frame)
    except KeyboardInterrupt:
        pass
    finally:
        link.close()
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
