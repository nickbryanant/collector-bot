"""Tests for bot.py. Frames come from the field simulator (sim/field_sim.py),
which renders real ArUco markers, so detection is tested end to end."""
import math

import cv2
import numpy as np
import pytest

import bot
from field_sim import FieldSim


def robot_at(center, heading_deg, length=30):
    """A robot pose (centre, front) pointing at heading_deg (0 = +x, clockwise positive)."""
    h = math.radians(heading_deg)
    return center, (center[0] + length * math.cos(h), center[1] + length * math.sin(h))


# ---------------------------------------------------------------- vision ----
def test_finds_every_cube_on_both_field_halves():
    for seed in range(4):
        sim = FieldSim(seed=seed)
        cubes = bot.detect_cubes(sim.render())
        assert len(cubes) == len(sim.cubes)
        for c in sim.cubes:
            nearest = min(math.dist(k.center, (c.x, c.y)) for k in cubes)
            assert nearest < 4


def test_robot_pose_from_marker_matches_truth():
    detector = bot.make_detector()
    for seed in range(8):
        sim = FieldSim(seed=seed)
        markers = bot.detect_markers(sim.render(), detector)
        assert set(markers) == {bot.ROBOT_MARKER_ID, bot.ZONE_MARKER_ID}
        center, front = bot.marker_pose(markers[bot.ROBOT_MARKER_ID])
        heading = math.degrees(math.atan2(front[1] - center[1], front[0] - center[0]))
        err = (heading - math.degrees(sim.heading) + 180) % 360 - 180
        assert abs(err) < 2
        assert math.dist(center, (sim.x, sim.y)) < 2


# -------------------------------------------------------------- steering ----
@pytest.mark.parametrize("target, expected", [
    ((300, 100), "F"),     # straight ahead
    ((300, 170), "F"),     # 19 deg off: within MAX_ANGLE_FORWARD
    ((300, 250), "R"),     # 37 deg clockwise on screen
    ((300, -50), "L"),     # 37 deg anticlockwise
    ((100, 300), "R"),     # 90 deg right
    ((100, -100), "L"),    # 90 deg left
])
def test_steering_direction(target, expected):
    brain = bot.Brain()
    brain.pose = robot_at((100, 100), 0)
    assert brain._steer(*brain.pose, target, 0).command == expected


def test_turn_hysteresis_finishes_the_turn():
    brain = bot.Brain()
    brain.pose = robot_at((0, 0), 0)
    def at(deg):
        return 100 * math.cos(math.radians(deg)), 100 * math.sin(math.radians(deg))
    # Between TURN_UNTIL_ANGLE (20) and MAX_ANGLE_FORWARD (25): depends on what came before.
    assert brain._steer(*brain.pose, at(22), 100).command == "F"   # not turning yet
    assert brain._steer(*brain.pose, at(40), 100).command == "R"   # starts turning
    assert brain._steer(*brain.pose, at(22), 100).command == "R"   # keeps turning
    assert brain._steer(*brain.pose, at(10), 100).command == "F"   # aligned


def test_goes_for_nearest_cube():
    brain = bot.Brain()
    brain.pose, brain.pose_time = robot_at((100, 100), 0), 0.0
    far, near = bot.Cube(390, 90, 20, 20), bot.Cube(190, 290, 20, 20)
    d = brain.decide(0.0, [far, near])
    assert d.target == near.center and d.command == "R"


def test_stops_without_robot_or_cubes():
    brain = bot.Brain()
    assert brain.decide(0.0, [bot.Cube(10, 10, 20, 20)]).command == "S"   # no robot
    brain.pose = robot_at((100, 100), 0)
    assert brain.decide(0.0, []).command == "S"                           # no cubes


# ------------------------------------------------------- marker dropouts ----
def test_brief_marker_dropout_keeps_pose_then_stops():
    pts = np.array([[90, 90], [110, 90], [110, 110], [90, 110]], np.float32)
    brain = bot.Brain()
    brain.observe(0.00, {bot.ROBOT_MARKER_ID: pts})
    brain.observe(0.10, {})
    assert brain.pose is not None                     # within MARKER_HOLD_S
    brain.observe(0.30, {})
    assert brain.pose is None
    assert brain.decide(0.0, [bot.Cube(300, 100, 20, 20)]).command == "S"


# ------------------------------------------------------------------ zone ----
def test_zone_marker_remembered_after_robot_covers_it():
    zone = np.array([[490, 490], [510, 490], [510, 510], [490, 510]], np.float32)
    brain = bot.Brain()
    brain.observe(0.0, {bot.ZONE_MARKER_ID: zone})
    brain.pose, brain.pose_time = robot_at((300, 500), 0), 1.0
    brain.observe(1.0, {})                              # zone now hidden
    d = brain.decide(bot.GO_TO_ZONE_AFTER, [])
    assert brain.state == bot.GO_TO_ZONE
    assert d.command == "F" and d.target == (500.0, 500.0)


def test_stops_for_good_in_zone():
    brain = bot.Brain()
    brain.zone = (500.0, 500.0)
    brain.pose = robot_at((470, 500), 0)
    assert brain.decide(bot.GO_TO_ZONE_AFTER + 1, []).command == "S"
    assert brain.state == bot.IN_ZONE
    brain.pose = robot_at((100, 100), 0)               # even if knocked away
    assert brain.decide(bot.GO_TO_ZONE_AFTER + 5, [bot.Cube(150, 100, 20, 20)]).command == "S"


def test_ignores_cubes_after_switching_to_zone():
    brain = bot.Brain()
    brain.zone = (100.0, 600.0)
    brain.pose = robot_at((100, 100), 90)              # facing the zone (down)
    cube_behind = bot.Cube(90, 0, 20, 20)
    assert brain.decide(bot.GO_TO_ZONE_AFTER, [cube_behind]).command == "F"


# ----------------------------------------------------------------- clock ----
def test_match_clock_stands_still_while_paused():
    clock = bot.MatchClock()
    clock.resume(0.0)
    clock.pause(10.0)
    assert clock.elapsed(100.0) == pytest.approx(10.0)   # paused for 90 s
    clock.resume(100.0)
    assert clock.elapsed(105.0) == pytest.approx(15.0)


# ------------------------------------------------------------- bluetooth ----
class FakeSerial:
    instances = []

    def __init__(self, *args, **kwargs):
        self.written, self.fail_writes = [], 0
        FakeSerial.instances.append(self)

    def write(self, data):
        if self.fail_writes:
            self.fail_writes -= 1
            raise bot.serial.SerialException("link dropped")
        self.written.append(data)
        return len(data)

    def flush(self):
        pass

    def close(self):
        pass


@pytest.fixture
def fake_serial(monkeypatch):
    FakeSerial.instances = []
    monkeypatch.setattr(bot.serial, "Serial", FakeSerial)
    return FakeSerial


def test_link_sends_each_change_once(fake_serial):
    link = bot.Link("COM6", 9600)
    for cmd in "FFFLLF":
        link.send(cmd)
    assert fake_serial.instances[0].written == [b"F", b"L", b"F"]


def test_failed_write_is_retried_not_forgotten(fake_serial):
    link = bot.Link("COM6", 9600)
    link.send("F")
    fake_serial.instances[0].fail_writes = 1
    link.send("S")                        # write fails: link dropped
    link.next_try = 0.0                   # skip the reconnect wait
    link.send("S")                        # reconnects and actually sends S
    assert fake_serial.instances[0].written == [b"F"]
    assert fake_serial.instances[1].written == [b"S"]


def test_close_stops_the_robot(fake_serial):
    link = bot.Link("COM6", 9600)
    link.send("F")
    link.close()
    assert fake_serial.instances[0].written[-1] == b"S"


def test_no_serial_mode_needs_no_port(capsys):
    link = bot.Link("COM6", 9600, enabled=False)
    link.send("F")
    link.close()
    assert "-> F" in capsys.readouterr().out


# ------------------------------------------------------------ whole loop ----
def test_headless_replay_of_a_recording(tmp_path, capsys):
    sim = FieldSim(seed=4)
    path = str(tmp_path / "clip.avi")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 30, (1280, 720))
    for _ in range(20):
        sim.step()
        out.write(sim.render())
    out.release()
    bot.main(["--video", path, "--headless", "--no-serial"])
    printed = capsys.readouterr().out
    assert "RUNNING" in printed and "-> " in printed


def test_full_simulated_match_collects_cubes_and_ends_in_zone():
    """Closed loop: bot.main drives the simulated robot through a 100 s match."""
    import harness
    sim, _ = harness.run("bot.py", seed=2, seconds=100)
    assert sim.collected() == len(sim.cubes)
    assert sim.dist_to_zone() < bot.ZONE_REACHED_PX and sim.active == "S"


# ---------------------------------------------------------------- marker ----
def test_make_marker_matches_original_and_decodes(tmp_path):
    import make_marker
    img = make_marker.make_marker(23)
    assert img.shape == (460, 460)                    # 300 + 2 x 80, as in aruco.py
    ids = bot.make_detector().detectMarkers(img)[1]
    assert ids is not None and ids.ravel().tolist() == [23]
    make_marker.main(["--id", "0", "--out", str(tmp_path / "m.png")])
    ids = bot.make_detector().detectMarkers(cv2.imread(str(tmp_path / "m.png"), 0))[1]
    assert ids.ravel().tolist() == [0]
