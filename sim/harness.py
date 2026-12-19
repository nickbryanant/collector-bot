"""Run a Collector Bot script, unmodified, against the field simulator.

The script's camera (cv2.VideoCapture), Bluetooth (serial.Serial), clock
(time.time / time.monotonic), keyboard (cv2.waitKey) and window (cv2.imshow)
are redirected to the simulator. SPACE is pressed on the first frame and Q
once the simulated time runs out.

    python sim/harness.py original/detect2.py --seed 3 --seconds 100
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import runpy
import sys
import time

import cv2
import serial

sys.path.insert(0, os.path.dirname(__file__))
from field_sim import FieldSim  # noqa: E402


def run(script, seed=0, seconds=100.0, record=None, argv=None, **simkw):
    sim = FieldSim(seed=seed, **simkw)
    base = 1_000_000.0
    writer = None
    frames = {"n": 0, "keys": 0}

    class FakeCap:
        def __init__(self, *a, **k):
            pass

        def set(self, *a):
            return True

        def get(self, *a):
            return 0

        def isOpened(self):
            return True

        def read(self):
            sim.step()
            frames["n"] += 1
            return True, sim.render()

        def release(self):
            pass

    class FakeSerial:
        def __init__(self, *a, **k):
            self.is_open = True

        def write(self, data):
            sim.receive(bytes(data))
            return len(data)

        def flush(self):
            pass

        def close(self):
            self.is_open = False

    def wait_key(_delay=1):
        frames["keys"] += 1
        if frames["keys"] == 1:
            return ord(" ")
        if sim.t >= seconds:
            return ord("q")
        return -1

    def imshow(_name, img):
        nonlocal writer
        if record and frames["n"] % 2 == 0:
            if writer is None:
                h, w = img.shape[:2]
                writer = cv2.VideoWriter(record, cv2.VideoWriter_fourcc(*"mp4v"), 15, (w, h))
            writer.write(img)

    saved = (cv2.VideoCapture, cv2.waitKey, cv2.imshow, cv2.destroyAllWindows,
             serial.Serial, time.time, time.monotonic, time.sleep, sys.argv)
    cv2.VideoCapture, cv2.waitKey, cv2.imshow = FakeCap, wait_key, imshow
    cv2.destroyAllWindows = lambda *a: None
    serial.Serial = FakeSerial
    time.time = lambda: base + sim.t
    time.monotonic = lambda: base + sim.t
    time.sleep = lambda s: None
    sys.argv = [script] + list(argv or [])
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            try:
                runpy.run_path(script, run_name="__main__")
            except SystemExit:
                pass
    finally:
        (cv2.VideoCapture, cv2.waitKey, cv2.imshow, cv2.destroyAllWindows,
         serial.Serial, time.time, time.monotonic, time.sleep, sys.argv) = saved
        if writer is not None:
            writer.release()
    return sim, out.getvalue()


def summarise(sim, seconds, zone_after=80.0, zone_px=50.0):
    rx = sim.received
    changes = len(rx)
    pairs = [{a, b} for (_, a), (_, b) in zip(rx, rx[1:], strict=False)]
    turns_flips = sum(p == {"L", "R"} for p in pairs)
    fl_flips = sum(p in ({"F", "L"}, {"F", "R"}) for p in pairs)
    mid_stops = sum(1 for t, c in rx if c == "S" and 0.2 < t < zone_after)
    times = sorted(c.collected_at for c in sim.cubes if c.collected_at is not None)
    return {
        "collected": f"{sim.collected()}/{len(sim.cubes)}",
        "last_cube_s": round(times[-1], 1) if times else None,
        "final_cmd": sim.active,
        "zone_dist_px": round(sim.dist_to_zone()),
        "in_zone": sim.dist_to_zone() < zone_px and sim.active == "S",
        "cmds_sent": changes,
        "L<->R": turns_flips,
        "F<->turn": fl_flips,
        "S_mid_match": mid_stops,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("script")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=100)
    ap.add_argument("--record")
    ap.add_argument("--latency", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.0)
    a, rest = ap.parse_known_args()
    sim, log = run(a.script, a.seed, a.seconds, a.record, argv=rest,
                   latency_frames=a.latency, dropout=a.dropout)
    print(summarise(sim, a.seconds))
