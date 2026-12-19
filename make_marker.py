#!/usr/bin/env python3
"""Print-ready ArUco markers for Collector Bot (dictionary DICT_4X4_50).

    python make_marker.py            # ID 23: the opponent-zone marker
    python make_marker.py --id 0     # ID 0:  the robot's marker

The white border matters: ArUco detection needs a light margin around the
black square, so print with the border and don't trim it off.
"""
import argparse

import cv2
import numpy as np

NAMES = {0: "robot_marker", 23: "opponent_field_marker"}


def make_marker(marker_id: int, size: int = 300, border: int = 80) -> np.ndarray:
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker = cv2.aruco.generateImageMarker(dictionary, marker_id, size)
    canvas = np.full((size + 2 * border, size + 2 * border), 255, np.uint8)
    canvas[border:border + size, border:border + size] = marker
    return canvas


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--id", type=int, default=23, help="marker ID, 0-49 (default 23)")
    ap.add_argument("--size", type=int, default=300, help="black marker size in px")
    ap.add_argument("--border", type=int, default=80, help="white border in px")
    ap.add_argument("--out", help="output PNG (default: named after the ID)")
    args = ap.parse_args(argv)
    if not 0 <= args.id < 50:
        ap.error("DICT_4X4_50 has IDs 0-49")
    name = NAMES.get(args.id, "marker")
    out = args.out or f"{name}_ID{args.id}_white_border.png"
    cv2.imwrite(out, make_marker(args.id, args.size, args.border))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
