# ArUco cube collector

Vision and control code for a small robot that collects red cubes on its own.
An overhead USB camera watches the field and a laptop runs `bot.py`, which finds
the cubes and the robot and sends drive commands to the robot over Bluetooth.
For the first 80 seconds the robot collects cubes. After that it drives to the
opponent's zone and stops there.

We built this as a team of four for a robotics course at Beijing Institute of
Technology. This repo only has the laptop side (camera + control).

![Simulated match](docs/sim-demo.gif)

*A simulated match at 2x speed (see "Testing without the robot" below).*

## How it works

```
overhead camera -> bot.py (laptop, OpenCV) -> HC-05 Bluetooth -> STM32 -> motors
```

For every frame:

- **Cubes:** threshold red in HSV. Red needs two ranges because it wraps around
  the hue circle. Then clean up with morphology and drop blobs that are too
  small or too long.
- **Robot:** there's an ArUco marker (4x4, ID 0) on top of the robot. The centre
  of the marker is the robot's position, and the middle of its top edge gives
  the heading.
- **Steering:** if the target is within 25° of the heading, go forward;
  otherwise turn towards it. Once it starts turning it keeps going until it's
  within 20°, so it doesn't keep flipping between turning and driving.
- **End of match:** after 80 s it stops chasing cubes and drives to the second
  marker (ID 23) in the opponent zone, and stops when it's within 50 px.

The robot only understands four one-byte commands: `F` forward, `L` left,
`R` right, `S` stop. A command is only sent when it changes.

## Hardware

- USB camera above the field (1280x720, manual exposure). It has to see the
  robot and both markers.
- Robot with an STM32, a motor driver and an HC-05 module at 9600 baud.
- Two printed markers from `make_marker.py`: ID 0 on the robot (top edge of the
  marker towards the front of the robot) and ID 23 in the opponent zone.

## Running it

```bash
pip install -r requirements.txt

python make_marker.py --id 0          # robot marker
python make_marker.py                 # zone marker (ID 23)

python bot.py                         # camera 2, Bluetooth on COM6
python bot.py --camera 0 --port COM5  # different camera / port
python bot.py --no-serial             # just print the commands, no robot
python bot.py --video match.mp4       # run on a recording
```

SPACE starts/pauses the match (pausing stops the robot and the clock), Q quits
and sends `S` first.

Tip: run it once with `--no-serial` before a match. Check that every cube and
both markers are detected, and that the blue heading line points the way the
robot actually drives. If it doesn't, the marker is stuck on rotated.

## Settings

Everything is at the top of `bot.py`. The ones you're most likely to change:

- `MAX_ANGLE_FORWARD` (25°) and `TURN_UNTIL_ANGLE` (20°): when to drive forward
  and when to stop turning
- `GO_TO_ZONE_AFTER` (80 s) and `ZONE_REACHED_PX` (50 px)
- `RED_RANGES`: retune these when the lighting changes
- `CUBE_MIN_AREA`, `CUBE_ASPECT`: filters for specks and long red things
- `MARKER_HOLD_S` (0.15 s): how long to keep the last robot position if the
  marker is briefly lost

Distances are in pixels, so they depend on how high the camera is mounted.

## Testing without the robot

`sim/` has a simple simulator. It draws a
top-down view of the field with real ArUco markers, feeds the frames to the
code, and moves a fake robot according to the commands it gets back (with some
delay, like the real camera -> Bluetooth -> STM32 chain). `sim/harness.py` can
run any version of the script without changing it.

```bash
pip install pytest
python -m pytest                                      # 23 tests, about 40 s
python sim/harness.py bot.py --seed 3                 # one simulated match
python sim/harness.py bot.py --seed 3 --record m.mp4  # and save a video
```

## History

The older versions are in the commit history: the first ArUco version
(it was also called `bot.py`), then `detect.py` and `detect2.py`, and `aruco.py` for printing
markers. `bot.py` is a cleaned-up version of `detect2.py` with the same tuning.
Compared in the simulator over the same 6 matches:

| | detect2.py | bot.py |
|---|---|---|
| Cubes collected | 48/48 | 48/48 |
| Finished inside the opponent zone | 0/6 | 6/6 |
| Unplanned stops per match (marker unreadable in 8% of frames) | 38 | 0 |

Both collect cubes just as fast. The main fixes:

- **It never reached the zone.** When the robot arrives, its own body covers
  the zone marker, so the old code lost the target and stopped about 95 px
  short. The zone doesn't move, so now it just remembers where it was.
- **A stop command could get lost.** The old code marked a command as sent
  before actually sending it. If the Bluetooth write failed, the retries were
  skipped and the robot kept driving. Now it only counts as sent after the
  write works.
- **No freezing when Bluetooth drops.** Reconnecting used to sleep for a
  second at a time and freeze the camera loop.
- **The clock now pauses** when the match is paused.
- **Short marker dropouts** (motion blur, glare) used to make the robot stop
  and start again. Now it keeps the last position for 0.15 s.
- Markers are detected before anything is drawn on the frame. Before, a cube's
  box could be drawn over the robot marker.
- Camera and port are command-line options, and a camera glitch stops the
  robot instead of crashing the script.

These numbers come from the simulator, not the real robot. The sizes and speeds
in it are estimates, so it's a check of the logic rather than a prediction of
real scores.

## Files

- `bot.py`: the main program
- `make_marker.py`: prints ArUco markers
- `sim/`: field simulator and harness
- `tests/`: tests
