# Collector Bot

Vision and control software for an autonomous cube-collecting robot. A laptop
watches the field through an overhead camera, finds the red cubes and the
robot, and drives the robot over Bluetooth: it collects cubes for 80 seconds,
then heads for the opponent zone and stops there.

![Simulated match: the robot collects every cube, then drives to the opponent-zone marker](docs/sim-demo.gif)

*Simulated match (see [Testing without the field](#testing-without-the-field)), sped up 2x.*

Built as a four-person robotics course project at Beijing Institute of
Technology. This repository is the vision and control software.

## How it works

```
USB camera (overhead) ──> bot.py on a laptop ──HC-05 Bluetooth──> STM32 ──> motor driver
                          OpenCV: cubes + ArUco        F / L / R / S
```

Every frame:

1. **Cubes.** Red is thresholded in HSV (two ranges, because red wraps
   around the hue circle), cleaned up with morphology, and filtered by area
   and aspect ratio.
2. **Robot.** An ArUco marker (`DICT_4X4_50`, ID 0) on top of the robot gives
   its position (the marker's centre) and heading (centre → middle of the
   marker's top edge).
3. **Steering.** The robot drives forward when its target is within 25° of
   its heading, otherwise it turns toward the target. Once a turn starts, it
   continues until the target is within 20°. That gap (hysteresis) stops the
   robot from flicking between "turn" and "forward" at the boundary.
4. **Match.** SPACE starts the match clock. The robot chases the nearest cube
   until 80 s, then drives to the ArUco marker in the opponent zone (ID 23)
   and stops within 50 px of it.

| Command | Meaning |
|---|---|
| `F` | drive forward |
| `L` | turn left (anticlockwise, seen from above) |
| `R` | turn right |
| `S` | stop |

Each command is one ASCII byte, sent only when it changes.

## Hardware

- Overhead USB camera, 1280×720 with manual exposure. The robot and both
  markers must stay in view.
- Robot: STM32 driving the motors through a motor driver; HC-05 Bluetooth
  module at 9600 baud.
- Two printed markers, made with `make_marker.py`:
  - **ID 0** on top of the robot, with the marker's top edge facing the
    robot's front.
  - **ID 23** in the opponent zone.

## Running it

```bash
pip install -r requirements.txt

python make_marker.py --id 0          # robot marker
python make_marker.py                 # opponent-zone marker (ID 23)

python bot.py                         # camera 2, HC-05 on COM6
python bot.py --camera 0 --port COM5  # other camera / port
python bot.py --no-serial             # vision only: prints the commands
python bot.py --video match.mp4       # replay a recording
```

**SPACE** starts or pauses the match (the robot stops and the clock pauses).
**Q** quits, sending the robot `S` first.

Before a match, run once with `--no-serial` and check that the window shows
both markers and every cube. The robot's blue heading line should point the
way it actually drives. If it points backwards or sideways, the marker is
mounted rotated.

## Tuning

All settings are at the top of `bot.py`:

| Setting | Default | What it does |
|---|---|---|
| `MAX_ANGLE_FORWARD` | 25° | drive forward when the target is within this angle |
| `TURN_UNTIL_ANGLE` | 20° | once turning, keep turning until within this angle (set to 25 to turn this off) |
| `GO_TO_ZONE_AFTER` | 80 s | when to stop collecting and head for the zone |
| `ZONE_REACHED_PX` | 50 px | how close to the zone marker counts as arrived |
| `RED_RANGES` | two HSV ranges | cube colour; retune under new lighting |
| `CUBE_MIN_AREA`, `CUBE_ASPECT` | 100 px², 0.6–1.8 | rejects specks and long red objects |
| `MARKER_HOLD_S` | 0.15 s | rides through brief marker dropouts (motion blur, glare) |

Distances are in camera pixels, so they depend on how high the camera is.

## Testing without the field

`sim/` contains a closed-loop simulator. It renders an overhead view of the
field with real ArUco markers, feeds those frames to the control code, and
moves a simulated robot according to the commands that come back, with a
delay like the real camera → laptop → Bluetooth → STM32 chain. The robot's
body pushes cubes aside, and its front roller collects them.
`sim/harness.py` runs any version of the script unmodified: it substitutes
the camera, serial port, clock and keyboard.

```bash
pip install pytest
python -m pytest                                      # 23 tests, ~40 s
python sim/harness.py bot.py --seed 3                 # one simulated 100 s match
python sim/harness.py bot.py --seed 3 --record m.mp4  # ...and record it
```

The tests check detection against the simulator's ground truth, steering
directions, turn hysteresis, the match clock, Bluetooth retry behaviour, and a
full simulated match.

## Changes from the original version

The earlier versions are in the commit history: the first ArUco `bot.py`,
then `detect.py` and `detect2.py`, plus the marker script `aruco.py`. Every
change below was checked against `detect2.py`, run unmodified in the
simulator, over the same six simulated matches:

| Simulated, 6 matches each | original `detect2.py` | this version |
|---|---|---|
| Cubes collected | 48 / 48 | 48 / 48 |
| Ended inside the opponent zone | **0 / 6** | **6 / 6** |
| Commands sent per match | 49 | 36 |
| Time to last cube (average) | 17.3 s | 17.6 s |
| *Robot marker unreadable in 8% of frames (blur, glare):* | | |
| Unplanned stops per match | 38 | 0 |
| Commands sent per match | 145 | 34 |
| *5 frames of control delay instead of 2:* | | |
| Commands sent per match | 20 | 24 |
| Time to last cube (average) | 18.1 s | 18.3 s |

Both versions collect every cube at the same speed. The differences are
finishing the match in the zone and coping with a noisy camera.

What changed, and why:

- **Reaching the zone.** On arrival the robot's own body covers the zone
  marker. The old code then lost its target and stopped, about 95 px short of
  the 50 px it needed in every simulated match. The zone marker doesn't move,
  so its last seen position is now remembered.
- **A stop command could be lost.** The old `send_command` recorded a command
  as sent *before* writing it. If the Bluetooth write failed, for example an
  `S` on pause, every retry was skipped as a duplicate, and the robot kept
  driving. A command now counts as sent only once it has been written.
- **No freezes while Bluetooth is down.** Reconnecting used to sleep 1 s twice
  per new command, freezing the camera loop. Reconnects are now rate-limited
  and never block.
- **The clock stands still while paused.** Previously the match clock kept
  running during a pause, so a long pause could trigger the zone run the
  moment the match resumed.
- **Marker dropouts.** If the robot's marker was unreadable for one frame,
  for example from motion blur, the old code sent `S` and then started again
  on the next frame. The last pose is now kept for up to 0.15 s, which removes
  those stop-starts.
- **Turn hysteresis** (25° to start a turn, 20° to finish it). Without it the
  robot drives off still up to 25° out and then has to correct, which means
  more commands and jerkier motion. Finishing at 15° was best with a short
  delay but worse with a long one. 20° holds up at both.
- **Detection runs on a clean frame.** The old code drew the red cube boxes
  onto the frame before looking for the ArUco markers, so a box could cover
  part of the robot's marker.
- **Smaller fixes.** A one-frame camera glitch no longer ends the match: the
  robot is stopped while the camera recovers. Camera index and serial port
  are command-line options. On-screen text no longer uses `°`, which OpenCV
  renders as `?`.

These figures come from the simulator, not the real robot. The simulator's
geometry and speeds are estimates, so treat the comparison as evidence about
the logic, not a prediction of match scores.

## Files

| File | |
|---|---|
| `bot.py` | vision and control: run this |
| `make_marker.py` | printable ArUco markers |
| `sim/field_sim.py` | field simulator |
| `sim/harness.py`, `sim/batch.py` | run scripts against the simulator |
| `tests/test_bot.py` | tests |
