"""
roam_and_orbit.py  -  movement only (no object recognition yet)

The robot sweeps the room in lanes (like mowing a lawn). It uses the
ultrasonic sensor to notice that SOMETHING is in front of it, without
knowing what it is:

  - Something narrow (an object on the floor) -> drive around it
    ORBIT_LAPS times, always facing it, so the camera can later see it
    from every side. Then go around it and continue the lane.
  - Something wide (a wall / big furniture) -> end of lane: U-turn into
    the next lane and sweep back.
  - When the U-turn finds a wall where the next lane should be, the
    whole room is done.

Narrow vs wide: the robot turns a little left and right. If the sensor
sees past the thing on either side, it's a narrow object; if it is still
blocked on both sides, it's a wall.

The sensor only looks forward, so the robot never moves sideways blind:
it turns to face where it wants to go, checks, then drives. (The orbit
itself is the one exception - keep the area around objects clear.)

Start position: a corner, facing along a wall, with that wall on the
robot's RIGHT (room on its left). U-turns go left, right, left, ...

--------------------------------------------------------------------
BEFORE RUNNING
--------------------------------------------------------------------
1) Stop Hiwonder's background service (it may hold the motors/camera):
   sudo systemctl stop <service name>
2) Calibrate first, with the wheels OFF the ground:
   python3 roam_and_orbit.py --test
   Then on the floor, measure and fill in the CALIBRATION values below.
3) Run:
   python3 roam_and_orbit.py
Ctrl+C stops the motors and quits.

Limits: there is no map, so lanes drift a bit over time, and the same
object can be orbited again if a later lane passes close to it. Objects
lower than the ultrasonic sensor's beam are not detected.
"""

import os
import sys
import math
import time
import pickle
import signal
import subprocess
import threading
import cv2
import numpy as np

# --- Robot-specific part (Hiwonder SDK) -------------------------------------
# MasterPi SDK lives in ~/MasterPi/masterpi_sdk/common_sdk/common/
# (mecanum.py opens the motor board as soon as it's imported)
sys.path.append("/home/pi/MasterPi/masterpi_sdk/common_sdk")
sys.path.append("/home/pi/MasterPi/masterpi_sdk/kinematics_sdk")
from common import mecanum as mecanum_lib
from common.sonar import Sonar
# ---------------------------------------------------------------------------

# --- Speeds -------------------------------------------------------------------
# The SDK says mm/s, but the value goes straight to set_motor_duty: it's motor
# power in % (0-100). Too low and the wheels don't turn at all.
DRIVE_SPEED = 40          # forward / sideways power, keep it low while testing
SLOW_SPEED = 30           # power for the first SLOW_SECONDS of every lane after a U-turn
SLOW_SECONDS = 2.0        # (if the wheels don't turn at 30, raise it to 33-35)
ROTATE_RATE = 0.4         # turning speed (x126 = turning power in %)
TURN_RIGHT_SIGN = 1       # checked in mecanum.py: positive angular_rate = clockwise
# The board has no gyroscope and the motors no speed sensors, so the robot can't
# measure its heading; this constant turn cancels its natural curve while driving.
# Curves LEFT while driving forward -> make it positive (try 0.03, 0.06, ...).
# Curves RIGHT -> make it negative.
STEER_TRIM = -0.01       # 0 curved right; -0.03 a lot left; -0.02 slightly left

# --- CALIBRATION: measure these on the floor after --test --------------------
FORWARD_CM_PER_SEC = 28   # distance driven forward in 1 s at DRIVE_SPEED
DRIVE_START_SECONDS = 0.4 # extra time a short drive needs to get up to speed
                          # (these are the values --uturn was confirmed "PERFECT" with)
                          # (lane 1: ~1.6 m in ~5.7 s; 15 made the U-turn step ~1 tile)
STRAFE_CM_PER_SEC = 12    # distance slid sideways in 1 s at DRIVE_SPEED
# The robot needs a moment to get going before it really turns. From real results
# (2026-10-20, robot-bridge stopped): 360 deg took 2.5 s; a 0.9 s turn gave ~67 deg
# (U-turn ended ~135 deg instead of 180, seen in a photo) -> ~0.53 s start-up, then ~183 deg/s.
# U-turn not enough -> raise TURN_START_DELAY a little; too much -> lower it.
TURN_DEG_PER_SEC = 183    # turning speed once it's moving
TURN_START_DELAY = 0.53   # extra seconds every turn needs to get going
TURN_DELAY_MIN = 0.40     # learning may only move it inside this range
TURN_DELAY_MAX = 0.65     # (0.82 made every 90 deg turn ~180 deg)
TURN_BASE = None          # TURN_START_DELAY at program start; camera learning stays near it
CALIB_STEP_S = 0.04       # --calib90: change per "more"/"less" answer
CALIB_MIN_S = 0.0         # --calib90 may go wider than the camera learning,
CALIB_MAX_S = 0.90        # because the user sees the real turn

# --- Behaviour ----------------------------------------------------------------
# Sized for the user's small room (2 m x 1.6 m); for big rooms use 50 / 25 / 40 / 40 / 25
DETECT_CM = 30            # something closer than this = "something in front"
                          # (40 picked up tile-joint echoes from the floor at 36-40 cm)
ORBIT_CM = 20             # distance to keep from an object while circling it
OBJECT_RADIUS_CM = 5      # rough guess of an object's size (for the circle)
ORBIT_LAPS = 1            # how many times to go around each object
PROBE_DEG = 35            # how far to turn left/right to test narrow vs wide
CLEAR_MARGIN_CM = 30      # "sees past it" = reading this much farther than before
LOST_CM = 80              # while circling, farther than this = object lost
LANE_WIDTH_CM = 30        # distance between lanes (side-wall check before the U-turn step)
LANE_STEP_CM = 35         # how far the U-turn step drives between the 2 turns (30 was too short)
AROUND_SIDE_CM = 25       # going around an object (go_around, always on the LEFT - user,
                          # 2026-11-29): how far to the side, and back to the line. 35 was "way
                          # off"; by hand (drive_by_hand.py) the user needed 20 in 2 short drives.
AROUND_PAST_CM = 30       # ...and how far forward past it. 80 went "a lot" too far (user,
                          # 2026-11-30: "like 30 cm max"); the robot covers more than these cm say.
AROUND_MAX_TILT = 15      # go_around: a tile reading bigger than this before a turn is ignored -
                          # the robot just drove straight / straightened, it can't be that crooked.
                          # In front of the bottle the first 90 deg left turn ended facing BACK
                          # (user, 2026-11-29): probably the bottle's edges read as tile lines.
SIDESTEP_CM = 30          # how far to move past an object after circling it
SAFE_CM = 20              # never drive closer than this to anything in front
EARLY_FRACTION = 0.7      # lane 2+: ignore "something in front" before 70% of lane 1's time...
EMERGENCY_CM = 12         # ...unless it is closer than this - then always stop
MAX_LANES = 30            # safety limit; normally the sweep ends at the far side wall
# The ultrasonic sensor can't reliably tell a wall from an object (a flat wall seen at
# an angle reflects the sound away, so a corner looked like "an object" and the robot
# slid right into the wall). So for now everything in front is treated as a wall;
# objects will be found with the camera later. True = old object check + orbit.
DETECT_OBJECTS = False

# --- Objects in the way (camera + sensor) -------------------------------------
# The camera (YOLO) checks the picture while driving: an object in the robot's path that
# is close (low in the picture) stops the robot even if the low sensor doesn't see it.
# When the sensor sees something close, the camera decides: object -> stop, else wall.
# Only TARGET_OBJECT ends the run; anything else in the way is handled like a wall (U-turn).
USE_CAMERA_OBJECTS = True
TARGET_OBJECT = "bottle"      # YOLO's name for it; change on the command line: --find cup
# Names YOLO sometimes gives the target instead (the user's bottle was called "cup" and the
# robot U-turned in front of it). They count as the target too.
LOOKS_LIKE = {"bottle": {"cup", "vase"}}


def is_target(name):
    return name == TARGET_OBJECT or name in LOOKS_LIKE.get(TARGET_OBJECT, ())
YOLO_MODEL = "yolov8n.pt"     # in the same folder as this script on the robot
YOLO_IMGSZ = 320              # smaller = faster on the Pi
YOLO_CONF = 0.30              # how sure YOLO must be (0.45 barely caught a phone; bottle 50-90 %)
YOLO_EVERY_S = 0.3            # check the camera picture this often while driving
YOLO_THREADS = 2              # CPU cores YOLO may use, the rest stay free for the steering
OBJECT_PATH = (0.25, 0.75)    # "in the path" = object's centre in this part of the picture width
OBJECT_STOP_ROW = 0.84        # "close" = object's bottom edge below this height (0 top, 1 bottom)
                              # user's tests with a bottle: 70 cm = 0.74, 50 cm = 0.84, 40 cm = 0.96,
                              # 30 cm = 0.98, touching = not seen. 0.95 (= 40 cm) hit the book: the
                              # robot rolls on while YOLO checks, so it reacts at 50 cm and stops ~30.
FLOOR_STOP_ROW = 0.95         # the same for the floor check (floor_check.py, Gemini run). It checks
                              # every picture with no delay, so it can wait longer: at 0.84 it stopped
                              # ~1 tile before the keys (user, 2026-11-28). 0.95 = ~40 cm; the camera
                              # sees nothing closer than ~30 cm (0.98).
# Big furniture and people are handled like walls (U-turn), not as objects to find:
NOT_OBJECTS = {"person", "chair", "couch", "bed", "dining table", "refrigerator", "tv",
               "oven", "sink", "toilet", "microwave", "bench"}
MAX_RUN_SECONDS = 15 * 60 # safety limit for the whole run

# The sensor only looks forward, so the robot never slides sideways into the
# unknown: to go left/right it first turns to face that way and checks.

# --- Staying straight with the floor tiles (camera) ---------------------------
# Tile lines running ACROSS the robot's path look horizontal in the picture when
# the robot is straight; if they tilt, the robot steers back. If the camera sees
# no lines (other floor), it falls back to STEER_TRIM only.
USE_TILE_LINES = True
CAMERA_INDEX = 0
# The camera AND the ultrasonic sensor sit on the arm. If the arm points down, the
# sensor sees the floor ("wall" with nothing there) and the camera sees no tile joints.
# So every run starts by putting the arm in a fixed pose: Hiwonder's obstacle-avoidance
# pose (0, 6, 18) looks straight ahead. Must stay level: the sensor's beam is a ~30 deg
# cone, and at -10 deg its lower edge hit the floor ~35-40 cm ahead -> a "wall" every
# 1.6 s (the robot stayed inside one tile).
# At 0 deg the cone still reached the floor ~37 cm ahead: tile joints (grooves) there
# echoed back -> false "walls" at 36-40 cm (e.g. one tile into lane 2). Tilt up a little.
ARM_POSITION = (0, 6, 18)
ARM_PITCH = 5
LINE_SIGN = 1             # check with --lines: turn the robot clockwise -> angle must go UP
LINE_MAX_TILT = 35        # only lines within this many degrees of horizontal count
JOINT_CONTRAST = 20       # how much darker than the floor around it a joint must be
LINE_IGNORE_TOP = 0.1     # ignore this top part of the picture (joints across the path are
                          # often near the top, so don't cut more)
LINE_MIN_TOTAL_PX = 150   # need at least this much line length to trust the angle
STEER_GAIN = 0.008        # steering per degree of tilt while driving (higher = wobbles)
STEER_MAX = 0.12          # max steering correction (0.005 / 0.1 worked but still let it
                          # drift slowly over full lanes, 2026-10-21)
FINISH_RATE_START = 0.26  # finishing a turn: start turning this gently...
FINISH_RATE_MIN = 0.12    # ...never weaker than this after going past straight
FINISH_TOLERANCE_DEG = 2.5  # picture tilt counted as straight
FINISH_COAST_DEG = 9.0    # it rolls on ~9 deg after stopping (--turn90: +2.1 -> -6.9); learned
FINISH_TIMEOUT_S = 8.0
CAMERA_TILT_FACTOR = 0.8  # picture tilt ~ 0.6-1 x the real angle (test pictures); used for turns
# The U-turns learn TURN_START_DELAY from the tiles and remember it here between runs
# (delete the file to start over, e.g. on a different floor or with a new battery).
LEARNED_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "learned_turn_v2.txt")
# (v2: the old learned_turn.txt had crept to 0.82 s = 180 deg turns, so start fresh)
HEADING_WINDOW_S = 1.5    # steer by the median of the tile readings from this many seconds
                          # (while driving ~half the pictures have no lines, single ones jump)
# No straightening on the spot: every turn needs ~0.5 s to get going and that varies,
# so a small "5 deg" correction turn can become 30 deg. In simulation, steering while
# driving brought turn errors of up to 25 deg down to ~4 deg within 4 s.


class TileHeading:
    """Measures how crooked the robot is from the tile lines in the camera picture."""

    def __init__(self):
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        if not self.cap.isOpened():
            raise RuntimeError("camera could not be opened")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.last_frame = None
        self.last_lines = []
        self.kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        self.offset = 0.0            # camera reading when the robot is straight
        self.dark_kernel = np.ones((15, 15), np.uint8)

    def angle(self):
        """Tilt of the across-the-path tile lines in degrees (0 = straight),
        positive = robot turned clockwise. None if no lines are visible."""
        for _ in range(4):                     # drop old buffered frames (a saved picture
            self.cap.grab()                    # once showed the closet the robot had left)
        ok, frame = self.cap.read()
        if not ok:
            return None
        self.last_frame = frame
        h = frame.shape[0]
        top = int(h * LINE_IGNORE_TOP)
        floor = frame[top:, :]                   # skip the very top (far away / furniture)
        # Tile joints are THIN DARK lines on a bright floor. A black-hat filter keeps only
        # thin dark lines; plain edge detection also picked up the marble pattern everywhere
        # (checked on the robot's own pictures, 2026-10-21).
        gray = cv2.cvtColor(floor, cv2.COLOR_BGR2GRAY)
        dark_lines = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, self.kernel)
        # Joints are medium grey; things that are nearly black (the Ethernet cable, shadows
        # under furniture) are masked out, otherwise they hide the joints.
        very_dark = cv2.dilate((gray < 90).astype(np.uint8), self.dark_kernel) > 0
        mask = ((dark_lines > JOINT_CONTRAST) & ~very_dark).astype(np.uint8) * 255
        lines = cv2.HoughLinesP(mask, 1, np.pi / 180, threshold=40,
                                minLineLength=80, maxLineGap=10)
        self.last_lines = []
        if lines is None:
            return None
        angles, weights = [], []
        w = frame.shape[1]
        for x1, y1, x2, y2 in lines.reshape(-1, 4):   # OpenCV 4 and 5 use different shapes
            a = math.degrees(math.atan2(y2 - y1, x2 - x1))
            a = (a + 90) % 180 - 90            # -90..90, direction doesn't matter
            # the wide-angle lens bends lines near the edges: only use pieces from the middle
            mid_x = (x1 + x2) / 2
            if abs(a) <= LINE_MAX_TILT and w * 0.15 <= mid_x <= w * 0.85:
                angles.append(a)
                weights.append(math.hypot(x2 - x1, y2 - y1))
                self.last_lines.append((x1, y1 + top, x2, y2 + top))
        if sum(weights) < LINE_MIN_TOTAL_PX:
            return None
        # weighted median: robust against a few stray lines (cable, bottle edges)
        order = np.argsort(angles)
        cum = np.cumsum(np.array(weights)[order])
        median = np.array(angles)[order][np.searchsorted(cum, cum[-1] / 2)]
        # Robot turned clockwise -> lines across the path rise to the right in the
        # picture (negative image angle), so flip it: positive = clockwise.
        # The camera sits a few degrees crooked on the arm (it read -2..-5 deg with the
        # robot straight), so subtract what it read at the start (robot placed straight).
        return -float(median) * LINE_SIGN - self.offset

    def calibrate_straight(self):
        """The robot is standing straight along the tiles: remember the camera's reading."""
        self.offset = 0.0
        vals = [v for v in (self.angle() for _ in range(9)) if v is not None]
        if len(vals) >= 3:
            self.offset = float(np.median(vals))
            print(f"Camera reads {self.offset:+.1f} deg with the robot straight - "
                  "using that as 'straight'.")
        else:
            print("Camera can't see the tiles at the start - no straight calibration.")

    def release(self):
        self.cap.release()


class ObjectSpotter:
    """YOLO on the camera pictures the tile steering already takes.
    While driving it runs in the background (start/stop_watching): one YOLO check takes
    longer on the Pi than a whole steering step, and when it ran inside the driving loop the
    robot couldn't steer or read the sensor in the meantime - that ruined the lanes.
    YOLO itself runs as its OWN program (yolo_worker.py): inside this program it still bent
    the lanes (importing ultralytics makes OpenCV single-threaded for the tile steering, and
    YOLO's work competed with the steering loop); with YOLO off the lanes were perfect."""

    def __init__(self):
        here = os.path.dirname(os.path.abspath(__file__))
        print("Loading YOLO...")
        self.worker = subprocess.Popen(
            [sys.executable, os.path.join(here, "yolo_worker.py"), os.path.join(here, YOLO_MODEL),
             str(YOLO_IMGSZ), str(YOLO_CONF), str(YOLO_THREADS)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            ready = pickle.load(self.worker.stdout)   # it does the slow first check itself
        except EOFError:
            ready = None
        if ready != "ready":
            raise RuntimeError("the YOLO program (yolo_worker.py) didn't start - see above")
        self.lock = threading.Lock()
        self.found = None            # set by the background check: close object in the path
        self.watching = False
        self.thread = None
        self.last_frame = None
        self.last_boxes = []

    def _ask(self, frame):
        """What yolo_worker.py sees in this picture: (name, conf, x1, y1, x2, y2), box as
        fractions of the picture. Sent at YOLO's own size (it shrinks it to that anyway)."""
        h, w = frame.shape[:2]
        scale = YOLO_IMGSZ / max(h, w)
        if scale < 1:
            frame = cv2.resize(frame, (round(w * scale), round(h * scale)))
        with self.lock:
            pickle.dump(frame, self.worker.stdin)
            self.worker.stdin.flush()
            return pickle.load(self.worker.stdout)

    def in_path(self, frame):
        """Objects in the robot's path in this picture: list of dicts, closest first."""
        boxes = self._ask(frame)
        self.last_frame, self.last_boxes = frame, boxes
        found = []
        for name, conf, x1, y1, x2, y2 in boxes:
            if name in NOT_OBJECTS and not is_target(name):
                continue
            if not OBJECT_PATH[0] <= (x1 + x2) / 2 <= OBJECT_PATH[1]:
                continue
            found.append({"name": name, "conf": conf, "bottom": y2})
        return sorted(found, key=lambda o: -o["bottom"])

    def start_watching(self, tiles):
        """Check the steering camera's pictures in the background while the robot drives."""
        self.found = None
        self.watching = True
        self.thread = threading.Thread(target=self._watch, args=(tiles,), daemon=True)
        self.thread.start()

    def stop_watching(self):
        self.watching = False
        if self.thread is not None:
            self.thread.join()
            self.thread = None

    def _watch(self, tiles):
        """The FIRST sighting of a close object in the path -> self.found: the robot stops
        and takes a proper look standing still. (Waiting for a 2nd sighting hit the book.)"""
        while self.watching and self.found is None:
            frame = tiles.last_frame
            if frame is None:
                time.sleep(0.05)
                continue
            close = [o for o in self.in_path(frame) if o["bottom"] >= OBJECT_STOP_ROW]
            if close:
                self.found = close[0]
                break
            time.sleep(YOLO_EVERY_S)

    def target_ahead(self, robot):
        """Standing still: the target in the path in one of 3 fresh looks -> (target, None),
        else (None, the closest other object seen, or None = nothing, i.e. a wall).
        3 looks because small things flicker (seen, not seen, seen)."""
        other = None
        for _ in range(3):
            time.sleep(0.2)
            robot.tiles.angle()                      # takes a fresh picture
            if robot.tiles.last_frame is None:
                continue
            found = self.in_path(robot.tiles.last_frame)
            for o in found:
                if is_target(o["name"]):
                    return o, None
            if found and other is None:
                other = found[0]
        return None, other

    def save_photo(self, name):
        """The last picture YOLO checked, with its boxes drawn in."""
        if self.last_frame is None:
            return None
        img = self.last_frame.copy()
        h, w = img.shape[:2]
        for label, conf, x1, y1, x2, y2 in self.last_boxes:
            p1, p2 = (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h))
            cv2.rectangle(img, p1, p2, (0, 255, 0), 2)
            cv2.putText(img, f"{label} {conf:.0%}", (p1[0], max(18, p1[1] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
        cv2.imwrite(path, img)
        return path


class Robot:
    """Small wrapper so the rest of the code doesn't depend on the SDK."""

    def __init__(self):
        self.chassis = mecanum_lib.MecanumChassis()
        self.sonar = Sonar()
        try:   # the sensor's purple LEDs sit next to the camera and tint its picture
            self.sonar.setRGBMode(0)
            self.sonar.setPixelColor(0, (0, 0, 0))
            self.sonar.setPixelColor(1, (0, 0, 0))
        except Exception as e:
            print(f"(Couldn't switch off the sensor LEDs: {e})")
        self.sensor_failures = 0
        self.last_cm = 500
        self.set_arm_pose()
        self.tiles = None
        self.heading = None          # smoothed tile angle used for steering
        self.readings = []           # recent (time, angle) tile readings
        self.no_lines_count = 0      # pictures saved when no tile lines were found
        self.turn_coast = FINISH_COAST_DEG  # learned roll-on after stopping a slow turn
        if USE_TILE_LINES:
            try:
                self.tiles = TileHeading()
            except RuntimeError as e:
                print(f"(No camera: {e} - driving without tile lines)")

    def set_arm_pose(self):
        """Point the arm (camera) forward. It first nods down, so you can SEE it adjust
        (the arm is usually already almost in place, a 0-3 deg move is invisible)."""
        try:
            from kinematics.arm_move_ik import ArmIK
            ak = ArmIK()
            ak.board = mecanum_lib.board        # same motor board the wheels use
            if ak.setPitchRangeMoving(ARM_POSITION, -30, -90, 90, 800):   # nod down
                time.sleep(0.9)
            result = ak.setPitchRangeMoving(ARM_POSITION, ARM_PITCH, -90, 90, 1500)
            if not result:
                print(f"(Arm can't reach {ARM_POSITION} at {ARM_PITCH} deg - arm not moved)")
                return
            time.sleep(1.6)                     # wait for the 1.5 s arm move
            # result = (servo pulses, pitch it could actually reach, time)
            print(f"Arm set: camera and sensor looking forward (pitch {result[1]} deg).")
        except Exception as e:
            print(f"(Couldn't move the arm: {e} - check that it points forward!)")

    def steer(self):
        """Steering correction from the tile lines (0 if none are visible).
        While driving, about half the pictures show no lines (motion blur) and single
        readings jump around, so: average them, skip wild jumps, and keep the last
        good value for a short moment."""
        if self.tiles is None:
            return 0.0
        a = self.tiles.angle()
        now = time.time()
        if a is not None:
            self.readings.append((now, a))
        # median of the readings from the last HEADING_WINDOW_S seconds:
        # one wild value (-15 among -5s) can't take over
        self.readings = [(t, v) for t, v in self.readings if now - t <= HEADING_WINDOW_S]
        if not self.readings:
            self.heading = None
            return 0.0
        self.heading = float(np.median([v for _, v in self.readings]))
        return max(-STEER_MAX, min(STEER_MAX, -STEER_GAIN * self.heading))

    def move(self, right=0.0, forward=0.0, turn_right=0.0):
        """right/forward in speed units, turn_right in ROTATE_RATE units."""
        speed = math.hypot(right, forward)
        direction = math.degrees(math.atan2(forward, right)) % 360  # 90 = forward
        turn_right += STEER_TRIM * forward / DRIVE_SPEED  # cancel the natural curve
        self.chassis.set_velocity(speed, direction, turn_right * TURN_RIGHT_SIGN)

    def stop(self):
        self.chassis.set_velocity(0, 90, 0)

    def distance_cm(self):
        """Median of 3 readings, in cm (sensor gives mm, max 5000, 99999 = read error).
        Stops everything if the sensor keeps failing, instead of driving blind."""
        readings = []
        for _ in range(3):
            mm = self.sonar.getDistance()
            if mm != 99999:
                readings.append(mm / 10)
            time.sleep(0.02)
        if not readings:
            self.sensor_failures += 1
            if self.sensor_failures >= 3:
                raise RuntimeError("Distance sensor is not responding - stopping.")
            return 0  # treat as "something very close" until it answers again
        self.sensor_failures = 0
        cm = sorted(readings)[len(readings) // 2]
        # Closer than ~5 cm the sensor loses the echo and reports 5000 mm ("far").
        # If it was just very close, it's still very close - don't drive into it.
        if cm >= 500 and self.last_cm < 15:
            cm = self.last_cm
        self.last_cm = cm
        return cm


# ----------------------------- Basic moves ----------------------------------
def drive_for(robot, seconds, right=0.0, forward=0.0, turn_right=0.0):
    # Re-send the command every 0.1 s instead of once, so nothing else can
    # cut the move short (robot-bridge's watchdog stopped the motors after 300 ms).
    end = time.time() + seconds
    while time.time() < end:
        robot.move(right, forward, turn_right)
        time.sleep(min(0.1, max(0.0, end - time.time())))
    robot.stop()
    time.sleep(0.2)


def turn(robot, degrees):
    """Positive = turn right, negative = turn left."""
    rate = ROTATE_RATE if degrees > 0 else -ROTATE_RATE
    drive_for(robot, TURN_START_DELAY + abs(degrees) / TURN_DEG_PER_SEC, turn_right=rate)


# ----------------------------- Behaviours -----------------------------------
def drive_forward_cm(robot, cm):
    """Drive forward, watching the sensor. Returns False if something blocked the way."""
    # + the time it needs to get up to speed: the 30 cm U-turn step came out much shorter
    end = time.time() + DRIVE_START_SECONDS + cm / FORWARD_CM_PER_SEC
    while time.time() < end:
        if robot.distance_cm() < SAFE_CM:
            robot.stop()
            return False
        robot.move(forward=DRIVE_SPEED, turn_right=robot.steer())
    robot.stop()
    time.sleep(0.2)
    return True


def drive_forward_cm_no_tiles(robot, cm):
    """Like drive_forward_cm (same time per cm, same sensor stop), but WITHOUT tile steering:
    only the trained straight driving. Used for the first part of go_around (user, 2026-11-30)."""
    end = time.time() + DRIVE_START_SECONDS + cm / FORWARD_CM_PER_SEC
    while time.time() < end:
        if robot.distance_cm() < SAFE_CM:
            robot.stop()
            return False
        robot.move(forward=DRIVE_SPEED)
    robot.stop()
    time.sleep(0.2)
    return True


def is_narrow_object(robot, distance):
    """Turn a little left and right; if the sensor sees past it on either side, it's narrow.
    (A wall still reads about the same distance when the robot turns.)"""
    turn(robot, -PROBE_DEG)
    left = robot.distance_cm()
    turn(robot, 2 * PROBE_DEG)
    right = robot.distance_cm()
    turn(robot, -PROBE_DEG)  # face the middle again
    print(f"  probe: centre {distance:.0f} cm, left {left:.0f} cm, right {right:.0f} cm")
    return left > distance + CLEAR_MARGIN_CM or right > distance + CLEAR_MARGIN_CM


def move_sideways(robot, cm, to_right):
    """Turn to face the side, check it's clear, drive there, turn back.
    Returns False (and doesn't move) if that side is blocked."""
    angle = 90 if to_right else -90
    turn(robot, angle)
    if robot.distance_cm() < cm + SAFE_CM:
        turn(robot, -angle)
        return False
    ok = drive_forward_cm(robot, cm)
    turn(robot, -angle)
    return ok


def next_lane(robot, to_right):
    """U-turn into the next lane: turn 90, drive one lane width, turn 90 again.
    Returns False if a wall is there, i.e. the whole room is done."""
    angle = 90 if to_right else -90
    # Each 90 deg turn is corrected by what the tiles show before it ("tilt" = how far
    # the robot is from square with the tiles, positive = clockwise). The correction
    # is folded into the big turn, so it never needs an unreliable tiny turn.
    tilt = measure_tilt(robot) or 0.0
    turn(robot, angle - tilt / CAMERA_TILT_FACTOR)
    learn_from_turn(robot, angle)
    finish_turn(robot)
    if robot.distance_cm() < LANE_WIDTH_CM + SAFE_CM:
        print("  side wall reached: room finished")
        return False
    drive_forward_cm(robot, LANE_STEP_CM)
    tilt = measure_tilt(robot) or 0.0
    turn(robot, angle - tilt / CAMERA_TILT_FACTOR)
    learn_from_turn(robot, angle)
    finish_turn(robot)
    return True


def quarter_turn(robot, to_right):
    """One 90 deg turn done like each turn of the U-turn (next_lane): corrected by what the
    tiles show before it, checked and finished on the tiles after it. Unlike next_lane, a
    reading over AROUND_MAX_TILT before the turn is ignored (picture saved: before_turn.jpg)."""
    angle = 90 if to_right else -90
    tilt = measure_tilt(robot)
    print(f"  turn {'right' if to_right else 'left'}: tiles before it read "
          + ("nothing" if tilt is None else f"{tilt:+.0f} deg"))
    if tilt is not None and abs(tilt) > AROUND_MAX_TILT:
        print("    can't be right - ignored (picture with the lines it saw: before_turn.jpg)")
        if robot.tiles.last_frame is not None:
            img = robot.tiles.last_frame.copy()
            for x1, y1, x2, y2 in robot.tiles.last_lines:
                cv2.line(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.imwrite(os.path.join(os.path.dirname(os.path.abspath(__file__)), "before_turn.jpg"), img)
        tilt = None
    turn(robot, angle - (tilt or 0.0) / CAMERA_TILT_FACTOR)
    learn_from_turn(robot, angle)
    finish_turn(robot)


def go_around(robot):
    """Something that isn't the target is in front: go around it on the LEFT and end up
    behind it, back in the same lane, facing the same way (user, 2026-11-29):
        turn left, AROUND_SIDE_CM -> turn right (object on its right), AROUND_PAST_CM past it
        -> turn right, AROUND_SIDE_CM back into the lane -> turn left (object behind it).
    The sensor checks each way before driving it. Returns True when it's behind the object.
    False = blocked: it is back in its lane facing the same way (if it could get there),
    and the caller does the U-turn as before.
    Turns 1-2 and the drives after them use ONLY the trained timing, not the tiles (user,
    2026-11-30: near the object the tile search turned it wrong). From turn 3 (the last right
    turn) on it uses the tiles again: turns 3-4 straighten on them, the drive back steers."""
    print("  going around it on the left")
    print("  1: turn left (trained, no tiles)")
    turn(robot, -90)                               # facing left
    if robot.distance_cm() < AROUND_SIDE_CM + SAFE_CM:
        print("  left side blocked")
        turn(robot, 90)                            # facing the lane's way again, in front of it
        return False
    if not drive_forward_cm_no_tiles(robot, AROUND_SIDE_CM):
        print("  left side blocked while moving over")
        turn(robot, 90)
        return False
    print("  2: turn right (trained, no tiles)")
    turn(robot, 90)                                # the lane's way again, one lane to the left
    past = (robot.distance_cm() >= AROUND_PAST_CM + SAFE_CM
            and drive_forward_cm_no_tiles(robot, AROUND_PAST_CM))
    if not past:
        print("  blocked ahead on the left side - going back into the lane")
    print("  3: turn right (tiles from here on)")
    quarter_turn(robot, True)                      # facing the lane (to the right)
    back = drive_forward_cm(robot, AROUND_SIDE_CM)
    if not back:
        print("  couldn't get all the way back into the lane")
    print("  4: turn left (tiles)")
    quarter_turn(robot, False)                     # the lane's way again
    return past and back


def finish_turn(robot):
    """Timed turns came out anywhere from -10 to +39 deg off, and a crooked lane made the
    steering line up with the WRONG joints (quarter turn toward the closet). So after each
    timed turn: keep turning SLOWLY while watching the joints, stop when they're straight.
    Starts with little power, adds power if it doesn't move, less if it goes past."""
    if robot.tiles is None:
        return False
    rate = FINISH_RATE_START
    end = time.time() + FINISH_TIMEOUT_S
    prev, misses = None, 0
    ref_angle, ref_t = None, time.time()     # to see if it is really turning (camera jitters)
    moving_rate = None                       # lowest power that actually turned it
    settles = 0
    coast = robot.turn_coast                 # how far it rolls on after a stop (picture deg)
    while time.time() < end:
        a = robot.tiles.angle()
        if a is None:
            robot.stop()
            misses += 1
            if misses > 8:
                break
            continue
        misses = 0
        # It keeps turning after the stop command (+2.1 while moving became -6.9 standing
        # still = too far left, seen by the user). So stop EARLY by the roll-on amount.
        if abs(a) <= max(FINISH_TOLERANCE_DEG, coast):
            robot.stop()
            still = measure_tilt(robot)
            # Every on-the-spot correction rolls on ~coast deg, so anything smaller than that
            # can't be fixed here - the steering while driving fixes the last few degrees.
            if (still is None or abs(still) <= max(FINISH_TOLERANCE_DEG + 1, coast)
                    or settles >= 2):
                shown = still if still is not None else a
                print(f"  straightened with the tiles (tilt {shown:+.1f} deg)")
                return True
            # learn the real roll-on: how far it went on in the direction it was turning
            direction = -1 if a > 0 else 1
            rolled = (still - a) * direction
            coast = max(0.0, min(15.0, rolled))
            robot.turn_coast = coast
            settles += 1
            print(f"  ended at {still:+.1f} deg (rolled on {rolled:+.1f}) - correcting")
            prev, ref_angle, ref_t = None, None, time.time()
            end = max(end, time.time() + 3.0)
            continue
        if ref_angle is None:
            ref_angle, ref_t = a, time.time()
        if prev is not None and (a > 0) != (prev > 0):
            # went past straight: gentler, but not below the power that still turns it
            moving_rate = rate if moving_rate is None else min(moving_rate, rate)
            rate = max(FINISH_RATE_MIN, moving_rate * 0.95)
            ref_angle, ref_t = a, time.time()
        elif time.time() - ref_t > 0.6:
            if abs(a - ref_angle) < 2:
                rate = min(ROTATE_RATE, rate + 0.03)        # not turning: a bit more power
            else:
                moving_rate = rate if moving_rate is None else min(moving_rate, rate)
            ref_angle, ref_t = a, time.time()
        prev = a
        robot.move(turn_right=-rate if a > 0 else rate)
    robot.stop()
    time.sleep(0.2)
    print("  couldn't straighten with the tiles")
    return False


def measure_tilt(robot):
    """Stand still and read the tile angle from a few pictures (median).
    None if the camera can't see tile lines."""
    if robot.tiles is None:
        return None
    time.sleep(0.3)                       # let the robot settle (no motion blur)
    vals = [v for v in (robot.tiles.angle() for _ in range(5)) if v is not None]
    if len(vals) >= 2:
        return float(np.median(vals))
    # Save what the camera saw, to find out why there were no lines
    if robot.tiles.last_frame is not None:
        robot.no_lines_count += 1
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            f"no_lines_{robot.no_lines_count}.jpg")
        cv2.imwrite(path, robot.tiles.last_frame)
        print(f"    (saved the camera picture as {os.path.basename(path)})")
    return None


def learn_from_turn(robot, angle):
    """After a turn the tiles show how far off it was: adjust TURN_START_DELAY so the
    next turns come out closer. Positive tilt after a LEFT turn = it turned too little.
    Returns how crooked the robot is now in real degrees (+ = clockwise), None if unknown."""
    global TURN_START_DELAY
    if robot.tiles is None:
        return None
    side = "right" if angle > 0 else "left"
    tilt = measure_tilt(robot)
    if tilt is None:
        time.sleep(0.5)                    # one more try - it missed the second turn once
        tilt = measure_tilt(robot)
    if tilt is None:
        print(f"  turn {side}: camera can't see the tiles - not checked")
        return None
    real_tilt = tilt / CAMERA_TILT_FACTOR
    error_deg = real_tilt * (1 if angle > 0 else -1)   # + = turned too far
    if abs(error_deg) < 3:
        print(f"  turn {side}: good (off by {error_deg:+.0f} deg)")
        return real_tilt
    print(f"  turn {side}: off by {error_deg:+.0f} deg "
          f"({'too far' if error_deg > 0 else 'not enough'})")
    if abs(error_deg) > 35:
        print("    (too far off to trust the camera - not learning from this one)")
        return None
    # Small steps only, inside a narrow range: the tiles are square, so the camera can't
    # tell a 90 deg turn from a 180 deg one. Unlimited learning crept up to 0.82 s and
    # every "90 deg" turn became ~180 deg (seen by the user, 2026-10-21).
    step = max(-0.03, min(0.03, 0.5 * error_deg / TURN_DEG_PER_SEC))
    # stay close to the value the user set with --calib90 (or the default)
    base = TURN_BASE if TURN_BASE is not None else TURN_START_DELAY
    TURN_START_DELAY = max(base - 0.08, min(base + 0.08, TURN_START_DELAY - step))
    print(f"    -> TURN_START_DELAY now {TURN_START_DELAY:.2f} s")
    try:
        with open(LEARNED_FILE, "w") as f:
            f.write(f"{TURN_START_DELAY:.3f}\n")
    except OSError:
        pass
    return real_tilt


def load_learned_turns():
    """Start from what the previous run learned (or --calib90 set), if there is one."""
    global TURN_START_DELAY, TURN_BASE
    try:
        with open(LEARNED_FILE) as f:
            TURN_START_DELAY = max(CALIB_MIN_S, min(CALIB_MAX_S, float(f.read().strip())))
        print(f"Using learned TURN_START_DELAY = {TURN_START_DELAY:.2f} s")
    except (OSError, ValueError):
        pass
    TURN_BASE = TURN_START_DELAY


def orbit(robot):
    """Circle the object in front, always facing it, ORBIT_LAPS times."""
    radius = ORBIT_CM + OBJECT_RADIUS_CM
    deg_per_sec = math.degrees(STRAFE_CM_PER_SEC / radius)
    turn_rate = ROTATE_RATE * deg_per_sec / TURN_DEG_PER_SEC
    duration = ORBIT_LAPS * 360 / deg_per_sec
    print(f"  orbiting {ORBIT_LAPS} lap(s), about {duration:.0f} s")

    moved = 0.0          # seconds actually spent circling (searching doesn't count)
    last = time.time()
    while moved < duration:
        d = robot.distance_cm()
        now = time.time()
        if d > LOST_CM:
            robot.stop()
            print("  object out of view, looking for it...")
            if not reacquire(robot):
                print("  lost the object, stopping the orbit")
                break
            last = time.time()
            continue
        moved += now - last
        last = now
        # Slide right while turning right keeps us on a circle facing the object;
        # the forward part pulls us back to ORBIT_CM if we drift in or out.
        forward = max(-DRIVE_SPEED, min(DRIVE_SPEED, 1.5 * (d - ORBIT_CM)))
        robot.move(right=DRIVE_SPEED, forward=forward, turn_right=turn_rate)
    robot.stop()
    time.sleep(0.2)


def approach(robot):
    """Drive forward until we're ORBIT_CM from the thing in front (gives up after 5 s).
    Returns None if the 'thing' disappears - it was a false reading."""
    end = time.time() + 5
    while time.time() < end:
        d = robot.distance_cm()
        if d > DETECT_CM + 20:
            robot.stop()
            print(f"  false alarm, nothing there (now reads {d:.0f} cm)")
            return None
        if d <= ORBIT_CM + 8:  # stop early: the robot keeps rolling a bit
            break
        robot.move(forward=DRIVE_SPEED, turn_right=robot.steer())
    robot.stop()
    time.sleep(0.3)

    # Rolled too close? Back up the way we came (that path is known to be clear).
    end = time.time() + 2
    d = robot.distance_cm()
    while d < ORBIT_CM - 3 and time.time() < end:
        robot.move(forward=-DRIVE_SPEED)
        d = robot.distance_cm()
    robot.stop()
    time.sleep(0.3)
    return robot.distance_cm()


def reacquire(robot):
    """Object slipped out of the sensor's view: look left, then right, in small steps.
    While circling to the right the object usually drifts to the LEFT, so try that first."""
    for step in [-10, -10, -10, -10, 50, 10, 10, 10]:   # left to -40 deg, then right to +40 deg
        turn(robot, step)
        if robot.distance_cm() <= LOST_CM:
            return True
    turn(robot, -40)  # face the original direction again
    return False


def sweep_room(robot):
    """Start in a corner with the WALL on the robot's right (room on its left).
    At each wall: U-turn LEFT, then RIGHT, then LEFT... Each U-turn = 90 deg, one lane
    width forward, 90 deg, so the robot comes back one lane over (a 180 deg spin on the
    spot would just drive back along the same line)."""
    start = time.time()
    objects_seen = 0
    next_turn_right = False  # first U-turn is to the LEFT
    if robot.tiles is not None:
        robot.tiles.calibrate_straight()   # start position = straight along the tiles

    lane1_seconds = None     # how long lane 1 took = how long the room is
    for lane in range(1, MAX_LANES + 1):
        print(f"Lane {lane}")
        lane_start = time.time()
        ignored_this_lane = False
        while True:
            if time.time() - start > MAX_RUN_SECONDS:
                print("Time limit reached.")
                return objects_seen

            # Right after a U-turn drive slower, so the steering has time to straighten it
            speed = SLOW_SPEED if lane > 1 and time.time() - lane_start < SLOW_SECONDS \
                else DRIVE_SPEED

            # Only react if two readings in a row say something is close
            d1 = robot.distance_cm()
            d2 = robot.distance_cm() if d1 <= DETECT_CM else d1
            if d1 > DETECT_CM or d2 > DETECT_CM:
                robot.move(forward=speed, turn_right=robot.steer())
                continue

            # In lane 2+ the sensor reported "something" mid-lane with nothing there.
            # The room is as long as lane 1, so ignore early readings - unless it is
            # really close, then stop anyway (never drive into a real obstacle).
            in_lane = time.time() - lane_start
            if (lane1_seconds is not None and in_lane < EARLY_FRACTION * lane1_seconds
                    and min(d1, d2) > EMERGENCY_CM):
                if not ignored_this_lane:
                    print(f"  ignored: sensor says {d1:.0f} cm after only {in_lane:.1f} s "
                          f"(lane 1 took {lane1_seconds:.1f} s)")
                    ignored_this_lane = True
                robot.move(forward=speed, turn_right=robot.steer())
                continue

            robot.stop()
            print(f"  sensor: something at {d1:.0f} / {d2:.0f} cm "
                  f"(after {time.time() - lane_start:.1f} s in this lane)")
            # Confirm standing still: false readings while driving made it stop and turn
            # mid-lane with nothing there. Only turn if almost all still readings agree.
            time.sleep(0.2)
            still = [robot.distance_cm() for _ in range(7)]
            close = sum(1 for v in still if v <= DETECT_CM + 10)
            if close < 6:
                print(f"  not confirmed standing still ({close}/7 close) - continuing")
                continue
            d = approach(robot)
            if d is None:
                continue
            if not DETECT_OBJECTS or not is_narrow_object(robot, d):
                print(f"  wall: end of lane (stopped {d:.0f} cm from it)")
                if lane1_seconds is None:
                    lane1_seconds = time.time() - lane_start
                break

            objects_seen += 1
            print(f"Object #{objects_seen} found")
            orbit(robot)
            # Go around it: prefer the side the next lanes are on, else the other side
            if not (move_sideways(robot, SIDESTEP_CM, next_turn_right) or
                    move_sideways(robot, SIDESTEP_CM, not next_turn_right)):
                print("  both sides blocked: end of lane")
                break

        if not next_lane(robot, next_turn_right):
            break
        next_turn_right = not next_turn_right

    return objects_seen


def calib90_test(robot):
    """Set the 90 deg turn by eye: turn left 90, the user says more / less / ok, repeat.
    Doesn't need the camera. The result is saved and used by every turn."""
    global TURN_START_DELAY
    print("After each turn type:  m = needs MORE turn,  l = turned too far (LESS),  k = OK")
    while True:
        input(f"\nLine the robot up with the tiles, then press Enter "
              f"(turn time now {TURN_START_DELAY + 90 / TURN_DEG_PER_SEC:.2f} s)...")
        turn(robot, -90)
        answer = input("m / l / k ? ").strip().lower()
        if answer.startswith("k"):
            break
        if answer.startswith("m"):
            TURN_START_DELAY += CALIB_STEP_S
        elif answer.startswith("l"):
            TURN_START_DELAY -= CALIB_STEP_S
        TURN_START_DELAY = max(CALIB_MIN_S, min(CALIB_MAX_S, TURN_START_DELAY))
    with open(LEARNED_FILE, "w") as f:
        f.write(f"{TURN_START_DELAY:.3f}\n")
    print(f"Saved: TURN_START_DELAY = {TURN_START_DELAY:.2f} s - all turns use this now.")


def simple_sweep(robot):
    """ONLY the two parts the user confirmed, put together:
    - straight driving exactly like --straight ("perfect"), until the sensor sees the wall
      (two readings in a row closer than DETECT_CM)
    - the U-turn exactly like --uturn ("PERFECT"): next_lane()
    Lane 1, U-turn left, lane 2, U-turn right, ... until a U-turn finds the side wall.
    Only TARGET_OBJECT ends the run; any other object in the way gets a U-turn like a wall."""
    if robot.tiles is not None:
        robot.tiles.calibrate_straight()
    spotter = None
    if USE_CAMERA_OBJECTS and robot.tiles is not None:
        spotter = ObjectSpotter()
        print(f"Looking for: {TARGET_OBJECT}")
    turn_right = False                       # first U-turn is to the LEFT
    for lane in range(1, MAX_LANES + 1):
        print(f"Lane {lane}")
        robot.readings = []                  # fresh steering for every lane, like --straight
        while True:                          # drive the lane (on again after a false sighting)
            if spotter:
                spotter.start_watching(robot.tiles)  # camera: objects too low for the sensor
            while not (robot.distance_cm() <= DETECT_CM and robot.distance_cm() <= DETECT_CM):
                robot.move(forward=DRIVE_SPEED, turn_right=robot.steer())
                if spotter and spotter.found:
                    break                    # camera: something ahead - stop and look
            robot.stop()
            what = "wall"
            if not spotter:
                break
            spotter.stop_watching()          # no YOLO during the U-turn: it stays as confirmed
            seen = spotter.found
            if seen:
                print(f"  camera: {seen['name']} ahead - stopped to look")
            target, other = spotter.target_ahead(robot)      # standing still: what is it?
            if target:
                object_found(spotter, target, "camera" if seen else "sensor + camera")
                return
            if other:
                what = f"{other['name']} in the way (not a {TARGET_OBJECT})"
                break
            if not seen:
                break                        # the sensor stopped it and it's no object: wall
            print("  nothing there standing still - driving on")
        print(f"  {what} - U-turn " + ("right" if turn_right else "left"))
        if not next_lane(robot, turn_right):
            break
        turn_right = not turn_right
    robot.stop()
    if spotter:
        print(f"Whole room swept - no {TARGET_OBJECT} found.")


def object_found(spotter, obj, seen_by):
    """Step 1: just stop and save a photo. What to do next with the object comes later."""
    photo = spotter.save_photo("object_found.jpg")
    name = obj["name"] if obj["name"] == TARGET_OBJECT else f"{TARGET_OBJECT} (YOLO said {obj['name']})"
    print(f"OBJECT in front: {name} ({obj['conf']:.0%} sure, seen by {seen_by}) - stopped.")
    if photo:
        print(f"  photo saved: {photo}")


def objects_test(robot):
    """Doesn't move: shows what the camera counts as objects in the path, and which are
    'close' (would stop the robot). Saves objects_view.jpg."""
    if robot.tiles is None:
        print("No camera.")
        return
    global YOLO_CONF
    if "--conf" in sys.argv:              # e.g. --conf 0.2: also show less certain guesses
        YOLO_CONF = float(sys.argv[sys.argv.index("--conf") + 1])
    spotter = ObjectSpotter()
    print(f"Ctrl+C to stop. 'close' = bottom edge below {OBJECT_STOP_ROW:.2f} of the picture, "
          f"YOLO must be {YOLO_CONF:.0%} sure.")
    while True:
        robot.tiles.angle()
        frame = robot.tiles.last_frame
        if frame is None:
            continue
        found = spotter.in_path(frame)
        if not found:
            print("  nothing in the path")
        for o in found:
            tag = "CLOSE - would stop" if o["bottom"] >= OBJECT_STOP_ROW else "further away"
            print(f"  {o['name']} {o['conf']:.0%}, bottom at {o['bottom']:.2f} -> {tag}")
        spotter.save_photo("objects_view.jpg")
        time.sleep(0.5)


def floor_test(robot):
    """Robot doesn't move, no YOLO, no Gemini. The floor check (floor_check.py): does the
    camera see that SOMETHING is lying on the tiles in the path, also things YOLO doesn't
    know (keys)? Learns the bare floor first. Saves floor_view.jpg (in VNC also shows it):
    red = different from the floor, orange box = close (would stop), green = further away."""
    from floor_check import FloorCheck, describe
    if robot.tiles is None:
        print("No camera.")
        return
    input("Nothing on the floor in front of the robot (about 1 m), then press Enter...")
    pictures = []
    for _ in range(5):
        robot.tiles.angle()                     # takes a fresh picture
        if robot.tiles.last_frame is not None:
            pictures.append(robot.tiles.last_frame)
        time.sleep(0.2)
    if not pictures:
        print("The camera gave no pictures.")
        return
    floor = FloorCheck(OBJECT_PATH, FLOOR_STOP_ROW)
    already = floor.learn(pictures)
    print(f"Floor learned: brightness {floor.floor[0]:.0f} (0-255).")
    if already:
        print("It already sees something in the path on the bare floor (see floor_view.jpg).")
    show = bool(os.environ.get("DISPLAY"))
    snapshot = os.path.join(os.path.dirname(os.path.abspath(__file__)), "floor_view.jpg")
    print(f"Ctrl+C to stop. Now put things in front of it. Latest picture: {snapshot}")
    while True:
        robot.tiles.angle()
        frame = robot.tiles.last_frame
        if frame is None:
            continue
        found = floor.check(frame)
        print("\n".join(describe(found, FLOOR_STOP_ROW)))
        img = floor.draw(frame, found)
        cv2.imwrite(snapshot, img)
        if show:
            cv2.imshow("floor check (q to quit)", img)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        time.sleep(0.5)


def floor_lane_test(robot, ask_gemini=False):
    """ONE lane driven like a real one (same speed, same tile steering, same sensor stop as
    simple_sweep), plus the floor check on the pictures the steering already takes: it stops
    as soon as something is CLOSE in the path. No U-turn, no YOLO.
    Saves floor_stop.jpg = the last picture, with what the floor check saw in red.
    ask_gemini (--geminilane): when the floor check stopped it, that picture goes to Gemini
    (FOUND / OTHER / NOTHING, saved as gemini_view.jpg). Only prints what run 2 would do."""
    from floor_check import FloorCheck, describe
    if robot.tiles is None:
        print("No camera.")
        return
    gemini = None
    if ask_gemini:
        from gemini_check import GeminiCheck
        gemini = GeminiCheck()                  # before driving: no key -> stops right here
    input("Robot along a tile joint, NOTHING on the floor in front (about 2 m). Press Enter...")
    robot.tiles.calibrate_straight()
    pictures = []
    for _ in range(5):
        robot.tiles.angle()                     # takes a fresh picture
        if robot.tiles.last_frame is not None:
            pictures.append(robot.tiles.last_frame)
        time.sleep(0.2)
    if not pictures:
        print("The camera gave no pictures.")
        return
    floor = FloorCheck(OBJECT_PATH, FLOOR_STOP_ROW)
    if floor.learn(pictures):
        print("(It already sees something in the path - wasn't the floor bare?)")
    print(f"Floor learned: brightness {floor.floor[0]:.0f} (0-255).")
    input("Now put the keys in its path (1.5-2 m ahead) - or nothing. Stand aside.\n"
          "Press Enter to drive...")
    robot.readings = []                         # fresh steering, like every lane
    close, frame, steps = [], None, 0
    start = time.time()
    while not (robot.distance_cm() <= DETECT_CM and robot.distance_cm() <= DETECT_CM):
        robot.move(forward=DRIVE_SPEED, turn_right=robot.steer())
        steps += 1
        frame = robot.tiles.last_frame          # the picture steer() just took
        if frame is not None:
            close = [o for o in floor.check(frame) if o["bottom"] >= FLOOR_STOP_ROW]
            if close:
                break
    robot.stop()
    took = time.time() - start
    if close:
        print("floor check: something close in the path - stopped")
        print("\n".join(describe(close, FLOOR_STOP_ROW)))
    else:
        print(f"sensor: something closer than {DETECT_CM} cm - stopped")
        if frame is not None:                   # what the floor check saw at that moment
            print("  floor check on the last picture:")
            print("\n".join(describe(floor.check(frame), FLOOR_STOP_ROW)))
    print(f"Drove {took:.1f} s ({steps / max(took, 0.01):.1f} steering steps per second).")
    if frame is not None:
        snapshot = os.path.join(os.path.dirname(os.path.abspath(__file__)), "floor_stop.jpg")
        cv2.imwrite(snapshot, floor.draw(frame, close or floor.check(frame)))
        print(f"Saved {snapshot}")
    if gemini is not None and close:            # the clean picture, without the red marks
        start = time.time()
        answer, words = gemini.ask(frame, TARGET_OBJECT)
        print(f"Gemini: {answer}  ({time.time() - start:.1f} s)")
        print(f"  it said: {words}")
        print("  run 2 would: " + {"FOUND": "send this photo - found!", "OTHER": "U-turn",
                                   "NOTHING": "drive on"}.get(answer, "not know - ask again?"))
        cv2.imwrite(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gemini_view.jpg"), frame)
    print("Did it stop BEFORE the keys (how far)? Did it stay straight along the tile joint?")


def gemini_test(robot):
    """Robot doesn't move, no YOLO, no floor check. Each Enter: one camera picture goes to
    Gemini (gemini_check.py), which answers FOUND (the --find thing is in it) / OTHER
    (something else in the way) / NOTHING (floor clear). Saves gemini_view.jpg = exactly the
    picture Gemini got. Needs the key in this terminal (read -s GEMINI_API_KEY, export)."""
    from gemini_check import GeminiCheck
    if robot.tiles is None:
        print("No camera.")
        return
    gemini = GeminiCheck()
    snapshot = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gemini_view.jpg")
    print(f"Looking for: {TARGET_OBJECT}. Ctrl+C to stop. Latest picture: {snapshot}")
    while True:
        input("\nPut something in front of the robot (or nothing), then press Enter...")
        robot.tiles.angle()                     # takes a fresh picture
        frame = robot.tiles.last_frame
        if frame is None:
            print("The camera gave no picture.")
            continue
        cv2.imwrite(snapshot, frame)
        start = time.time()
        answer, words = gemini.ask(frame, TARGET_OBJECT)
        print(f"Gemini: {answer}  ({time.time() - start:.1f} s)")
        print(f"  it said: {words}")


def uturn_test(robot):
    """Only the U-turn: 90 deg left -> 30 cm -> 90 deg left, then stop."""
    input("Robot lined up with the tiles, >= 70 cm free on its LEFT. Press Enter...")
    if robot.tiles is not None:
        robot.tiles.calibrate_straight()
    print("U-turn: 90 left -> 30 cm -> 90 left")
    if not next_lane(robot, False):
        print("Stopped: something was in the way on the left.")
    robot.stop()
    print("Done. It should now face the OPPOSITE way, about 30 cm to the left of where it started.")


def around_test(robot):
    """Only the go-around (go_around): no YOLO, no floor check, no Gemini."""
    input("Robot lined up with the tiles, a bottle ~45 cm in front of it in the middle,\n"
          ">= 60 cm free on its LEFT and ~1.5 m free ahead on that side. Press Enter...")
    if robot.tiles is not None:
        robot.tiles.calibrate_straight()
    if go_around(robot):
        print("Done. The bottle should be BEHIND it now, and it should face the same way as "
              "at the start, in the same line.")
    else:
        print("Blocked - in a real run it would do a U-turn here.")
    robot.stop()


def around_lane_test(robot):
    """ONE lane driven like run 1 (same driving, same YOLO stop ~50 cm before an object,
    same look standing still), but every object it stops at is gone around (go_around, on
    the LEFT) and the lane goes on, until the wall. No target, no photo, no U-turn."""
    if robot.tiles is None:
        print("No camera.")
        return
    input("Robot lined up with the tiles, a bottle in its path 1-1.5 m ahead,\n"
          ">= 60 cm free on the bottle's LEFT and ~1.5 m free beyond it. Press Enter...")
    robot.tiles.calibrate_straight()
    spotter = ObjectSpotter()
    robot.readings = []                          # fresh steering, like every lane
    arounds = 0
    while True:
        spotter.start_watching(robot.tiles)
        while not (robot.distance_cm() <= DETECT_CM and robot.distance_cm() <= DETECT_CM):
            robot.move(forward=DRIVE_SPEED, turn_right=robot.steer())
            if spotter.found:
                break                            # camera: something ahead - stop and look
        robot.stop()
        spotter.stop_watching()
        seen = spotter.found
        if seen:
            print(f"  camera: {seen['name']} ahead - stopped to look")
        target, other = spotter.target_ahead(robot)      # standing still: what is it?
        # Not seen again standing still: still go around what it saw while driving. "Driving
        # on" (run 1's rule) ran into the clear bottle, and the sensor then called it a wall
        # (user, 2026-11-29). Going around a false sighting only costs time.
        thing = target or other or seen
        if thing:
            if thing is seen and not (target or other):
                print(f"  not seen again standing still - going around the {seen['name']} anyway")
            else:
                print(f"  {thing['name']} in the way - going around it")
            if not go_around(robot):
                print("  couldn't go around it - a real run would do a U-turn here. Stopped.")
                return
            arounds += 1
            robot.readings = []                  # fresh steering after the turns
            continue
        print(f"  wall: end of the lane. Went around {arounds} object(s).")
        return


def turn90_test(robot):
    """One 90 deg LEFT turn + straightening with the tiles, nothing else."""
    input("Robot on the tiles, lined up with them, space around it. Press Enter...")
    if robot.tiles is not None:
        robot.tiles.calibrate_straight()   # same camera correction as the straight test
    before = measure_tilt(robot)
    print(f"before: tilt {before}")
    turn(robot, -90)
    after = measure_tilt(robot)
    print(f"after the timed turn: tilt {after}")
    finish_turn(robot)
    print(f"after straightening: tilt {measure_tilt(robot)}")
    print("Did it end up a QUARTER turn to the left, square with the tiles?")


def spin_test(robot):
    """Turn on the spot; press Enter after exactly one full turn -> real TURN_DEG_PER_SEC."""
    input("Robot on the floor, nothing around it. Press Enter to start spinning,\n"
          "then press Enter AGAIN when it has turned exactly once (back to the start)...")
    import threading
    pressed = threading.Event()
    threading.Thread(target=lambda: (input(), pressed.set()), daemon=True).start()
    start = time.time()
    try:
        while not pressed.is_set():   # keep re-sending the turn until Enter
            robot.move(turn_right=ROTATE_RATE)
            time.sleep(0.1)
    finally:
        robot.stop()
    seconds = time.time() - start
    print(f"One turn took {seconds:.1f} s  ->  TURN_DEG_PER_SEC = "
          f"{360 / max(0.1, seconds - TURN_START_DELAY):.0f} (with TURN_START_DELAY = {TURN_START_DELAY})")


def straight_test(robot):
    """Drive forward for 4 s WITH the tile-line steering, printing what the camera sees."""
    input("Put the robot next to a tile joint, pointing along it, 1.5 m clear in front.\n"
          "Press Enter to drive for 4 s...")
    if robot.tiles is not None:
        robot.tiles.calibrate_straight()
    end = time.time() + 4.0
    while time.time() < end:
        steer = robot.steer()
        h = robot.heading
        print("  no lines" if h is None else f"  averaged angle {h:+5.1f} deg  steer {steer:+.3f}")
        robot.move(forward=DRIVE_SPEED, turn_right=steer)
    robot.stop()
    print("Did it follow the tile joint, or end up at an angle to it (which way)?")


def lines_test(robot):
    """Robot doesn't move. Prints the tile angle; in VNC also shows the picture with
    the lines it uses. Turn the robot CLOCKWISE by hand: the angle must go UP
    (positive). If it goes DOWN, set LINE_SIGN = -1."""
    if robot.tiles is None:
        print("No camera - can't test.")
        return
    show = bool(os.environ.get("DISPLAY"))
    snapshot = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lines.jpg")
    print("Ctrl+C to stop." + ("" if show else " (No VNC desktop: numbers only.)"))
    print(f"The latest picture with the lines in red is saved as {snapshot}")
    while True:
        a = robot.tiles.angle()
        print("  no tile lines found" if a is None else f"  angle {a:+5.1f} deg")
        if robot.tiles.last_frame is not None:
            img = robot.tiles.last_frame.copy()
            for x1, y1, x2, y2 in robot.tiles.last_lines:
                cv2.line(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.imwrite(snapshot, img)
            if show:
                cv2.imshow("tile lines (q to quit)", img)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        time.sleep(0.2)


def calibration_test(robot):
    print("Wheels should be OFF the ground (or lots of space around).")
    for label, kwargs in [("forward", {"forward": DRIVE_SPEED}),
                          ("slide right", {"right": DRIVE_SPEED}),
                          ("turn right", {"turn_right": ROTATE_RATE})]:
        input(f"Press Enter to {label} for 1 s...")
        drive_for(robot, 1.0, **kwargs)
    print("Distance sensor (Ctrl+C to stop):")
    while True:
        print(f"  {robot.distance_cm():.0f} cm")
        time.sleep(0.3)


def stop_on_signal(signum, frame):
    # SSH dropping (SIGHUP) or `kill` (SIGTERM) -> behave like Ctrl+C so the motors stop
    raise KeyboardInterrupt


def main():
    # The other project's robot-bridge service (starts at boot) fights over the motors
    import subprocess
    state = subprocess.run(["systemctl", "is-active", "robot-bridge"],
                           capture_output=True, text=True).stdout.strip()
    if state == "active":
        raise SystemExit("robot-bridge is running and will stop the motors.\n"
                         "Run:  sudo systemctl stop robot-bridge   then start this again.")

    signal.signal(signal.SIGHUP, stop_on_signal)
    signal.signal(signal.SIGTERM, stop_on_signal)
    global TARGET_OBJECT
    if "--find" in sys.argv:              # e.g. --find cup   or   --find "cell phone"
        TARGET_OBJECT = sys.argv[sys.argv.index("--find") + 1]
    robot = Robot()
    try:
        if "--test" in sys.argv:
            calibration_test(robot)
        elif "--straight" in sys.argv:
            straight_test(robot)
        elif "--spin" in sys.argv:
            spin_test(robot)
        elif "--turn90" in sys.argv:
            load_learned_turns()
            turn90_test(robot)
        elif "--calib90" in sys.argv:
            load_learned_turns()
            calib90_test(robot)
        elif "--uturn" in sys.argv:
            load_learned_turns()
            uturn_test(robot)
        elif "--lane1" in sys.argv:
            # step 3: lane 1 to the wall + the U-turn, then stop (same code as the full run)
            global MAX_LANES
            MAX_LANES = 1
            load_learned_turns()
            sweep_room(robot)
            print("Done: lane 1 + U-turn. It should face back the way it came, one lane over.")
        elif "--lines" in sys.argv:
            lines_test(robot)
        elif "--objects" in sys.argv:
            objects_test(robot)
        elif "--floor" in sys.argv:
            floor_test(robot)
        elif "--floorlane" in sys.argv:
            floor_lane_test(robot)
        elif "--gemini" in sys.argv:          # e.g. --gemini --find keys
            gemini_test(robot)
        elif "--geminilane" in sys.argv:      # e.g. --geminilane --find keys
            floor_lane_test(robot, ask_gemini=True)
        elif "--around" in sys.argv:
            load_learned_turns()
            around_test(robot)
        elif "--aroundlane" in sys.argv:
            load_learned_turns()
            around_lane_test(robot)
        else:
            load_learned_turns()
            simple_sweep(robot)      # only the confirmed straight driving + U-turn
            print("Done.")
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        # Ctrl+C during a turn: the wheels kept turning after "Stopped." until the user switched
        # the robot off (2026-11-29). Ctrl+C can cut a motor command in half, and the board may
        # then swallow the next one (the stop). So: no more Ctrl+C now, and stop 3 times.
        for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
            signal.signal(sig, signal.SIG_IGN)
        for _ in range(3):
            robot.stop()
            time.sleep(0.1)
        if robot.tiles is not None:
            robot.tiles.release()


if __name__ == "__main__":
    main()
