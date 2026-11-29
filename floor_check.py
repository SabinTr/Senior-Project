"""Floor check: is SOMETHING lying on the floor in the robot's path - anything, also things
YOLO doesn't know (keys, a sock)? It doesn't say WHAT it is, only that it's there.

How: at the start it learns what the bare floor looks like (with nothing on it). After
that, any spot in the path that is clearly DARKER or more COLOURFUL than the bare tiles is
"something". Not counted:
  - brighter spots (light reflections on the tiles),
  - thin lines (tile joints), less than THIN_PX wide in the small picture (upright ones = joints
    along the path: less than THIN_UPRIGHT_PX),
  - tiny spots (dust, the marble pattern), less than MIN_AREA.
Things almost the same colour as the tiles (a white sock) can be missed.

On the robot it's used by roam_and_orbit.py --floor. On the PC it can check saved pictures:
    python floor_check.py bare_floor.jpg [picture_to_check.jpg ...]
It learns the floor from the first picture, checks the others (or the same one) and saves
each with "_floor" added to the name: red = different from the floor, green box = something
in the path but further away, orange box = close (the robot would stop)."""
import os
import sys

import cv2
import numpy as np

WORK_SIZE = (320, 240)   # checks a smaller copy of the picture (fast on the Pi)
FLOOR_TOP = 0.45         # only looks below this height of the picture (above it: far away,
                         # walls, furniture)
PATH = (0.25, 0.75)      # roam_and_orbit.py passes its OBJECT_PATH and FLOOR_STOP_ROW;
STOP_ROW = 0.95          # these are the same values, for using this file on its own
DIFFERENT = 40           # how different from the bare floor a spot must be (bare tiles ~250
                         # bright, joints ~180-200, the black cable ~26; on saved pictures the
                         # bare floor stayed under 40 in the path, the cable and a shadow didn't)
THIN_PX = 5              # thinner than this (pixels in the 320 x 240 picture) is ignored:
                         # tile joints are ~2, keys ~8-11 at 50-70 cm
THIN_UPRIGHT_PX = 6      # the same for upright lines = joints running ALONG the path: they look
                         # wider close to the robot. A dark one was 5 px wide at the bottom and
                         # stopped the robot at once (joint_clean.jpg, 2026-11-28). 7 shrank
                         # drawn keys at 50 cm too much.
MIN_AREA = 100           # smaller spots are ignored (pixels in the 320 x 240 picture). Was 40:
                         # a chipped tile (size 46) stopped the robot (crooked_clean.jpg,
                         # 2026-11-28); false stops were 40-61, keys/cable 143+. 150 lost the cable.


class FloorCheck:
    def __init__(self, path=PATH, stop_row=STOP_ROW):
        self.path = path
        self.stop_row = stop_row
        self.floor = None        # the bare floor's colour (L, a, b), learned
        self.last_mask = None    # spots different from the floor in the last check
        self.kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (THIN_UPRIGHT_PX, THIN_PX))  # (w, h)

    def _lab(self, frame):
        """Smaller, slightly blurred copy of the floor part of the picture, in L*a*b* colours
        (L = brightness, a and b = colour)."""
        small = cv2.resize(frame, WORK_SIZE, interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (3, 3), 0)
        top = int(WORK_SIZE[1] * FLOOR_TOP)
        return cv2.cvtColor(small[top:], cv2.COLOR_BGR2LAB).astype(np.float32)

    def _difference(self, lab):
        """How different each spot is from the bare floor, with thin lines (joints) removed."""
        darker = np.maximum(0, self.floor[0] - lab[..., 0])     # brighter = reflection
        colour = np.hypot(lab[..., 1] - self.floor[1], lab[..., 2] - self.floor[2])
        return cv2.morphologyEx(np.hypot(darker, colour), cv2.MORPH_OPEN, self.kernel)

    def learn(self, frames):
        """Pictures of the floor in front of the robot: remember the floor's colour (the
        middle value, so a small thing lying there doesn't change it). Returns what it
        already sees in the path in those pictures - should be nothing on a bare floor."""
        labs = [self._lab(f) for f in frames]
        self.floor = np.median(np.concatenate([lab.reshape(-1, 3) for lab in labs]), axis=0)
        return self.check(frames[-1])

    def check(self, frame):
        """Things on the floor in the path, closest first: only their part INSIDE the path
        counts (a cable crossing it, a shoe half in it). Each: bottom = how low its bottom
        edge is in the picture (0 top .. 1 bottom = closest), box = (x1, y1, x2, y2) as
        fractions of the picture, size = pixels in the 320 x 240 picture."""
        mask = (self._difference(self._lab(frame)) > DIFFERENT).astype(np.uint8)
        self.last_mask = mask
        w, h = WORK_SIZE
        top = int(h * FLOOR_TOP)
        left, right = int(self.path[0] * w), int(self.path[1] * w)
        count, _, stats, _ = cv2.connectedComponentsWithStats(np.ascontiguousarray(mask[:, left:right]))
        found = []
        for x, y, bw, bh, area in stats[1:count]:
            if area < MIN_AREA:
                continue
            box = ((left + x) / w, (top + y) / h, (left + x + bw) / w, (top + y + bh) / h)
            found.append({"bottom": box[3], "box": box, "size": int(area)})
        return sorted(found, key=lambda o: -o["bottom"])

    def draw(self, frame, found):
        """Copy of the picture: red = different from the floor, boxes = things in the path,
        orange = close enough to stop, blue lines = the path and the stop row."""
        img = frame.copy()
        fh, fw = img.shape[:2]
        if self.last_mask is not None:
            top = int(fh * FLOOR_TOP)
            mask = cv2.resize(self.last_mask, (fw, fh - top), interpolation=cv2.INTER_NEAREST)
            part = img[top:]
            part[mask > 0] = (0.5 * part[mask > 0] + (0, 0, 127)).astype(np.uint8)
        for fx in self.path:
            cv2.line(img, (int(fx * fw), int(FLOOR_TOP * fh)), (int(fx * fw), fh), (255, 0, 0), 1)
        cv2.line(img, (0, int(self.stop_row * fh)), (fw, int(self.stop_row * fh)), (255, 0, 0), 1)
        for o in found:
            x1, y1, x2, y2 = o["box"]
            colour = (0, 140, 255) if o["bottom"] >= self.stop_row else (0, 200, 0)
            cv2.rectangle(img, (int(x1 * fw), int(y1 * fh)), (int(x2 * fw), int(y2 * fh)), colour, 2)
        return img


def describe(found, stop_row=STOP_ROW):
    """One line per thing found, the same words on the robot and the PC."""
    if not found:
        return ["  floor clear"]
    return [f"  something on the floor (size {o['size']}), bottom at {o['bottom']:.2f} -> "
            + ("CLOSE - would stop" if o["bottom"] >= stop_row else "further away")
            for o in found]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("python floor_check.py bare_floor.jpg [picture_to_check.jpg ...]")
    check = FloorCheck()
    check.learn([cv2.imread(sys.argv[1])])
    print(f"Floor learned from {sys.argv[1]}: brightness {check.floor[0]:.0f} (0-255)")
    for name in sys.argv[2:] or sys.argv[1:2]:
        frame = cv2.imread(name)
        found = check.check(frame)
        print(name)
        print("\n".join(describe(found)))
        out = os.path.splitext(name)[0] + "_floor.jpg"
        cv2.imwrite(out, check.draw(frame, found))
        print(f"  saved {out}")
