"""Gemini check: the robot stopped because something may be on the floor in front of it - is
it the thing we're looking for? Sends the camera picture to Gemini (Google's AI, free key)
and gets one of three answers:
    FOUND    - the target (e.g. keys) is in the picture
    OTHER    - something else is on the floor / in the way in front of the robot
    NOTHING  - the floor in front is clear (it stopped for a shadow or a reflection)
(or ERROR = Gemini couldn't be asked, UNCLEAR = it answered something else).

On the robot it's used by roam_and_orbit.py --gemini. It can also check saved pictures:
    python3 gemini_check.py keys picture.jpg [more pictures ...]
Needs the key in THIS terminal first - never in a file (the robot is shared by many students):
    read -s GEMINI_API_KEY        (paste the key, Enter)
    export GEMINI_API_KEY"""
import os
import re
import sys
import time

import cv2

MODEL = "gemini-3.5-flash-lite"   # free key: 15 questions per minute, 500 per day
SEND_WIDTH = 640                  # wider pictures are made this wide before sending
JPEG_QUALITY = 85
TIMEOUT_MS = 30000                # gives up on one question after 30 s (no internet)
ANSWERS = ("FOUND", "OTHER", "NOTHING")

QUESTION = (
    "This photo is from the camera of a small robot that drives on a floor of white tiles, "
    "looking forward. It is searching the room for: {target}. It stopped because something "
    "may be on the floor right in front of it, at the bottom of the photo. The thin grey lines "
    "between the tiles are not objects.\n"
    "Start your answer with ONE of these words:\n"
    "FOUND - if you can see {target} anywhere in the photo\n"
    "OTHER - if something else is on the floor or in the way at the bottom of the photo\n"
    "NOTHING - if the floor at the bottom of the photo is clear (only tiles, a shadow or light)\n"
    "Then a dash and a few words saying what you see there. Example: OTHER - a black shoe")


class GeminiCheck:
    def __init__(self):
        if not os.environ.get("GEMINI_API_KEY"):
            raise SystemExit("No Gemini key in this terminal. Type:\n"
                             "    read -s GEMINI_API_KEY      (paste the key, Enter)\n"
                             "    export GEMINI_API_KEY\n"
                             "then start this again.")
        from google import genai            # loaded only when it's used (takes a while on the Pi)
        from google.genai import types
        self.types = types
        # keep the client in self: the connection closes when it's thrown away
        self.client = genai.Client(http_options=types.HttpOptions(timeout=TIMEOUT_MS))

    def ask(self, frame, target):
        """One camera picture (OpenCV BGR) -> (answer, words): answer = FOUND / OTHER /
        NOTHING / UNCLEAR / ERROR, words = what Gemini said (or the error)."""
        h, w = frame.shape[:2]
        if w > SEND_WIDTH:
            frame = cv2.resize(frame, (SEND_WIDTH, round(h * SEND_WIDTH / w)),
                               interpolation=cv2.INTER_AREA)
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            return "ERROR", "could not make a JPEG of the picture"
        try:
            reply = self.client.models.generate_content(
                model=MODEL,
                contents=[self.types.Part.from_bytes(data=jpeg.tobytes(), mime_type="image/jpeg"),
                          QUESTION.format(target=target)])
            words = (reply.text or "").strip()
        except Exception as e:                  # no internet, limit reached, ...
            return "ERROR", f"{type(e).__name__}: {e}"
        first = re.match(r"\W*(FOUND|OTHER|NOTHING)\b", words, re.IGNORECASE)
        return (first.group(1).upper() if first else "UNCLEAR"), words


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit("python3 gemini_check.py keys picture.jpg [more pictures ...]")
    target = sys.argv[1]
    gemini = GeminiCheck()
    for name in sys.argv[2:]:
        frame = cv2.imread(name)
        if frame is None:
            print(f"{name}: can't read this picture")
            continue
        start = time.time()
        answer, words = gemini.ask(frame, target)
        print(f"{name}: {answer}  ({time.time() - start:.1f} s)")
        print(f"  Gemini said: {words}")
