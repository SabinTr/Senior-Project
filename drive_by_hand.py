"""Drive the robot by hand, one small move at a time, to find out how far each part of the
go-around really needs to be. Run it ON THE ROBOT from ~/sabin (next to roam_and_orbit.py):
    sudo systemctl stop robot-bridge
    python3 drive_by_hand.py
Type letters and press Enter. Several letters = several moves, e.g. fff = 3 steps forward.
    f = forward one small step (STEP_CM) - same speed, steering and sensor check as the go-around.
        f's in a row on one line are driven as ONE drive (straighter): ffffffff = one 40 cm drive
    b = back one small step (the sensor can't see backwards, so only small steps)
    l = turn left 90 deg,  r = turn right 90 deg - the same turns as the go-around
    q = done
At the end (also after Ctrl+C) it prints all your moves, e.g. "forward 35 cm (7 steps)".
It only calls the functions in roam_and_orbit.py, nothing new."""
import signal
import subprocess
import time

import roam_and_orbit as r

STEP_CM = 5          # one f / b step, as the robot program counts it


def summary(moves):
    """Moves like ['f', 'f', 'l', 'f'] -> ['forward 10 cm (2 steps)', 'turn LEFT', ...]"""
    out, steps = [], 0
    for m in moves + ["end"]:
        if m in ("f", "b"):
            steps += 1 if m == "f" else -1
            continue
        if steps:
            way = "forward" if steps > 0 else "back"
            n = abs(steps)
            out.append(f"{way} {n * STEP_CM} cm ({n} step{'s' if n != 1 else ''})")
        steps = 0
        if m in ("l", "r"):
            out.append("turn " + ("RIGHT" if m == "r" else "LEFT"))
    return out


def this_leg(moves):
    """Steps since the last turn (forward minus back)."""
    steps = 0
    for m in reversed(moves):
        if m in ("l", "r"):
            break
        steps += 1 if m == "f" else -1
    return steps


def main():
    state = subprocess.run(["systemctl", "is-active", "robot-bridge"],
                           capture_output=True, text=True).stdout.strip()
    if state == "active":
        raise SystemExit("robot-bridge is running and will stop the motors.\n"
                         "Run:  sudo systemctl stop robot-bridge   then start this again.")
    signal.signal(signal.SIGHUP, r.stop_on_signal)
    signal.signal(signal.SIGTERM, r.stop_on_signal)
    robot = r.Robot()
    moves = []
    try:
        r.load_learned_turns()
        # Without this the camera's "straight" was its crooked head's angle, and every turn
        # ended a few degrees too far right (user, 2026-11-29: "Camera can't see the tiles").
        while True:
            input("Robot lined up with the tiles (it takes this as 'straight'), tile joints in "
                  "front of it, nothing in the way. Press Enter...")
            if robot.tiles is None:
                break
            seen = [a for a in (robot.tiles.angle() for _ in range(5)) if a is not None]
            if len(seen) >= 3:
                robot.tiles.calibrate_straight()
                break
            print("  The camera can't see the tile lines here, so it can't learn what 'straight' "
                  "looks like.\n  Move the robot a little (joints in front of it) and try again.")
        robot.readings = []
        print("f = forward a step, b = back a step, l = turn left, r = turn right, q = done")
        done = False
        while not done:
            steps = this_leg(moves)
            line = input(f"[this part so far: {steps * STEP_CM} cm] f / b / l / r / q: ")
            keys = line.strip().lower().replace(" ", "")
            i = 0
            while i < len(keys):
                key = keys[i]
                i += 1
                if key == "f":
                    # f's in a row = ONE drive without stopping: single 0.6 s steps didn't stay
                    # straight (the steering corrects only ~3x a second, each start nudges it)
                    n = 1
                    while i < len(keys) and keys[i] == "f":
                        n, i = n + 1, i + 1
                    if not r.drive_forward_cm(robot, n * STEP_CM):
                        print(f"  blocked: something closer than {r.SAFE_CM} cm in front - "
                              "this drive not counted")
                        break
                    moves.extend(["f"] * n)
                elif key == "b":
                    r.drive_for(robot, r.DRIVE_START_SECONDS + STEP_CM / r.FORWARD_CM_PER_SEC,
                                forward=-r.DRIVE_SPEED)
                    moves.append("b")
                elif key in ("l", "r"):
                    r.quarter_turn(robot, key == "r")
                    moves.append(key)
                elif key == "q":
                    done = True
                    break
                else:
                    print(f"  '{key}'? Use f, b, l, r or q.")
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        # same safe stop as roam_and_orbit.py: no more Ctrl+C now, stop 3 times
        for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
            signal.signal(sig, signal.SIG_IGN)
        for _ in range(3):
            robot.stop()
            time.sleep(0.1)
        if robot.tiles is not None:
            robot.tiles.release()
        print("\nYour moves:")
        for line in summary(moves) or ["(none)"]:
            print("  " + line)


if __name__ == "__main__":
    main()
