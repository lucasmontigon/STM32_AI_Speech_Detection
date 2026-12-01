#!/usr/bin/env python3
"""
Phase 4, step 2 — Shows the detections of the real-time firmware (make APP=stream).

    python listen.py                 # detections (green) and sign of life (grey)
    python listen.py --debug         # also the best class at every decision (100 ms)
    python listen.py --port /dev/ttyACM1

While listening, type then Enter:  +  (threshold +5 %)   -  (threshold -5 %)   v  (decisions on/off)

Lines sent by the board:
    KWS <word> <score>                    word detected
    LIVE <s> late=<n> max=<us> thr=<%>    every second
    DBG <word> <score>                    with --debug
    THRESHOLD <n>                         after + or -
Older firmware versions sent the same lines in French (retards=, seuil=, SEUIL): both are understood.
Quit: Ctrl+C
"""
import argparse
import sys
import threading
import time

import serial

GREEN, GRAY, YELLOW, RESET = "\033[1;32m", "\033[0;90m", "\033[0;33m", "\033[0m"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--debug", action="store_true", help="show every decision")
    ap.add_argument("--live", action="store_true", help="also show the LIVE lines")
    args = ap.parse_args()

    try:
        ser = serial.Serial(args.port, args.baud, timeout=0.5)
    except serial.SerialException as e:
        sys.exit(f"Cannot open {args.port}: {e}")
    if args.debug:
        time.sleep(0.2)
        ser.write(b"v")
    print(f"Connected to {args.port}. Speak! (+ / - then Enter: threshold; Ctrl+C: quit)\n")

    def keyboard():
        """Sends the typed commands (+, -, v) to the board."""
        for cmd in sys.stdin:
            for ch in cmd.strip():
                if ch in "+-v":
                    ser.write(ch.encode())
    threading.Thread(target=keyboard, daemon=True).start()

    t0, n_kws = time.time(), 0
    try:
        while True:
            line = ser.readline().decode("ascii", errors="replace").strip()
            if not line:
                continue
            t = time.time() - t0
            if line.startswith("KWS "):
                n_kws += 1
                _, word, score = line.split()
                print(f"{GREEN}[{t:7.1f} s]  >>> {word.upper():8s} {score} %{RESET}", flush=True)
            elif line.startswith("LIVE"):
                on_time = "late=0" in line.split() or "retards=0" in line.split()
                if args.live or not on_time:
                    print(f"{GRAY}[{t:7.1f} s]  {line}{RESET}", flush=True)
            elif line.startswith(("THRESHOLD", "SEUIL")):
                print(f"{YELLOW}[{t:7.1f} s]  threshold: {line.split()[1]} %{RESET}", flush=True)
            elif line.startswith("DBG "):
                print(f"{GRAY}[{t:7.1f} s]  {line[4:]}{RESET}", flush=True)
            else:
                print(f"{YELLOW}{line}{RESET}", flush=True)
    except KeyboardInterrupt:
        print(f"\n{n_kws} detection(s) in {time.time() - t0:.0f} s.")
    finally:
        if args.debug:
            ser.write(b"v")
        ser.close()


if __name__ == "__main__":
    main()
