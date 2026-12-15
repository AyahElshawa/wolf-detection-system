#!/usr/bin/env python3
"""
Wolf detection and response system - PIR-gated version (energy saving).

The camera is OFF while nothing warm moves. The AM312 PIR sensor wakes it:

  1. Wait for the PIR (the CPU sleeps; the camera is stopped)
  2. PIR fires -> start the camera, let the exposure settle (~1 s)
  3. Check for movement in the picture (same check as wolf_demo.py)
  4. Optional --ai: only respond if the wolf model says "wolf"
  5. Respond: "before" photo -> human-voice clip -> "after" photo -> log
  6. No PIR signal for --awake seconds -> stop the camera, back to step 1

It also logs every time the camera was on (camera_log.csv), so you can show
how much of the time the camera actually ran. That number is the energy story.

Wiring (AM312): VIN -> pin 1 (3.3 V), GND -> pin 9, OUT -> pin 11 (GPIO17)

Run it on the Pi (in the venv, from ~/wolf-detection):
  python3 wolf_pir.py --no-sound --debug             # PIR + motion, no AI
  python3 wolf_pir.py --ai --no-sound --debug        # PIR + motion + wolf model
  python3 wolf_pir.py --no-pir --ai --no-sound       # camera always on (demo with a screen:
                                                     #   a PIR can't see a video of a wolf)
Stop it with Ctrl+C.
"""

import argparse
import csv
import random
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from picamera2 import Picamera2

HOME = Path.home() / "wolf-detection"

MAIN_SIZE = (1920, 1080)   # resolution of the saved photos
LORES_SIZE = (320, 240)    # small stream used only for motion detection

EVENT_COLUMNS = ["time", "motion_score", "ai_used", "is_wolf", "wolf_score", "top_label", "ai_ms",
                 "responded", "sound", "sound_played", "photo_before", "photo_after"]
CAMERA_COLUMNS = ["camera_on", "camera_off", "seconds_on", "events", "share_on_since_start"]


def parse_args():
    p = argparse.ArgumentParser(description="PIR-gated wolf deterrent: PIR -> camera on -> motion -> (AI) -> voice -> camera off")
    p.add_argument("--pin", type=int, default=17, help="GPIO number of the PIR output (default: 17)")
    p.add_argument("--no-pir", action="store_true",
                   help="ignore the PIR and keep the camera on (for demos with a video on a screen)")
    p.add_argument("--warmup", type=float, default=30.0,
                   help="seconds to wait after start before trusting the PIR (default: 30)")
    p.add_argument("--awake", type=float, default=10.0,
                   help="keep the camera on this many seconds after the last PIR signal (default: 10)")
    p.add_argument("--settle", type=float, default=1.0,
                   help="seconds to let the exposure settle after the camera starts (default: 1)")
    p.add_argument("--sounds", default=str(HOME / "sounds"),
                   help="folder with .wav voice clips (default: ~/wolf-detection/sounds)")
    p.add_argument("--out", default=str(HOME / "events"),
                   help="folder for photos and logs (default: ~/wolf-detection/events)")
    p.add_argument("--pixel-threshold", type=int, default=25,
                   help="how much a pixel's brightness must change (0-255) to count as 'changed' (default: 25)")
    p.add_argument("--min-area", type=float, default=0.02,
                   help="share of pixels that must change to count as movement, 0.02 = 2%% (default: 0.02)")
    p.add_argument("--cooldown", type=float, default=20.0,
                   help="seconds to wait after a response before responding again (default: 20)")
    p.add_argument("--fps", type=float, default=10.0, help="camera frame rate while on (default: 10)")
    p.add_argument("--audio-device", default="plughw:CARD=Headphones,DEV=0",
                   help="ALSA device for the 3.5 mm jack; use '' for the system default")
    p.add_argument("--no-sound", action="store_true", help="don't play sounds (testing without a speaker)")
    p.add_argument("--debug", action="store_true", help="print the live motion score while the camera is on")
    p.add_argument("--ai", action="store_true", help="only respond when the AI model thinks it's a wolf")
    p.add_argument("--wolf-threshold", type=float, default=0.30,
                   help="wolf score (0-1) needed to count as a wolf (default: 0.30)")
    p.add_argument("--ai-gap", type=float, default=1.0,
                   help="minimum seconds between two AI checks while something keeps moving (default: 1)")
    return p.parse_args()


# ---------- AI (optional) ----------

def load_ai():
    """Import the wolf model from wolf_ai.py (or wolf_ai_model.py) and load it once."""
    try:
        import wolf_ai as ai
    except ImportError:
        import wolf_ai_model as ai
    print("Loading the wolf model (a few seconds)...")
    ai.load_model()
    return ai


# ---------- sound ----------

def find_sounds(folder):
    return sorted(Path(folder).glob("*.wav"))


def pick_sound(sounds, last):
    """Pick a random clip, but not the same one twice in a row (avoids habituation)."""
    choices = [s for s in sounds if s != last] or sounds
    return random.choice(choices)


def play_sound(path, device):
    """Play a WAV file with aplay. Blocks until the clip has finished."""
    cmd = ["aplay", "-q"] + (["-D", device] if device else []) + [str(path)]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError:
        print("  ! 'aplay' is not installed: run  sudo apt install alsa-utils")
        return False
    if result.returncode != 0 and device:
        print(f"  ! could not play on '{device}': {result.stderr.strip()}")
        print("  ! trying the system default output instead")
        result = subprocess.run(["aplay", "-q", str(path)], capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  ! sound failed: {result.stderr.strip()}")
        return False
    return True


# ---------- motion ----------

def grab_gray(picam2, w, h, stride):
    """Grab one low-res frame and return its brightness (Y) channel as a 2D array."""
    buf = picam2.capture_buffer("lores")
    return buf[: stride * h].reshape(h, stride)[:, :w].astype(np.int16)


def motion_crop_box(mask, main_size, pad=0.25, min_frac=0.25):
    """Box (x0, y0, x1, y1) in main-image pixels around the changed pixels, with some margin."""
    ys, xs = np.nonzero(mask)
    mh, mw = mask.shape
    W, H = main_size
    # ignore stray single pixels: use the 2nd-98th percentile of the changed area
    x0, x1 = np.percentile(xs, [2, 98]) * W / mw
    y0, y1 = np.percentile(ys, [2, 98]) * H / mh
    bw = max(x1 - x0, W * min_frac) * (1 + 2 * pad)
    bh = max(y1 - y0, H * min_frac) * (1 + 2 * pad)
    side = max(bw, bh)  # square crop, like the model's 224x224 input
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = min(side, W, H)
    x0 = int(np.clip(cx - side / 2, 0, W - side))
    y0 = int(np.clip(cy - side / 2, 0, H - side))
    return x0, y0, x0 + int(side), y0 + int(side)


# ---------- logging ----------

def append_row(path, columns, row):
    new_file = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(columns)
        writer.writerow(row)


# ---------- one event ----------

def handle_event(picam2, state, mask, score, args, ai, sounds, photo_dir, event_log):
    """Movement seen while the camera is on: (AI) -> before photo -> voice -> after photo -> log."""
    state["events"] += 1
    n = state["events"]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"\n[{datetime.now():%H:%M:%S}] Movement in the picture ({score:.1%} of pixels changed)")

    request = picam2.capture_request()
    try:
        frame = request.make_array("main")
        wolf, wscore, label, ai_ms = "", "", "", ""
        respond = True
        if ai is not None:
            x0, y0, x1, y1 = motion_crop_box(mask, MAIN_SIZE)
            t0 = time.monotonic()
            wscore, label, _ = ai.wolf_score(frame[y0:y1, x0:x1, :3])
            ai_ms = round((time.monotonic() - t0) * 1000)
            wolf = wscore >= args.wolf_threshold
            respond = wolf
            print(f"  AI: {'WOLF' if wolf else 'not a wolf'} (wolf score {wscore:.0%}, top guess: {label}, {ai_ms} ms)")
            wscore = f"{wscore:.4f}"
        before = photo_dir / f"{stamp}_{n:03d}_{'before' if respond else 'notwolf'}.jpg"
        request.save("main", str(before))
    finally:
        request.release()
    print(f"  saved {before.name}")

    sound_name, played, after_name = "", False, ""
    if respond:
        state["last_response"] = time.monotonic()
        if sounds:
            clip = pick_sound(sounds, state["last_sound"])
            state["last_sound"] = clip
            sound_name = clip.name
            if args.no_sound:
                print(f"  (no speaker) would play {sound_name}")
            else:
                print(f"  playing {sound_name}")
                played = play_sound(clip, args.audio_device)
        after = photo_dir / f"{stamp}_{n:03d}_after.jpg"
        picam2.capture_file(str(after))
        after_name = after.name
        print(f"  saved {after_name}; next response possible in {args.cooldown:.0f} s")
    else:
        print("  no response")

    append_row(event_log, EVENT_COLUMNS, [
        datetime.now().isoformat(timespec="seconds"), f"{score:.4f}", ai is not None, wolf, wscore,
        label, ai_ms, respond, sound_name, played, before.name, after_name])


# ---------- one camera session ----------

def camera_session(picam2, pir, args, ai, sounds, photo_dir, event_log, state):
    """Camera on until the PIR has been quiet for --awake seconds. Returns the number of events."""
    w, h = LORES_SIZE
    picam2.start()
    time.sleep(args.settle)  # let the auto-exposure settle, or the first frames look like motion
    stride = picam2.stream_configuration("lores")["stride"]
    prev = grab_gray(picam2, w, h, stride)
    last_pir = time.monotonic()
    last_ai = -1e9
    events_before = state["events"]
    try:
        while True:
            now = time.monotonic()
            if pir is not None:
                if pir.is_active:
                    last_pir = now
                elif now - last_pir > args.awake:
                    break

            cur = grab_gray(picam2, w, h, stride)
            mask = np.abs(cur - prev) > args.pixel_threshold
            score = float(mask.mean())
            prev = cur
            if args.debug:
                quiet = "" if pir is None else f"  PIR {'high' if pir.is_active else 'low '}"
                print(f"  motion {score:6.2%}{quiet}", end="\r", flush=True)

            if score < args.min_area or now - state["last_response"] < args.cooldown:
                continue
            if ai is not None and now - last_ai < args.ai_gap:
                continue
            last_ai = now
            handle_event(picam2, state, mask, score, args, ai, sounds, photo_dir, event_log)
            # start fresh, so the photos and sound don't count as new movement
            prev = grab_gray(picam2, w, h, stride)
            last_pir = time.monotonic()
    finally:
        picam2.stop()
    return state["events"] - events_before


# ---------- main ----------

def main():
    args = parse_args()
    out_dir = Path(args.out)
    photo_dir = out_dir / "photos"
    photo_dir.mkdir(parents=True, exist_ok=True)
    event_log = out_dir / "pir_events.csv"
    camera_log = out_dir / "camera_log.csv"

    sounds = find_sounds(args.sounds)
    if not sounds:
        print(f"No .wav files found in {args.sounds} - responses are logged without a sound.")
    elif args.no_sound:
        print("No-sound mode: the chosen clip is shown and logged, but not played.")

    ai = load_ai() if args.ai else None

    picam2 = Picamera2()
    config = picam2.create_video_configuration(
        main={"size": MAIN_SIZE, "format": "XBGR8888"},  # RGB(X) array for the AI
        lores={"size": LORES_SIZE, "format": "YUV420"},
        controls={"FrameRate": args.fps},
    )
    picam2.configure(config)  # configured once; start()/stop() switch it on and off

    pir = None
    if not args.no_pir:
        from gpiozero import DigitalInputDevice
        pir = DigitalInputDevice(args.pin, pull_up=False)
        if args.warmup > 0:
            print(f"PIR warming up for {args.warmup:.0f} s, stay out of view...")
            time.sleep(args.warmup)

    state = {"events": 0, "last_response": -1e9, "last_sound": None}
    start = time.monotonic()
    on_total = 0.0
    wakeups = 0
    try:
        if pir is None:
            print("No-PIR mode: camera stays on. Ctrl+C to stop.")
            camera_session(picam2, None, args, ai, sounds, photo_dir, event_log, state)
        while pir is not None:
            print(f"Camera off. Waiting for the PIR on GPIO{args.pin}... (Ctrl+C to stop)")
            while not pir.wait_for_active(timeout=1):  # CPU idles here
                pass
            wakeups += 1
            on_at = datetime.now()
            t0 = time.monotonic()
            print(f"\n[{on_at:%H:%M:%S}] PIR triggered (#{wakeups}) -> camera on")
            n = 0
            try:
                n = camera_session(picam2, pir, args, ai, sounds, photo_dir, event_log, state)
            finally:
                secs = time.monotonic() - t0
                on_total += secs
                share = on_total / (time.monotonic() - start)
                print(f"\n[{datetime.now():%H:%M:%S}] camera off after {secs:.1f} s, {n} event(s). "
                      f"Camera was on {share:.1%} of the time so far.")
                append_row(camera_log, CAMERA_COLUMNS, [
                    on_at.isoformat(timespec="seconds"), datetime.now().isoformat(timespec="seconds"),
                    f"{secs:.1f}", n, f"{share:.4f}"])
    except KeyboardInterrupt:
        elapsed = time.monotonic() - start
        print(f"\nStopped after {elapsed:.0f} s: {wakeups} PIR wake-up(s), {state['events']} event(s).")
        if pir is not None and elapsed > 0:
            print(f"The camera was on {on_total:.0f} s = {on_total / elapsed:.1%} of the time.")
        print(f"Logs: {event_log} and {camera_log}")
    finally:
        picam2.close()
        if pir is not None:
            pir.close()


if __name__ == "__main__":
    main()
