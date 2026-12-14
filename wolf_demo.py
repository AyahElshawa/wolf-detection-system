#!/usr/bin/env python3
"""
Wolf detection and response system - demo v1 (optional AI step)

What it does:
  1. Watches the camera continuously (low resolution, low frame rate to save energy)
  2. Notices movement by comparing each frame with the previous one
  3. With --ai: crops the photo around the moving area and asks the AI model
     "is this a wolf?" Only a wolf gets a response; anything else is just logged.
     Without --ai: every movement gets a response (like demo v0).
  4. Saves a "before" photo
  5. Plays a random human-voice clip (WAV) from the sounds folder
  6. Saves an "after" photo, so you can see how the animal reacted
  7. Writes the event to a CSV log
  8. Waits a cooldown period before it can respond again

Run it on the Pi:
  python3 wolf_demo.py --no-sound --debug          # like before, no AI
  python3 wolf_demo.py --ai --no-sound --debug     # with the wolf model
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

LOG_COLUMNS = ["time", "motion_score", "ai_used", "is_wolf", "wolf_score", "top_label", "ai_ms",
               "responded", "sound", "sound_played", "photo_before", "photo_after"]


def parse_args():
    p = argparse.ArgumentParser(description="Wolf deterrent demo: motion -> (AI) -> photo -> human voice -> photo -> log")
    p.add_argument("--sounds", default=str(HOME / "sounds"),
                   help="folder with .wav voice clips (default: ~/wolf-project/sounds)")
    p.add_argument("--out", default=str(HOME / "events"),
                   help="folder for photos and the log (default: ~/wolf-project/events)")
    p.add_argument("--pixel-threshold", type=int, default=25,
                   help="how much a pixel's brightness must change (0-255) to count as 'changed' (default: 25)")
    p.add_argument("--min-area", type=float, default=0.02,
                   help="share of pixels that must change to count as movement, 0.02 = 2%% (default: 0.02)")
    p.add_argument("--cooldown", type=float, default=20.0,
                   help="seconds to wait after a response before reacting again (default: 20)")
    p.add_argument("--fps", type=float, default=10.0,
                   help="camera frame rate; lower uses less energy (default: 10)")
    p.add_argument("--audio-device", default="plughw:CARD=Headphones,DEV=0",
                   help="ALSA device for the 3.5 mm jack; use '' for the system default")
    p.add_argument("--no-sound", action="store_true", help="don't play sounds (testing without a speaker)")
    p.add_argument("--debug", action="store_true", help="print the live motion score")
    p.add_argument("--ai", action="store_true", help="only respond when the AI model thinks it's a wolf")
    p.add_argument("--wolf-threshold", type=float, default=0.30,
                   help="wolf score (0-1) needed to count as a wolf (default: 0.30)")
    p.add_argument("--ai-gap", type=float, default=1.0,
                   help="minimum seconds between two AI checks while something keeps moving (default: 1)")
    return p.parse_args()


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


def motion_mask(prev, cur, pixel_threshold):
    """True for every pixel whose brightness changed by more than pixel_threshold."""
    return np.abs(cur - prev) > pixel_threshold


def motion_crop_box(mask, main_size, margin=1.4, min_side=320):
    """Square box (x0, y0, x1, y1) in main-photo pixels around the moving area.

    The low-res stream shows the same view as the main photo, just smaller,
    so x and y are scaled separately.
    """
    ys, xs = np.nonzero(mask)
    lh, lw = mask.shape
    mw, mh = main_size
    # percentiles instead of min/max, so a few noisy pixels don't stretch the box
    x0, x1 = np.percentile(xs, [5, 95]) * mw / lw
    y0, y1 = np.percentile(ys, [5, 95]) * mh / lh
    side = max(x1 - x0, y1 - y0) * margin
    side = int(min(max(side, min_side), mw, mh))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left = int(min(max(cx - side / 2, 0), mw - side))
    top = int(min(max(cy - side / 2, 0), mh - side))
    return left, top, left + side, top + side


# ---------- logging ----------

def open_log(log_path):
    """Start a new log if the old one has different columns (e.g. from demo v0)."""
    if log_path.exists():
        with open(log_path, newline="") as f:
            header = next(csv.reader(f), [])
        if header != LOG_COLUMNS:
            old = log_path.with_name(f"events_old_{datetime.now():%Y%m%d_%H%M%S}.csv")
            log_path.rename(old)
            print(f"Old log has different columns, moved it to {old.name}")


def log_event(log_path, row):
    new_file = not log_path.exists()
    with open(log_path, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(LOG_COLUMNS)
        writer.writerow(row)


# ---------- main ----------

def main():
    args = parse_args()
    out_dir = Path(args.out)
    photo_dir = out_dir / "photos"
    photo_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "events.csv"
    open_log(log_path)

    sounds = find_sounds(args.sounds)
    if not sounds:
        print(f"No .wav files found in {args.sounds} - the response is logged without a sound.")
    elif args.no_sound:
        print("No-sound mode: the chosen clip is shown and logged, but not played.")

    if args.ai:
        import wolf_ai_model  # only needed (and only slow to load) with --ai
        print("Loading the wolf model...")
        t0 = time.perf_counter()
        wolf_ai_model.load_model()
        print(f"  ready in {time.perf_counter() - t0:.1f} s (wolf threshold {args.wolf_threshold:.0%})")

    picam2 = Picamera2()
    config = picam2.create_video_configuration(
        main={"size": MAIN_SIZE, "format": "XBGR8888"},   # arrays come out as [R, G, B, 255]
        lores={"size": LORES_SIZE, "format": "YUV420"},
        controls={"FrameRate": args.fps},
    )
    picam2.configure(config)
    picam2.start()
    print("Camera starting, waiting 2 s for the exposure to settle...")
    time.sleep(2)

    lores = picam2.stream_configuration("lores")
    w, h = lores["size"]
    stride = lores["stride"]

    prev = grab_gray(picam2, w, h, stride)
    last_trigger = -args.cooldown
    last_ai_check = -args.ai_gap
    last_ignored_photo = -args.cooldown
    last_sound = None
    responses = 0
    checks = 0

    mode = "AI on: responds only to wolves" if args.ai else "AI off: responds to any movement"
    print(f"Watching for movement ({mode}; trigger at {args.min_area:.1%} of pixels changed). Ctrl+C to stop.")
    try:
        while True:
            cur = grab_gray(picam2, w, h, stride)
            mask = motion_mask(prev, cur, args.pixel_threshold)
            score = float(mask.mean())
            prev = cur

            if args.debug:
                print(f"  motion {score:6.2%}", end="\r", flush=True)

            now = time.monotonic()
            if score < args.min_area or now - last_trigger < args.cooldown:
                continue
            if args.ai and now - last_ai_check < args.ai_gap:
                continue

            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            print(f"\n[{datetime.now():%H:%M:%S}] Movement detected ({score:.1%} of pixels changed)")

            # One full-resolution frame: used for the AI check and saved as the "before" photo
            request = picam2.capture_request()
            frame = request.make_array("main")[:, :, :3]

            wolf, wolf_score, top_label, ai_ms = "", "", "", ""
            if args.ai:
                last_ai_check = now
                checks += 1
                x0, y0, x1, y1 = motion_crop_box(mask, MAIN_SIZE)
                t0 = time.perf_counter()
                crop_score, crop_label, _ = wolf_ai_model.wolf_score(frame[y0:y1, x0:x1])
                full_score, full_label, _ = wolf_ai_model.wolf_score(frame)
                ai_ms = int((time.perf_counter() - t0) * 1000)
                wolf_score, top_label = max((crop_score, crop_label), (full_score, full_label))
                wolf = wolf_score >= args.wolf_threshold
                print(f"  AI: {'WOLF' if wolf else 'not a wolf'} (wolf score {wolf_score:.0%}, "
                      f"top guess: {top_label}, {ai_ms} ms)")

                if not wolf:
                    # Log it, and keep a photo now and then so you can check what the model saw
                    photo = ""
                    if now - last_ignored_photo >= args.cooldown:
                        last_ignored_photo = now
                        photo = f"{stamp}_check{checks:03d}_notwolf.jpg"
                        request.save("main", str(photo_dir / photo))
                        print(f"  saved {photo}")
                    request.release()
                    log_event(log_path, [datetime.now().isoformat(timespec="seconds"), f"{score:.4f}",
                                         True, False, f"{wolf_score:.4f}", top_label, ai_ms,
                                         False, "", False, photo, ""])
                    print("  no response")
                    prev = grab_gray(picam2, w, h, stride)
                    continue

            # ---- respond ----
            last_trigger = now
            responses += 1

            before = photo_dir / f"{stamp}_{responses:03d}_before.jpg"
            request.save("main", str(before))
            request.release()
            print(f"  saved {before.name}")

            sound_name, played = "", False
            if sounds:
                clip = pick_sound(sounds, last_sound)
                last_sound = clip
                sound_name = clip.name
                if args.no_sound:
                    print(f"  (no speaker) would play {sound_name}")
                else:
                    print(f"  playing {sound_name}")
                    played = play_sound(clip, args.audio_device)

            after = photo_dir / f"{stamp}_{responses:03d}_after.jpg"
            picam2.capture_file(str(after))
            print(f"  saved {after.name}")

            ai_cols = [True, wolf, f"{wolf_score:.4f}", top_label, ai_ms] if args.ai else [False, "", "", "", ""]
            log_event(log_path, [datetime.now().isoformat(timespec="seconds"), f"{score:.4f}", *ai_cols,
                                 True, sound_name, played, before.name, after.name])
            print(f"  logged response #{responses}; next response possible in {args.cooldown:.0f} s")

            # Start fresh after the response, so the photos/sound don't count as new movement
            prev = grab_gray(picam2, w, h, stride)

    except KeyboardInterrupt:
        extra = f", {checks} AI check(s)" if args.ai else ""
        print(f"\nStopped. {responses} response(s){extra} logged in {log_path}")
    finally:
        picam2.stop()


if __name__ == "__main__":
    main()
