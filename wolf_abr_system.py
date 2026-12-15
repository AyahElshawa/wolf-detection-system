#!/usr/bin/env python3
"""
Energy-Efficient Wolf Detection & Automated Behavioural Response (ABR) System
Hardware: Raspberry Pi 4B + Pi Camera Module 3 Wide + Mini PIR + 3-5V Speaker
Pipeline: PIR Interrupt -> Camera Wake -> Stage 1 (YOLO11n NCNN Animal Crop)
          -> Stage 2 (Custom YOLO11n-cls NCNN Wolf Verifier) -> Audio Deterrent
"""

import csv
import random
import subprocess
import time
from datetime import datetime
from pathlib import Path

import cv2
from gpiozero import MotionSensor, OutputDevice
from picamera2 import Picamera2
from ultralytics import YOLO

try:
    from libcamera import controls as cam_controls
except ImportError:
    cam_controls = None

# =============================================================================
# 1. CONFIGURATION PARAMETERS
# =============================================================================
PIR_GPIO_PIN = 17               # Mini PIR OUT pin (BCM numbering -> Physical Pin 11)
SPEAKER_ENABLE_PIN = 27         # Optional MOSFET / Amp SHDN pin (set None if unused)

DETECTOR_MODEL_PATH = "models/yolo11n_ncnn_model"
CLASSIFIER_MODEL_PATH = "models/wolf_cls_ncnn_model"
AUDIO_DIR = Path("audio_clips")
LOG_DIR = Path("logs")
CAPTURE_DIR = LOG_DIR / "captures"
CSV_LOG_PATH = LOG_DIR / "detections.csv"

# Vision & Model Settings (MUST match export imgsz!)
CAM_RESOLUTION = (640, 480)
STAGE1_IMGSZ = 320              # Fast on Pi 4B CPU (~100-160 ms)
STAGE2_IMGSZ = 224              # Matches training imgsz=224
STAGE1_CONF = 0.30              # Animal box detection threshold
WOLF_CONF_THRESH = 0.72         # Stage 2 confidence required to declare a wolf
TWO_STAGE_MODE = True           # True = Detect+Crop+Classify (best for 120 deg lens)
FULL_FRAME_FALLBACK = False     # Set True ONLY for close-up macro tests in the lab

# COCO class IDs that look like canids/mammals (pretrained COCO has no 'wolf' class)
ANIMAL_CLASS_IDS = {
    15: "cat",
    16: "dog",      # Wolves trigger 'dog' in COCO >90% of the time
    17: "horse",
    18: "sheep",
    19: "cow",
    21: "bear",
}
PERSON_CLASS_ID = 0

# ABR Timing & Anti-Habituation Settings (Suraci et al. / Zanette et al.)
ACTIVE_WINDOW_SEC = 10.0        # How long camera stays awake after a PIR trigger
CONFIRM_FRAMES = 2              # Consecutive wolf frames needed (kills false alarms)
PRE_PLAYBACK_DELAY_SEC = 2.0    # Baseline observation delay before playing voice
COOLDOWN_SEC = 15.0             # Minimum silence between deterrent playbacks
CROP_PADDING_RATIO = 0.12       # Expand animal box by 12% so ears/snout stay intact


# =============================================================================
# 2. INITIALIZATION HELPERS
# =============================================================================
def setup_logging():
    CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
    if not CSV_LOG_PATH.exists():
        with open(CSV_LOG_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "timestamp", "mode", "stage1_label", "stage1_conf",
                "wolf_conf", "inference_ms", "action", "audio_clip", "image_file"
            ])


def log_event(mode, s1_label, s1_conf, wolf_conf, inf_ms, action, clip_name, img_file):
    with open(CSV_LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            datetime.now().isoformat(timespec="seconds"),
            mode,
            s1_label,
            f"{s1_conf:.3f}",
            f"{wolf_conf:.3f}",
            f"{inf_ms:.1f}",
            action,
            clip_name,
            img_file,
        ])


def find_wolf_class_index(classifier_model):
    """Dynamically find the 'wolf' index (ImageFolder sorts classes alphabetically)."""
    names = classifier_model.names
    for idx, label in names.items():
        if str(label).strip().lower() == "wolf":
            return int(idx)
    raise ValueError(f"Could not find 'wolf' class in classifier names: {names}")


def init_camera():
    """Configure Pi Camera Module 3 Wide (kept STOPPED until PIR triggers)."""
    picam2 = Picamera2()
    config = picam2.create_preview_configuration(
        main={"format": "RGB888", "size": CAM_RESOLUTION}
    )
    picam2.configure(config)
    return picam2


def wake_camera(picam2):
    picam2.start()
    if cam_controls is not None:
        try:
            picam2.set_controls({"AfMode": cam_controls.AfModeEnum.Continuous})
        except Exception:
            pass
    # Brief warm-up for Auto Exposure & Autofocus on Camera Module 3
    time.sleep(0.35)


def crop_with_padding(frame, xyxy, pad_ratio=0.12):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = map(int, xyxy)
    bw, bh = x2 - x1, y2 - y1
    pad_x = int(bw * pad_ratio)
    pad_y = int(bh * pad_ratio)
    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(w, x2 + pad_x)
    cy2 = min(h, y2 + pad_y)
    if cx2 - cx1 < 20 or cy2 - cy1 < 20:
        return None
    return frame[cy1:cy2, cx1:cx2]


def play_random_human_voice(amp_enable_pin=None):
    """Selects a random calm human voice .wav clip and plays it via ALSA (aplay)."""
    clips = sorted(list(AUDIO_DIR.glob("*.wav")))
    if not clips:
        print("[AUDIO] No .wav files found in 'audio_clips/'. Simulating playback.")
        return "SIMULATED_NO_WAV"

    chosen = random.choice(clips)
    print(f"[AUDIO] Playing anti-habituation clip: {chosen.name}")

    if amp_enable_pin is not None:
        amp_enable_pin.on()
        time.sleep(0.05)  # Allow Class-D amplifier to power up cleanly

    try:
        subprocess.run(["aplay", "-q", str(chosen)], check=False, timeout=20)
    except Exception as exc:
        print(f"[AUDIO] Playback error: {exc}")
    finally:
        if amp_enable_pin is not None:
            amp_enable_pin.off()

    return chosen.name


# =============================================================================
# 3. TWO-STAGE INFERENCE FUNCTION
# =============================================================================
def analyze_frame(frame_bgr, detector, classifier, wolf_idx):
    """
    Returns (is_wolf, wolf_conf, stage1_label, stage1_conf, best_box, elapsed_ms)
    """
    t0 = time.perf_counter()

    if TWO_STAGE_MODE and detector is not None:
        det_res = detector.predict(
            frame_bgr,
            imgsz=STAGE1_IMGSZ,
            conf=STAGE1_CONF,
            verbose=False,
        )[0]

        animal_candidates = []
        person_seen = False

        if det_res.boxes is not None and len(det_res.boxes) > 0:
            for box in det_res.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                if cls_id == PERSON_CLASS_ID and conf > 0.45:
                    person_seen = True
                elif cls_id in ANIMAL_CLASS_IDS:
                    animal_candidates.append((conf, cls_id, box.xyxy[0].tolist()))

        # Check detected animal crops (highest confidence first)
        if animal_candidates:
            animal_candidates.sort(key=lambda item: item[0], reverse=True)
            best_wolf_conf = 0.0
            best_match = (False, 0.0, "none", 0.0, None)

            for s1_conf, cls_id, xyxy in animal_candidates[:3]:
                crop = crop_with_padding(frame_bgr, xyxy, CROP_PADDING_RATIO)
                if crop is None:
                    continue
                cls_res = classifier.predict(crop, imgsz=STAGE2_IMGSZ, verbose=False)[0]
                wolf_conf = float(cls_res.probs.data[wolf_idx])

                if wolf_conf > best_wolf_conf:
                    best_wolf_conf = wolf_conf
                    best_match = (
                        wolf_conf >= WOLF_CONF_THRESH,
                        wolf_conf,
                        ANIMAL_CLASS_IDS[cls_id],
                        s1_conf,
                        xyxy,
                    )

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return (*best_match, elapsed_ms)

        # If a human walked by with no animal detected, skip immediately
        if person_seen or not FULL_FRAME_FALLBACK:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            label = "person_ignored" if person_seen else "no_animal"
            return False, 0.0, label, 0.0, None, elapsed_ms

    # Single-stage / Full-frame fallback mode
    cls_res = classifier.predict(frame_bgr, imgsz=STAGE2_IMGSZ, verbose=False)[0]
    wolf_conf = float(cls_res.probs.data[wolf_idx])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return (
        wolf_conf >= WOLF_CONF_THRESH,
        wolf_conf,
        "full_frame",
        1.0,
        None,
        elapsed_ms,
    )


# =============================================================================
# 4. MAIN EVENT-DRIVEN LOOP (PIR STANDBY -> CAMERA -> AI -> AUDIO -> STANDBY)
# =============================================================================
def main():
    setup_logging()

    print("[INIT] Loading NCNN models into RAM...")
    detector = YOLO(DETECTOR_MODEL_PATH, task="detect") if TWO_STAGE_MODE else None
    classifier = YOLO(CLASSIFIER_MODEL_PATH, task="classify")
    wolf_idx = find_wolf_class_index(classifier)
    print(f"[INIT] Classifier classes: {classifier.names} (wolf_idx={wolf_idx})")

    pir = MotionSensor(PIR_GPIO_PIN, queue_len=2, sample_rate=10, threshold=0.5)
    amp_enable = OutputDevice(SPEAKER_ENABLE_PIN, initial_value=False) if SPEAKER_ENABLE_PIN else None
    picam2 = init_camera()

    print("[INIT] Letting PIR sensor stabilize for 5 seconds...")
    time.sleep(5)
    last_deterrent_time = 0.0

    print("[READY] System in LOW-POWER STANDBY (Camera OFF). Waiting for PIR motion...")
    try:
        while True:
            # Blocks with ~0% CPU until the mini PIR detects infrared motion
            pir.wait_for_motion()
            print(f"\n[{datetime.now().strftime('%H:%M:%S')}] PIR TRIGGERED -> Waking camera...")

            wake_camera(picam2)
            window_end = time.time() + ACTIVE_WINDOW_SEC
            consecutive_wolves = 0

            try:
                while time.time() < window_end:
                    frame = picam2.capture_array()
                    is_wolf, wolf_conf, s1_label, s1_conf, box, inf_ms = analyze_frame(
                        frame, detector, classifier, wolf_idx
                    )

                    print(
                        f"  Stage1={s1_label} ({s1_conf:.2f}) | "
                        f"WolfProb={wolf_conf:.2f} | {inf_ms:.0f} ms"
                    )

                    if is_wolf:
                        consecutive_wolves += 1
                    else:
                        consecutive_wolves = 0

                    # Confirm wolf across multiple consecutive frames before responding
                    if consecutive_wolves >= CONFIRM_FRAMES:
                        now = time.time()
                        ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
                        img_name = f"wolf_{ts_str}.jpg"

                        # Draw bounding box & confidence onto saved evidence photo
                        annotated = frame.copy()
                        if box is not None:
                            x1, y1, x2, y2 = map(int, box)
                            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
                        cv2.putText(
                            annotated,
                            f"WOLF {wolf_conf:.2f}",
                            (12, 32),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.9,
                            (0, 0, 255),
                            2,
                        )
                        cv2.imwrite(str(CAPTURE_DIR / img_name), annotated)

                        if (now - last_deterrent_time) >= COOLDOWN_SEC:
                            print(
                                f"[ALERT] Wolf confirmed ({wolf_conf:.2f})! "
                                f"Waiting {PRE_PLAYBACK_DELAY_SEC}s pre-playback delay..."
                            )
                            time.sleep(PRE_PLAYBACK_DELAY_SEC)
                            clip_played = play_random_human_voice(amp_enable)
                            last_deterrent_time = time.time()
                            log_event(
                                "two_stage" if TWO_STAGE_MODE else "single_stage",
                                s1_label, s1_conf, wolf_conf, inf_ms,
                                "DETERRENT_PLAYED", clip_played, img_name
                            )
                        else:
                            print("[ALERT] Wolf confirmed, skipping audio (cooldown active).")
                            log_event(
                                "two_stage" if TWO_STAGE_MODE else "single_stage",
                                s1_label, s1_conf, wolf_conf, inf_ms,
                                "COOLDOWN_SKIP", "none", img_name
                            )
                        break  # End active window after handling confirmation

                    # Extend window slightly if PIR still sees movement
                    if pir.motion_detected:
                        window_end = min(window_end + 1.0, time.time() + ACTIVE_WINDOW_SEC)

            finally:
                # Immediately shut down camera pipeline to drop power draw
                picam2.stop()
                print("[SLEEP] Camera stopped. Waiting for PIR to reset...")
                pir.wait_for_no_motion(timeout=5)
                print("[STANDBY] Back in low-power PIR standby.")

    except KeyboardInterrupt:
        print("\n[EXIT] Shutting down cleanly...")
    finally:
        try:
            picam2.stop()
        except Exception:
            pass
        if amp_enable is not None:
            amp_enable.off()


if __name__ == "__main__":
    main()
