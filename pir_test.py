#!/usr/bin/env python3
"""
PIR test for the wolf project (AM312 mini PIR on a Raspberry Pi 4).

Wiring (read the labels printed on the AM312 board; on most boards OUT is the middle pin):
  PIR VCC -> Pi pin 1  (3.3 V)   NOT 5 V: the AM312's output high is close to its supply
                                 voltage, and Pi GPIOs only tolerate 3.3 V
  PIR OUT -> Pi pin 11 (GPIO17)
  PIR GND -> Pi pin 6  (GND)
  Double-check before powering on: swapping VCC and GND can kill the sensor.

The AM312 has no jumper or pots (unlike the HC-SR501):
  hold time fixed at about 2 s, retriggerable (stays high while something keeps moving)
  range about 3-5 m, cone up to about 100 degrees; the software decides how long to stay awake

Run it on the Pi (in the venv):
  python3 pir_test.py              # GPIO17, 60 s warm-up
  python3 pir_test.py --warmup 5   # skip most of the warm-up when re-testing
Stop it with Ctrl+C.

What it shows: each trigger, how long the output stayed high, and the
share of time the PIR was active. That share is roughly the share of time
the camera would need to be on.
"""

import argparse
import time
from datetime import datetime

from gpiozero import DigitalInputDevice


def main():
    p = argparse.ArgumentParser(description="Test the AM312 PIR sensor")
    p.add_argument("--pin", type=int, default=17, help="GPIO number of the PIR output (default: 17)")
    p.add_argument("--warmup", type=float, default=60.0,
                   help="seconds to wait after power-on; a PIR can fire randomly right after power-on (default: 60)")
    args = p.parse_args()

    pir = DigitalInputDevice(args.pin, pull_up=False)

    if args.warmup > 0:
        print(f"Warming up for {args.warmup:.0f} s, stay out of view...")
        time.sleep(args.warmup)

    print(f"Watching GPIO{args.pin}. Wave a hand or walk past. Ctrl+C to stop.")
    start = time.monotonic()
    active_total = 0.0
    count = 0
    try:
        while True:
            # Blocking wait: the CPU stays idle until the PIR output changes
            if not pir.wait_for_active(timeout=1):
                continue
            t0 = time.monotonic()
            count += 1
            print(f"[{datetime.now():%H:%M:%S}] motion #{count}", end="", flush=True)
            while not pir.wait_for_inactive(timeout=1):
                pass
            held = time.monotonic() - t0
            active_total += held
            share = active_total / (time.monotonic() - start)
            print(f"  output high for {held:.1f} s  (PIR active {share:.1%} of the time so far)")
    except KeyboardInterrupt:
        elapsed = time.monotonic() - start
        print(f"\nStopped after {elapsed:.0f} s: {count} trigger(s), active {active_total / elapsed:.1%} of the time.")
    finally:
        pir.close()


if __name__ == "__main__":
    main()
