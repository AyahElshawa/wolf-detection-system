#!/usr/bin/env python3
"""
 detection and response system - AI part

Shared interface (agreed in the project plan):
    is_wolf(image) -> (True/False, confidence, top_label)

How it works:
  Uses MobileNetV3 (a small, fast image classifier) pre-trained on ImageNet.
  ImageNet already has wolf classes, so no training is needed for a first test:
      269 timber wolf, 270 white/arctic wolf, 271 red wolf
  The "wolf score" is the model's total probability for those three classes.
  ImageNet also has 100+ dog breeds (incl. husky and malamute), so the model
  has to choose between "wolf" and "dog", which is exactly the hard case.

Test it on a single photo (no camera needed):
  python3 wolf_ai.py some_photo.jpg
  python3 wolf_ai.py photos/*.jpg

The first run downloads the model weights (~22 MB) into ~/.cache/torch.
"""

import sys
import time

import numpy as np
import torch
from PIL import Image
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

WOLF_CLASSES = {269: "timber wolf", 270: "white wolf", 271: "red wolf"}
DEFAULT_THRESHOLD = 0.30  # wolf score needed to count as a wolf (tune this in testing)

_model = None
_preprocess = None
_categories = None


def load_model():
    """Load the model once (takes a few seconds on the Pi); later calls reuse it."""
    global _model, _preprocess, _categories
    if _model is None:
        torch.set_num_threads(4)  # the Pi 4 has 4 cores
        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V2
        _model = mobilenet_v3_large(weights=weights).eval()
        _preprocess = weights.transforms()  # resize to 224x224 and normalise, as in training
        _categories = weights.meta["categories"]
    return _model


def wolf_score(image):
    """Return (wolf_probability, top_label, top_probability) for one image.

    image: a PIL image, or a numpy array of shape (H, W, 3) in RGB order.
    """
    model = load_model()
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image[:, :, :3])
    image = image.convert("RGB")
    batch = _preprocess(image).unsqueeze(0)
    with torch.inference_mode():
        probs = torch.softmax(model(batch)[0], dim=0)
    score = float(sum(probs[i] for i in WOLF_CLASSES))
    top = int(torch.argmax(probs))
    return score, _categories[top], float(probs[top])


def is_wolf(image, threshold=DEFAULT_THRESHOLD):
    """The shared interface: (is it a wolf?, wolf confidence 0-1, model's top label)."""
    score, top_label, _ = wolf_score(image)
    return score >= threshold, score, top_label


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 wolf_ai.py photo1.jpg [photo2.jpg ...]")
        sys.exit(1)
    print("Loading model...")
    t0 = time.perf_counter()
    load_model()
    print(f"  loaded in {time.perf_counter() - t0:.1f} s\n")
    for path in sys.argv[1:]:
        img = Image.open(path)
        t0 = time.perf_counter()
        wolf, score, label = is_wolf(img)
        ms = (time.perf_counter() - t0) * 1000
        verdict = "WOLF" if wolf else "not a wolf"
        print(f"{path}: {verdict}  (wolf score {score:.0%}, top guess: {label}, {ms:.0f} ms)")


if __name__ == "__main__":
    main()
