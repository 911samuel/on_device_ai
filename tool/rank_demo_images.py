#!/usr/bin/env python3
"""Rank candidate demo photos by how confidently the bundled model classifies them.

Demo prep tool. Point it at a folder of photos and it tells you which ones will
make the app look good on stage — and which will embarrass you — before the
audience is watching.

    python3 tool/rank_demo_images.py ~/Desktop/demo_candidates

It runs the same MobileNetV2 float32 model the app ships, through the same
reference interpreter used by `tool/reference_predict.py`, under **both** fitting
strategies the app offers (stretch and the ImageNet centre-crop) so you can see
which toggle position to demo each photo with.

Requires the reference tooling only: tensorflow, numpy, Pillow. The app needs
none of it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

REPO = Path(__file__).resolve().parent.parent
MODEL = REPO / "assets/models/mobilenet_v2_1.0_224.tflite"
LABELS = REPO / "assets/models/imagenet_labels_1001.txt"

INPUT = 224
CROP_RATIO = 0.875  # ImageNet convention: 224 of 256

# The threshold the app and the integration suite treat as "decisive".
DECISIVE = 0.50
SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}


def load_model() -> tuple[tf.lite.Interpreter, dict, dict, list[str]]:
    interp = tf.lite.Interpreter(model_path=str(MODEL))
    interp.allocate_tensors()
    labels = LABELS.read_text().splitlines()
    return interp, interp.get_input_details()[0], interp.get_output_details()[0], labels


def stretch(image: Image.Image) -> Image.Image:
    return image.resize((INPUT, INPUT), Image.BILINEAR)


def centre_crop(image: Image.Image) -> Image.Image:
    short_side = round(INPUT / CROP_RATIO)
    scale = short_side / min(image.size)
    scaled = image.resize(
        (round(image.width * scale), round(image.height * scale)), Image.BILINEAR
    )
    left = (scaled.width - INPUT) // 2
    top = (scaled.height - INPUT) // 2
    return scaled.crop((left, top, left + INPUT, top + INPUT))


def predict(interp, inp, out, labels, image: Image.Image) -> tuple[str, float, float]:
    """Returns (top-1 label, top-1 confidence, margin over runner-up)."""
    array = (np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0)[None, ...]
    interp.set_tensor(inp["index"], array)
    interp.invoke()
    scores = interp.get_tensor(out["index"])[0]
    order = np.argsort(scores)[::-1]
    top, second = int(order[0]), int(order[1])
    return labels[top], float(scores[top]), float(scores[top] - scores[second])


def verdict(confidence: float, margin: float) -> str:
    if confidence >= 0.80:
        return "EXCELLENT — lead with this"
    if confidence >= DECISIVE:
        return "GOOD — safe to demo"
    if margin < 0.10:
        return "AVOID — app will say 'Inconclusive'"
    return "WEAK — app will say 'Low confidence'"


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2

    folder = Path(argv[1]).expanduser()
    if not folder.is_dir():
        print(f"Not a directory: {folder}")
        return 2

    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in SUFFIXES)
    if not files:
        print(f"No images found in {folder}")
        return 1

    interp, inp, out, labels = load_model()
    rows = []
    for path in files:
        try:
            # exif_transpose matches what the app's decoder does for you.
            image = ImageOps.exif_transpose(Image.open(path))
        except Exception as error:  # noqa: BLE001 - report and continue
            print(f"  ! {path.name}: cannot read ({error})")
            continue
        s_label, s_conf, s_margin = predict(interp, inp, out, labels, stretch(image))
        c_label, c_conf, c_margin = predict(interp, inp, out, labels, centre_crop(image))
        best_conf, best_margin = (
            (s_conf, s_margin) if s_conf >= c_conf else (c_conf, c_margin)
        )
        rows.append(
            {
                "name": path.name,
                "size": image.size,
                "stretch": (s_label, s_conf),
                "crop": (c_label, c_conf),
                "best": "Stretch" if s_conf >= c_conf else "Centre-crop",
                "verdict": verdict(best_conf, best_margin),
                "sort": best_conf,
            }
        )

    rows.sort(key=lambda r: r["sort"], reverse=True)

    print(f"\n{len(rows)} image(s), best first. Demo each with the toggle in 'Use' below.\n")
    header = f"{'image':26s} {'stretch':32s} {'centre-crop':32s} {'use':12s} verdict"
    print(header)
    print("-" * len(header))
    for r in rows:
        s_label, s_conf = r["stretch"]
        c_label, c_conf = r["crop"]
        print(
            f"{r['name'][:25]:26s} "
            f"{s_label[:22]:23s}{s_conf:6.1%}   "
            f"{c_label[:22]:23s}{c_conf:6.1%}   "
            f"{r['best']:12s} {r['verdict']}"
        )

    keepers = [r for r in rows if r["sort"] >= DECISIVE]
    print(
        f"\n{len(keepers)} of {len(rows)} clear the {DECISIVE:.0%} bar the app calls "
        f"'decisive'. Put those in your gallery."
    )
    if len(keepers) < len(rows):
        print(
            "The rest are still useful — they demonstrate the app admitting low "
            "confidence, which is a feature. Just don't lead with them."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
