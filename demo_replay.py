"""
Instant recorded demo fallback.

Cycles the six demo frames that were produced by the REAL model
(model.h5 + MediaPipe) on dataset images:
    assets/demo/demo_A.png
    assets/demo/demo_B.png
    assets/demo/demo_C.png
    assets/demo/demo_5.png
    assets/demo/demo_L.png
    assets/demo/demo_Y.png

Controls: ESC = quit, SPACE = next sign.
"""

import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets" / "demo"
ORDER = ["A", "B", "C", "5", "L", "Y"]
HOLD_SECONDS = 3.0
WINDOW = "Indian Sign Language Detector - Recorded Demo"


def load_frames():
    frames = []
    for label in ORDER:
        path = ASSETS / f"demo_{label}.png"
        img = cv2.imread(str(path))
        if img is None:
            continue
        # fit inside 820x820 while keeping aspect
        h, w = img.shape[:2]
        scale = min(820.0 / w, 820.0 / h, 1.0)
        if scale < 1.0:
            img = cv2.resize(img, (int(w * scale), int(h * scale)),
                             interpolation=cv2.INTER_AREA)
        frames.append((label, img))
    return frames


def label_frame(img, label, index, total):
    canvas = img.copy()
    cv2.putText(canvas, f"{index}/{total}", (canvas.shape[1] - 90, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(canvas, f"{index}/{total}", (canvas.shape[1] - 90, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"RECORDED DEMO  |  real model output  |  sign {label}",
                (14, canvas.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(canvas, f"RECORDED DEMO  |  real model output  |  sign {label}",
                (14, canvas.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (210, 255, 225), 1, cv2.LINE_AA)
    return canvas


def main():
    frames = load_frames()
    if not frames:
        print("ERROR: no demo images found in presentation/assets/")
        print("Expected demo_A.png, demo_B.png, demo_C.png, demo_5.png, demo_L.png, demo_Y.png")
        return 1

    print(f"Loaded {len(frames)} recorded frames. ESC = quit, SPACE = next.")
    shown = 0
    try:
        while True:
            for i, (label, img) in enumerate(frames, start=1):
                canvas = label_frame(img, label, i, len(frames))
                cv2.imshow(WINDOW, canvas)
                shown += 1
                deadline = time.time() + HOLD_SECONDS
                advance = False
                while time.time() < deadline:
                    key = cv2.waitKey(30) & 0xFF
                    if key == 27:  # ESC
                        return 0
                    if key == 32:  # SPACE
                        advance = True
                        break
                if advance:
                    continue
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    return 0
    except KeyboardInterrupt:
        return 0
    finally:
        cv2.destroyAllWindows()
        print(f"Closed after showing {shown} frames.")


if __name__ == "__main__":
    sys.exit(main())
