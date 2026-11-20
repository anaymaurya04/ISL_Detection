"""
Build all visual assets for the ISL Detection presentation.

Outputs (presentation/assets/):
  class_distribution.png
  error_pairs.png
  confusion_matrix.png
  split_donut.png
  landmarks_diagram.png
  title_motif.png
  demo_<label>.png        real inference output from model.h5 + MediaPipe
  demo_grid.png           three-up composite
  metrics.json            latency numbers measured on this machine
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parent.parent
ASSETS = Path(__file__).resolve().parent / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- palette
NAVY = "#0B1F3A"
INK = "#0F172A"
TEAL = "#0F766E"
TEAL_BRIGHT = "#14B8A6"
CYAN = "#0891B2"
AMBER = "#D97706"
RED = "#DC2626"
SLATE = "#64748B"
MUTED = "#94A3B8"
BORDER = "#E2E8F0"
PAPER = "#FFFFFF"

plt.rcParams.update({
    "font.family": "Segoe UI",
    "font.size": 10,
    "axes.edgecolor": BORDER,
    "axes.labelcolor": SLATE,
    "xtick.color": SLATE,
    "ytick.color": SLATE,
    "axes.titlecolor": INK,
    "figure.facecolor": PAPER,
    "axes.facecolor": PAPER,
    "savefig.facecolor": PAPER,
})

LABELS = [str(i) for i in range(1, 10)] + [chr(c) for c in range(65, 91)]


def _clean(ax, grid_axis="x"):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BORDER)
    ax.grid(axis=grid_axis, color=BORDER, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- dataset
def load_dataset():
    df = pd.read_csv(ROOT / "keypoint.csv", header=None)
    counts = df[0].value_counts().reindex(LABELS).fillna(0).astype(int)
    return df, counts


def chart_class_distribution(counts: pd.Series):
    fig, ax = plt.subplots(figsize=(8.4, 3.55), dpi=220)
    x = np.arange(len(counts))
    colors = [TEAL if v >= 1200 else AMBER for v in counts.values]
    bars = ax.bar(x, counts.values, color=colors, width=0.68, zorder=3)
    max_idx = int(np.argmax(counts.values))
    min_idx = int(np.argmin(counts.values))
    for i in (max_idx, min_idx):
        bar = bars[i]
        v = counts.values[i]
        ax.text(bar.get_x() + bar.get_width() / 2, v + 55, f"{v:,}",
                ha="center", va="bottom", fontsize=8.0, color=INK,
                fontweight="bold")
    mean = counts.mean()
    ax.axhline(mean, color=NAVY, linewidth=1.0, linestyle=(0, (4, 3)), zorder=2)
    ax.text(0.3, mean + 65, f"mean {mean:,.0f}", ha="left",
            va="bottom", fontsize=7.6, color=NAVY)
    ax.set_xticks(x)
    ax.set_xticklabels(counts.index, fontsize=7.4)
    ax.set_ylim(0, counts.max() * 1.18)
    ax.set_ylabel("landmark samples", fontsize=8.5)
    ax.tick_params(axis="y", labelsize=7.5)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    _clean(ax, "y")
    ax.grid(axis="y", color=BORDER, linewidth=0.8)
    ax.grid(axis="x", visible=False)
    fig.tight_layout(pad=0.3)
    fig.savefig(ASSETS / "class_distribution.png")
    plt.close(fig)


def chart_split():
    train, val, test = 43138, 4794, 11983
    fig, ax = plt.subplots(figsize=(4.1, 3.3), dpi=220)
    values = [train, val, test]
    labels = ["Train", "Validation", "Test"]
    colors = [NAVY, TEAL_BRIGHT, AMBER]
    wedges, _ = ax.pie(values, colors=colors, startangle=90, counterclock=False,
                       wedgeprops=dict(width=0.30, edgecolor=PAPER, linewidth=2.5))
    ax.text(0, 0.08, f"{train + val + test:,}", ha="center", va="center",
            fontsize=15, fontweight="bold", color=INK)
    ax.text(0, -0.16, "samples", ha="center", va="center", fontsize=8.5, color=SLATE)
    for w, label, v, c in zip(wedges, labels, values, colors):
        ang = np.deg2rad((w.theta2 + w.theta1) / 2)
        x = 1.18 * np.cos(ang)
        y = 1.18 * np.sin(ang)
        ha = "left" if x >= 0 else "right"
        ax.text(x, y, f"{label}\n{v:,}", ha=ha, va="center", fontsize=8.2,
                color=INK, fontweight="bold", linespacing=1.25)
        ax.plot([0.82 * np.cos(ang), 1.05 * np.cos(ang)],
                [0.82 * np.sin(ang), 1.05 * np.sin(ang)],
                color=c, linewidth=1.1)
    ax.set_aspect("equal")
    ax.set_xlim(-1.65, 1.65)
    ax.set_ylim(-1.35, 1.35)
    fig.tight_layout(pad=0.1)
    fig.savefig(ASSETS / "split_donut.png", transparent=True)
    plt.close(fig)


# ---------------------------------------------------------------- results
def load_confusion():
    cm = np.load(ROOT / "reports" / "confusion_matrix.npy")
    return cm


def chart_error_pairs(cm: np.ndarray):
    errors = []
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            if i != j and cm[i, j] > 0:
                errors.append((LABELS[i], LABELS[j], int(cm[i, j])))
    errors.sort(key=lambda t: t[2], reverse=True)

    fig, ax = plt.subplots(figsize=(5.6, 1.55), dpi=220)
    y = np.arange(len(errors))[::-1]
    vals = [e[2] for e in errors]
    ax.barh(y, vals, color=[RED, AMBER][:len(errors)], height=0.42, zorder=3)
    for yy, (a, b, v) in zip(y, errors):
        ax.text(v + 0.18, yy, f"{v}", va="center", fontsize=10,
                fontweight="bold", color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{a}  →  {b}" for a, b, _ in errors], fontsize=10)
    ax.set_xlim(0, max(vals) * 1.25 + 1)
    ax.set_xlabel("misclassified samples", fontsize=8)
    ax.tick_params(axis="x", labelsize=7.5)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BORDER)
    ax.grid(axis="x", color=BORDER, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=0.2)
    fig.savefig(ASSETS / "error_pairs.png", transparent=True)
    plt.close(fig)


def chart_confusion(cm: np.ndarray):
    norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    cmap = LinearSegmentedColormap.from_list(
        "isl", ["#FFFFFF", "#DCEFEA", "#8FD3C7", TEAL_BRIGHT, TEAL, NAVY]
    )
    fig, ax = plt.subplots(figsize=(7.0, 6.1), dpi=220)
    im = ax.imshow(norm, cmap=cmap, vmin=0, vmax=1.0, interpolation="nearest")
    ax.set_xticks(np.arange(len(LABELS)))
    ax.set_yticks(np.arange(len(LABELS)))
    ax.set_xticklabels(LABELS, fontsize=6.2)
    ax.set_yticklabels(LABELS, fontsize=6.2)
    ax.set_xlabel("predicted", fontsize=8.5, labelpad=6)
    ax.set_ylabel("true", fontsize=8.5, labelpad=6)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(LABELS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(LABELS), 1), minor=True)
    ax.grid(which="minor", color="#F1F5F9", linewidth=0.35)
    ax.tick_params(which="minor", length=0)

    # annotate the only two off-diagonal cells
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            if i != j and cm[i, j] > 0:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                       edgecolor=RED, linewidth=1.6, zorder=5))
                ax.annotate(f"{int(cm[i, j])}", xy=(j, i), xytext=(j + 2.2, i - 1.8),
                            fontsize=8, color=RED, fontweight="bold",
                            arrowprops=dict(arrowstyle="-", color=RED, linewidth=1.0),
                            zorder=6)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.ax.tick_params(labelsize=6.5, length=0)
    cbar.outline.set_visible(False)
    cbar.set_label("row-normalised accuracy", fontsize=7.5)
    fig.tight_layout(pad=0.2)
    fig.savefig(ASSETS / "confusion_matrix.png")
    plt.close(fig)


# ---------------------------------------------------------------- landmarks
def get_landmarker():
    import mediapipe as mp
    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(ROOT / "hand_landmarker.task")),
        running_mode=VisionRunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.4,
    )
    return HandLandmarker.create_from_options(options)


HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]


def run_mediapipe(landmarker, image_bgr):
    import mediapipe as mp
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    return landmarker.detect(mp_image)


def predict_hands(model, image_bgr, results, labels):
    h, w = image_bgr.shape[:2]
    out = []
    for hand in results.hand_landmarks:
        pts = []
        for lm in hand:
            pts.append([int(lm.x * w), int(lm.y * h)])
        flat = []
        bx, by = pts[0]
        for x, y in pts:
            flat.extend([x - bx, y - by])
        m = max(abs(v) for v in flat) or 1.0
        feat = np.array([[v / m for v in flat]], dtype=np.float32)
        prob = model.predict(feat, verbose=0)[0]
        idx = int(np.argmax(prob))
        out.append((labels[idx], float(prob[idx]), pts))
    return out


def draw_overlay(image_bgr, pts, label, conf, scale=4):
    canvas = cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
    pts = [(x * scale, y * scale) for x, y in pts]
    for a, b in HAND_CONNECTIONS:
        cv2.line(canvas, pts[a], pts[b], (170, 255, 210), max(2, scale - 1), cv2.LINE_AA)
    for i, p in enumerate(pts):
        color = (80, 120, 255) if i in (4, 8, 12, 16, 20) else (255, 255, 255)
        cv2.circle(canvas, p, max(3, scale + 1), color, -1, cv2.LINE_AA)
        cv2.circle(canvas, p, max(3, scale + 1), (20, 30, 50), 1, cv2.LINE_AA)
    text = f"{label}  {conf:.1%}"
    cv2.putText(canvas, text, (18, 46), cv2.FONT_HERSHEY_DUPLEX, 1.15,
                (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(canvas, text, (18, 46), cv2.FONT_HERSHEY_DUPLEX, 1.15,
                (110, 255, 170), 2, cv2.LINE_AA)
    return canvas


def build_demo_images(model, landmarker):
    wanted = ["A", "B", "C", "5", "L", "Y"]
    chosen = {}
    for label in wanted:
        folder = ROOT / "images" / "data" / label
        files = sorted(folder.glob("*.jpg"))[:120]
        for f in files:
            img = cv2.imread(str(f))
            if img is None:
                continue
            img = cv2.flip(img, 1)  # same as dataset pipeline
            results = run_mediapipe(landmarker, img)
            if not results.hand_landmarks:
                continue
            preds = predict_hands(model, img, results, LABELS)
            if not preds:
                continue
            pred_label, conf, pts = preds[0]
            if pred_label == label and conf >= 0.90:
                canvas = draw_overlay(img, pts, label, conf)
                # dataset frames carry a green fringe on the left/bottom edge
                canvas = canvas[0:canvas.shape[0] - 10, 10:canvas.shape[1]]
                cv2.imwrite(str(ASSETS / f"demo_{label}.png"), canvas)
                chosen[label] = (str(f.name), conf)
                print(f"demo {label}: {f.name} -> {pred_label} {conf:.3f}")
                break
        if label not in chosen:
            print(f"WARNING: no confident correct sample for {label}")

    # composite three-up
    picks = [k for k in ["C", "5", "L"] if k in chosen]
    if len(picks) == 3:
        imgs = [cv2.imread(str(ASSETS / f"demo_{k}.png")) for k in picks]
        h = min(im.shape[0] for im in imgs)
        imgs = [cv2.resize(im, (h, h)) for im in imgs]
        gap = 14
        panel = np.full((h, h * 3 + gap * 4, 3), 248, dtype=np.uint8)
        for i, im in enumerate(imgs):
            x = gap + i * (h + gap)
            panel[:, x:x + h] = im
        cv2.imwrite(str(ASSETS / "demo_grid.png"), panel)
    return chosen


def build_landmark_diagram(landmarker):
    # find a clean single-hand image
    for cls in ["L", "5", "V", "B", "C", "A"]:
        for f in sorted((ROOT / "images" / "data" / cls).glob("*.jpg"))[:80]:
            img = cv2.imread(str(f))
            if img is None:
                continue
            img = cv2.flip(img, 1)
            res = run_mediapipe(landmarker, img)
            if len(res.hand_landmarks) == 1:
                h, w = img.shape[:2]
                pts = [(int(lm.x * w), int(lm.y * h)) for lm in res.hand_landmarks[0]]
                scale = 6
                canvas = cv2.resize(img, None, fx=scale, fy=scale,
                                    interpolation=cv2.INTER_LANCZOS4)
                pts_s = [(x * scale, y * scale) for x, y in pts]
                for a, b in HAND_CONNECTIONS:
                    cv2.line(canvas, pts_s[a], pts_s[b], (180, 235, 220), 3, cv2.LINE_AA)
                for i, p in enumerate(pts_s):
                    cv2.circle(canvas, p, 11, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(canvas, p, 11, (15, 118, 110), 2, cv2.LINE_AA)
                    txt = str(i)
                    fs = 0.42
                    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
                    cv2.putText(canvas, txt, (p[0] - tw // 2, p[1] + th // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, fs, (11, 31, 58), 1, cv2.LINE_AA)
                cv2.imwrite(str(ASSETS / "landmarks_diagram.png"),
                            canvas[0:canvas.shape[0] - 14, 14:canvas.shape[1]])
                print(f"landmarks diagram from {cls}/{f.name}")
                return
    print("WARNING: could not build landmark diagram")


def build_title_motif(landmarker):
    """Transparent, glowing hand skeleton for the title slide."""
    for cls in ["5", "L", "V", "B", "A"]:
        for f in sorted((ROOT / "images" / "data" / cls).glob("*.jpg"))[:60]:
            img = cv2.imread(str(f))
            if img is None:
                continue
            img = cv2.flip(img, 1)
            res = run_mediapipe(landmarker, img)
            if len(res.hand_landmarks) != 1:
                continue
            h, w = img.shape[:2]
            pts = [(int(lm.x * w), int(lm.y * h)) for lm in res.hand_landmarks[0]]
            scale = 10
            size = 128 * scale
            canvas = np.zeros((size, size, 4), dtype=np.uint8)
            pts_s = [(x * scale, y * scale) for x, y in pts]
            for a, b in HAND_CONNECTIONS:
                cv2.line(canvas, pts_s[a], pts_s[b], (170, 240, 225, 90), 6, cv2.LINE_AA)
            for p in pts_s:
                cv2.circle(canvas, p, 9, (200, 255, 240, 140), -1, cv2.LINE_AA)
            cv2.imwrite(str(ASSETS / "title_motif.png"), canvas)
            print(f"title motif from {cls}/{f.name}")
            return


# ---------------------------------------------------------------- main
def main():
    print("loading dataset...")
    df, counts = load_dataset()
    print(f"rows={len(df):,} classes={len(counts)} min={counts.min()} max={counts.max()}")
    chart_class_distribution(counts)
    chart_split()

    cm = load_confusion()
    print(f"confusion: {cm.sum():,} samples, {int(np.trace(cm)):,} correct, "
          f"{int(cm.sum() - np.trace(cm))} errors")
    chart_error_pairs(cm)
    chart_confusion(cm)

    print("loading keras model...")
    from tensorflow import keras
    model = keras.models.load_model(str(ROOT / "model.h5"))
    landmarker = get_landmarker()

    # latency: batch of 1000 random vectors, warmed up
    rng = np.random.default_rng(0)
    sample = rng.uniform(-1, 1, size=(1000, 42)).astype(np.float32)
    model.predict(sample[:50], verbose=0)
    t0 = time.perf_counter()
    model.predict(sample, verbose=0)
    dt = (time.perf_counter() - t0) / len(sample) * 1000
    print(f"inference latency: {dt:.3f} ms/sample")

    chosen = build_demo_images(model, landmarker)
    build_landmark_diagram(landmarker)
    build_title_motif(landmarker)

    stats = {
        "rows": int(len(df)),
        "classes": int(len(counts)),
        "min_per_class": int(counts.min()),
        "max_per_class": int(counts.max()),
        "mean_per_class": float(counts.mean()),
        "images": 42745,
        "test_samples": int(cm.sum()),
        "correct": int(np.trace(cm)),
        "errors": int(cm.sum() - np.trace(cm)),
        "accuracy": float(np.trace(cm) / cm.sum()),
        "latency_ms": float(dt),
        "demo": {k: {"file": v[0], "confidence": v[1]} for k, v in chosen.items()},
    }
    (ASSETS / "metrics.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    landmarker.close()


if __name__ == "__main__":
    main()
