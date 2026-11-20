"""Render every slide of deck.html to a 3200x1800 PNG using headless Chrome.

Usage:  python presentation/render_preview.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DECK = ROOT / "deck.html"
OUT = ROOT / "preview"
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

SLIDES = 16


def main() -> int:
    OUT.mkdir(exist_ok=True)
    if not CHROME.exists():
        print(f"Chrome not found at {CHROME}", file=sys.stderr)
        return 1

    for i in range(1, SLIDES + 1):
        target = OUT / f"s{i:02d}.png"
        url = DECK.as_uri() + f"#s{i}"
        cmd = [
            str(CHROME),
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--allow-file-access-from-files",
            "--force-device-scale-factor=2",
            "--window-size=1600,900",
            "--virtual-time-budget=3000",
            f"--screenshot={target}",
            url,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not target.exists():
            print(f"slide {i} failed\n{proc.stderr[-800:]}", file=sys.stderr)
            return 1
        print(f"rendered {target.name}")

    print(f"done: {SLIDES} slides -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
