"""tools/sheet.py — contact sheet of stills for review (ffmpeg only, no PIL).

  python tools/sheet.py out.jpg img1.png img2.png ... [--cols 3] [--w 640]

Each tile is scaled to --w wide (16:9) and labelled with its file name.
"""
from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys

FFMPEG = os.environ.get("FFMPEG", r"C:\ffmpeg\bin\ffmpeg.exe")
FONT = "C\\:/Windows/Fonts/arial.ttf"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--w", type=int, default=640)
    a = ap.parse_args()
    w, h = a.w, a.w * 9 // 16
    n = len(a.images)
    cols = min(a.cols, n)
    rows = math.ceil(n / cols)
    cmd = [FFMPEG, "-y", "-loglevel", "error"]
    for p in a.images:
        cmd += ["-i", p]
    parts = []
    for i, p in enumerate(a.images):
        label = os.path.splitext(os.path.basename(p))[0].replace(":", "-")
        parts.append(f"[{i}:v]scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,"
                      f"drawtext=fontfile='{FONT}':text='{label}':x=8:y=8:fontsize=18:fontcolor=white:box=1:boxcolor=black@0.5[t{i}]")
    # pad with black tiles so xstack gets a full grid
    for i in range(n, rows * cols):
        parts.append(f"color=c=black:s={w}x{h}:d=1[t{i}]")
    layout = "|".join(f"{(i % cols) * w}_{(i // cols) * h}" for i in range(rows * cols))
    inputs = "".join(f"[t{i}]" for i in range(rows * cols))
    parts.append(f"{inputs}xstack=inputs={rows * cols}:layout={layout}[out]")
    cmd += ["-filter_complex", ";".join(parts), "-map", "[out]", "-frames:v", "1", "-q:v", "3", a.out]
    rc = subprocess.call(cmd)
    if rc == 0:
        print(a.out)
    sys.exit(rc)


if __name__ == "__main__":
    main()
