"""tools/blend.py — run film builds and renders through Blender in background mode.

Usage (from the project root, with the system Python):
  python tools/blend.py build --shot S10 [--only world,castle]       # build/<shot>.blend
  python tools/blend.py still --shot S10 [--frames 1260,1300] [--scale 40] [--only ...]
                              [--cam x,y,z:tx,ty,tz:lens] [--samples 16] [--tag name] [--quality draft|final]
  python tools/blend.py anim  --shot S10|all [--start F --end F] [--scale 100]   # PNG frames to build/frames/
  python tools/blend.py encode [--name film]                         # build/frames -> out/<name>.mp4
  python tools/blend.py sheet --shot S10 ...                         # (see tools/sheet.py)

Stills land in build/stills/<tag>_f<frame>.png. At most GPU_SLOTS Blender processes run at
once across every caller (lock files in build/locks); others wait. Logs: build/logs/.
"""
from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLENDER = os.environ.get("BLENDER", r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe")
FFMPEG = os.environ.get("FFMPEG", r"C:\ffmpeg\bin\ffmpeg.exe")
MAIN = os.path.join(ROOT, "film", "main.py")
LOGS = os.path.join(ROOT, "build", "logs")
LOCKS = os.path.join(ROOT, "build", "locks")
GPU_SLOTS = int(os.environ.get("FILM_GPU_SLOTS", "2"))
SHOT_IDS = [f"S{i:02d}" for i in range(1, 17)]


class GpuSlot:
    """Cross-process semaphore with GPU_SLOTS slots (msvcrt byte locks; released if we die)."""

    def __enter__(self):
        import msvcrt
        os.makedirs(LOCKS, exist_ok=True)
        waited = 0.0
        while True:
            for i in range(GPU_SLOTS):
                fh = open(os.path.join(LOCKS, f"slot{i}.lock"), "a+b")
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    self.fh = fh
                    if waited:
                        print(f"[blend] got GPU slot {i} after {waited:.0f}s", flush=True)
                    return self
                except OSError:
                    fh.close()
            if waited == 0:
                print(f"[blend] waiting for a GPU slot ({GPU_SLOTS} busy)...", flush=True)
            time.sleep(3)
            waited += 3

    def __exit__(self, *exc):
        import msvcrt
        try:
            self.fh.seek(0)
            msvcrt.locking(self.fh.fileno(), msvcrt.LK_UNLCK, 1)
        finally:
            self.fh.close()


def run_blender(args: list[str], log_name: str) -> int:
    os.makedirs(LOGS, exist_ok=True)
    log_path = os.path.join(LOGS, log_name + ".log")
    cmd = [BLENDER, "-b", "--factory-startup", "-y", "--python-exit-code", "3", "-P", MAIN, "--"] + args
    with GpuSlot():
        t0 = time.time()
        with open(log_path, "w", encoding="utf-8", errors="replace") as log:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=ROOT,
                                    text=True, encoding="utf-8", errors="replace")
            for line in proc.stdout:
                log.write(line)
                if line.startswith(("[film]", "[still]", "[anim]", "[check]", "[world]", "[castle]", "[armies]",
                                    "[characters]", "[demonking]", "[fx]", "Traceback", "  File")) \
                        or "Error" in line or "error:" in line.lower():
                    sys.stdout.write(line)
            proc.wait()
    print(f"[blend] exit={proc.returncode} {time.time() - t0:.1f}s log={log_path}", flush=True)
    return proc.returncode


def clear_placeholders(shot_id=None):
    """Delete 0-byte PNGs left by an interrupted anim so they render again."""
    n = 0
    for p in glob.glob(os.path.join(ROOT, "build", "frames", "*.png")):
        if os.path.getsize(p) == 0:
            os.remove(p)
            n += 1
    if n:
        print(f"[blend] removed {n} placeholder frames")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "still", "anim", "encode"])
    ap.add_argument("--shot", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--frames", default="")
    ap.add_argument("--scale", type=int, default=0)
    ap.add_argument("--samples", type=int, default=0)
    ap.add_argument("--quality", default="")
    ap.add_argument("--cam", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=0)
    ap.add_argument("--reuse", type=int, default=1)
    ap.add_argument("--name", default="film")
    ap.add_argument("--crf", type=int, default=16)
    ap.add_argument("--grain", type=int, default=4, help="ffmpeg temporal noise strength (0 = none, smaller file)")
    a = ap.parse_args()

    if a.cmd == "encode":
        frames = os.path.join(ROOT, "build", "frames", "%05d.png")
        os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
        out = os.path.join(ROOT, "out", a.name + ".mp4")
        audio = os.path.join(ROOT, "build", "audio", "score.wav")
        cmd = [FFMPEG, "-y", "-framerate", "24", "-start_number", str(a.start or 1), "-i", frames]
        if os.path.exists(audio):
            cmd += ["-i", audio, "-c:a", "aac", "-b:a", "192k", "-shortest"]
        vf = "scale=1920:804:flags=lanczos,pad=1920:1080:0:138:black"
        if a.grain:
            vf += f",noise=alls={a.grain}:allf=t"
        cmd += ["-vf", vf,
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(a.crf), "-preset", "slow",
                "-movflags", "+faststart", out]
        print(" ".join(cmd))
        sys.exit(subprocess.call(cmd))

    shots = SHOT_IDS if a.shot == "all" else [a.shot]
    if not a.shot:
        sys.exit("--shot is required (S01..S16, or 'all' for anim)")
    if a.cmd == "anim":
        clear_placeholders()
    rc = 0
    for sid in shots:
        args = [a.cmd, "--shot", sid]
        for k in ("only", "frames", "cam", "tag", "quality"):
            val = getattr(a, k)
            if val:
                args += [f"--{k}", val]
        scale = a.scale or (100 if a.cmd == "anim" else 40)
        args += ["--scale", str(scale), "--reuse", str(a.reuse if a.cmd == "anim" else 0)]
        for k in ("samples", "start", "end"):
            val = getattr(a, k)
            if val:
                args += [f"--{k}", str(val)]
        tag = a.tag or (a.only.replace(",", "+") if a.only else "all")
        rc = run_blender(args, f"{a.cmd}_{sid}_{tag}")
        if rc:
            break
    sys.exit(rc)


if __name__ == "__main__":
    main()
