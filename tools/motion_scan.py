"""tools/motion_scan.py — flicker / pop scan of build/frames (no numpy needed).

Downscales every frame to 96x40 grey with ffmpeg, then per shot reports mean-luma jumps and frame-difference spikes
(frames whose difference to the previous frame is far above the shot's median). Scripted events are listed separately.
"""
import os, subprocess, sys, statistics
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "film"))
import shots  # noqa: E402
W, H = 96, 40
FF = os.environ.get("FFMPEG", r"C:\ffmpeg\bin\ffmpeg.exe")
raw = subprocess.run([FF, "-v", "error", "-framerate", "24", "-start_number", "1", "-i",
                      os.path.join(ROOT, "build", "frames", "%05d.png"), "-vf", f"scale={W}:{H}:flags=area,format=gray",
                      "-f", "rawvideo", "-"], capture_output=True).stdout
n = len(raw) // (W * H)
fr = [raw[i * W * H:(i + 1) * W * H] for i in range(n)]
mean = [sum(f) / len(f) for f in fr]
diff = [0.0] + [sum(abs(a - b) for a, b in zip(fr[i], fr[i - 1])) / (W * H) for i in range(1, n)]
SCRIPTED = {"S01": "gate lights f134", "S15": "flash f1921-26, fade f1933-57", "S16": "fade in/out"}
print(f"frames {n}")
for s in shots.SHOTS.values():
    idx = range(s.f0, s.f1 + 1)
    d = [diff[i - 1] for i in idx if i > s.f0]
    med = statistics.median(d) or 0.01
    m = [mean[i - 1] for i in idx]
    spikes = [(i, round(diff[i - 1], 2)) for i in idx if i > s.f0 and diff[i - 1] > max(6 * med, med + 3.0)]
    jumps = [(i, round(mean[i - 1] - mean[i - 2], 1)) for i in idx if i > s.f0 and abs(mean[i - 1] - mean[i - 2]) > 4.0]
    print(f"{s.id} f{s.f0}-{s.f1} luma {min(m):.0f}-{max(m):.0f} diff median {med:.2f} max {max(d):.2f}"
          f" spikes {spikes[:8]}{'...' if len(spikes) > 8 else ''} jumps {jumps[:8]}"
          + (f"  [scripted: {SCRIPTED[s.id]}]" if s.id in SCRIPTED else ""))
