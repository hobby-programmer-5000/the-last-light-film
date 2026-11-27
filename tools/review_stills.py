"""tools/review_stills.py — render full-build review stills for many shots with 2 workers.

  python tools/review_stills.py [--tag full] [--scale 40] [S01 S02 ...]
"""
import subprocess, sys, os, threading, queue, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRAMES = {
    "S01": "60,100,140", "S02": "170,210,280", "S03": "300,340,380", "S04": "400,430,470",
    "S05": "529,625,700", "S06": "740,782,830", "S07": "870,896,955", "S08": "970,1010,1050",
    "S09": "1080,1150,1195", "S10": "1210,1260,1315", "S11": "1330,1420,1505", "S12": "1520,1540,1595",
    "S13": "1620,1668,1720", "S14": "1740,1817,1865", "S15": "1880,1912,1924,1950", "S16": "1985,2041,2090",
}
ap = argparse.ArgumentParser()
ap.add_argument("shots", nargs="*")
ap.add_argument("--tag", default="full")
ap.add_argument("--scale", default="40")
ap.add_argument("--quality", default="draft")
a = ap.parse_args()
q = queue.Queue()
for s in (a.shots or list(FRAMES)):
    q.put(s)
lock = threading.Lock()
def work():
    while True:
        try:
            s = q.get_nowait()
        except queue.Empty:
            return
        r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "blend.py"), "still", "--shot", s,
                            "--frames", FRAMES[s], "--scale", a.scale, "--tag", f"{a.tag}_{s}", "--quality", a.quality],
                           cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        with lock:
            lines = [l for l in r.stdout.splitlines() if l.startswith(("[film] built", "[still]", "[blend]", "Traceback", "  File")) or "Error" in l]
            print(f"== {s} rc={r.returncode}\n" + "\n".join(lines[-14:]), flush=True)
ts = [threading.Thread(target=work) for _ in range(2)]
[t.start() for t in ts]; [t.join() for t in ts]
print("REVIEW DONE")
