"""tools/render_all.py — final render of every shot with 2 workers (odd / even shots), resumable.

  python tools/render_all.py [S01 S02 ...]
Frames go to build/frames/#####.png (global numbers); existing frames are skipped.
"""
import os, subprocess, sys, threading, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
shots = sys.argv[1:] or [f"S{i:02d}" for i in range(1, 17)]
lanes = [shots[0::2], shots[1::2]]
lock = threading.Lock()
def lane(ids):
    for s in ids:
        t0 = time.time()
        r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "blend.py"), "anim", "--shot", s,
                            "--quality", "final", "--reuse", "0", "--scale", "100"],
                           cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        with lock:
            tail = [l for l in r.stdout.splitlines() if l.startswith(("[anim]", "[blend]", "Traceback")) or "Error" in l]
            print(f"== {s} rc={r.returncode} {time.time() - t0:.0f}s " + " | ".join(tail[-3:]), flush=True)
ts = [threading.Thread(target=lane, args=(l,)) for l in lanes]
[t.start() for t in ts]; [t.join() for t in ts]
n = len([f for f in os.listdir(os.path.join(ROOT, "build", "frames")) if f.endswith(".png") and os.path.getsize(os.path.join(ROOT, "build", "frames", f)) > 0])
print(f"RENDER DONE frames on disk: {n}")
