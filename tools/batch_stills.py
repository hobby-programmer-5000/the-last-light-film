"""tools/batch_stills.py — full-build stills for several shots with chosen frames, 2 workers.

  python tools/batch_stills.py --tag fix_integrator S03:300,340,384 S09:1057,1128,1195 [--scale 40]
  FILM_FAST_GI=off python tools/batch_stills.py --tag gi_off S13:1668

Each item is SHOT:frames (global, comma separated). Stills land in build/stills/<tag>_<shot>_f<frame>.png.
Extra args after `--` go to tools/blend.py (e.g. -- --cam x,y,z:tx,ty,tz:lens). Logs: build/logs/.
"""
import argparse
import os
import queue
import subprocess
import sys
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("items", nargs="+")
    ap.add_argument("--tag", default="batch")
    ap.add_argument("--scale", default="40")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    q = queue.Queue()
    for it in a.items:
        shot, frames = it.split(":", 1)
        q.put((shot, frames))
    lock = threading.Lock()
    fails = []

    def work():
        while True:
            try:
                shot, frames = q.get_nowait()
            except queue.Empty:
                return
            cmd = [sys.executable, os.path.join(ROOT, "tools", "blend.py"), "still", "--shot", shot, "--frames", frames,
                   "--scale", a.scale, "--tag", f"{a.tag}_{shot}"] + extra
            r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
            keep = ("[film] grade", "[film] mesa", "[film] S13", "[still]", "[blend]", "Traceback", "  File", "Error")
            lines = [ln for ln in r.stdout.splitlines() if ln.startswith(keep) or "Error" in ln]
            with lock:
                print(f"== {shot} rc={r.returncode}\n" + "\n".join(lines[-16:]), flush=True)
                if r.returncode:
                    fails.append(shot)

    ts = [threading.Thread(target=work) for _ in range(max(1, a.workers))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    print(f"BATCH DONE fails={fails}", flush=True)


if __name__ == "__main__":
    main()
