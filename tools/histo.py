"""tools/histo.py — luma percentiles and channel maxima of PNG stills (BIBLE §3 black point / highlight check).

  python tools/histo.py build/stills/r2_S01_f00060.png ...            # one line per image
  python tools/histo.py --box 0.3,0.5,0.6,0.8 img.png                 # region (fractions of w,h; or pixels)
  python tools/histo.py --json out.json imgs...                       # also write the numbers

Columns: luma p1 / p5 / p50 / p99 / p99.9 (Rec.709 weights on the 8-bit display values), max channel, the share
of pixels with luma < 4 ("black", crushed) and with any channel >= 254 ("clip"), and the mean colour
in hex. Target for key frames (BIBLE §3): p1 <= ~15 (black point near #0D0D10) and p99 >= ~215; in frames whose
highlights are small (a flame, a blade, a lit cap: under 1 % of the frame) p99.9 >= ~215 shows the highlight.

Works with the system Python (pure-Python PNG decoder, ~1 s per 768x322 still) and uses numpy when it
is importable (Blender's bundled python: much faster).
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import zlib

try:
    import numpy as np
except ImportError:      # system python on this machine has no numpy
    np = None


try:
    import OpenImageIO as _oiio      # Blender's bundled python: fast decode
except ImportError:
    _oiio = None


def read_png(path):
    """-> (w, h, channels, rows) with rows a list of bytes (8-bit samples). 16-bit is reduced to 8-bit."""
    if _oiio is not None and np is not None:
        inp = _oiio.ImageInput.open(path)
        if inp is not None:
            sp = inp.spec()
            ch = min(sp.nchannels, 4)
            px = np.asarray(inp.read_image(0, 0, 0, ch, "uint8")).reshape(sp.height, sp.width, ch)
            inp.close()
            return sp.width, sp.height, ch, [px[y].tobytes() for y in range(sp.height)]
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path}: not a PNG")
    pos, idat = 8, []
    w = h = depth = ctype = None
    while pos < len(data):
        n, = struct.unpack(">I", data[pos:pos + 4])
        kind = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + n]
        pos += 12 + n
        if kind == b"IHDR":
            w, h, depth, ctype, _, _, interlace = struct.unpack(">IIBBBBB", body)
            if interlace:
                raise ValueError("interlaced PNG not supported")
        elif kind == b"IDAT":
            idat.append(body)
        elif kind == b"IEND":
            break
    ch = {0: 1, 2: 3, 4: 2, 6: 4}[ctype]
    bpp = ch * depth // 8
    stride = w * bpp
    raw = zlib.decompress(b"".join(idat))
    rows = []
    prev = bytearray(stride)
    for y in range(h):
        ft = raw[y * (stride + 1)]
        line = bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        if ft == 1:
            for i in range(bpp, stride):
                line[i] = (line[i] + line[i - bpp]) & 255
        elif ft == 2:
            line = bytearray((a + b) & 255 for a, b in zip(line, prev))
        elif ft == 3:
            for i in range(stride):
                left = line[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + ((left + prev[i]) >> 1)) & 255
        elif ft == 4:
            for i in range(stride):
                a = line[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[i] = (line[i] + pr) & 255
        rows.append(bytes(line))
        prev = line
    if depth == 16:
        rows = [r[0::2] for r in rows]
    return w, h, ch, rows


def _box(spec, w, h):
    if not spec:
        return 0, 0, w, h
    v = [float(x) for x in spec.split(",")]
    if all(0.0 <= x <= 1.0 for x in v):
        v = [v[0] * w, v[1] * h, v[2] * w, v[3] * h]
    x0, y0, x1, y1 = (int(round(x)) for x in v)
    return max(0, x0), max(0, y0), min(w, max(x1, x0 + 1)), min(h, max(y1, y0 + 1))


def stats(path, box=""):
    w, h, ch, rows = read_png(path)
    x0, y0, x1, y1 = _box(box, w, h)
    if np is not None:
        a = np.frombuffer(b"".join(rows), np.uint8).reshape(h, w, ch)[y0:y1, x0:x1, :3].astype(np.float32)
        if ch < 3:
            a = np.repeat(a[..., :1], 3, -1)
        lum = a[..., 0] * 0.2126 + a[..., 1] * 0.7152 + a[..., 2] * 0.0722
        p = np.percentile(lum, [1, 5, 50, 99, 99.9])
        mx = float(a.max())
        black = float((lum < 4).mean())
        clip = float((a.max(-1) >= 254).mean())
        mean = a.reshape(-1, 3).mean(0)
    else:
        lum, mx, nclip, sums, cnt = [], 0, 0, [0.0, 0.0, 0.0], 0
        for y in range(y0, y1):
            r = rows[y]
            for x in range(x0, x1):
                i = x * ch
                if ch >= 3:
                    R, G, B = r[i], r[i + 1], r[i + 2]
                else:
                    R = G = B = r[i]
                lum.append(R * 0.2126 + G * 0.7152 + B * 0.0722)
                m = max(R, G, B)
                mx = max(mx, m)
                nclip += m >= 254
                sums[0] += R
                sums[1] += G
                sums[2] += B
                cnt += 1
        lum.sort()
        n = len(lum)
        p = [lum[min(n - 1, int(q / 100.0 * (n - 1) + 0.5))] for q in (1, 5, 50, 99, 99.9)]
        black = sum(1 for v in lum if v < 4) / n
        clip = nclip / n
        mean = [s / cnt for s in sums]
    hexc = "#" + "".join(f"{int(round(c)):02X}" for c in mean)
    return dict(file=os.path.basename(path), box=[x0, y0, x1, y1], p1=round(float(p[0]), 1),
                p5=round(float(p[1]), 1), p50=round(float(p[2]), 1), p99=round(float(p[3]), 1), p999=round(float(p[4]), 1),
                max=int(mx), black=round(black, 4), clip=round(clip, 4), mean=hexc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--box", default="", help="x0,y0,x1,y1 (fractions 0..1 or pixels)")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    out = []
    print(f"{'file':34s} {'p1':>6s} {'p5':>6s} {'p50':>6s} {'p99':>6s} {'p99.9':>6s} {'max':>4s} {'black%':>7s} {'clip%':>6s}  mean")
    for p in a.images:
        s = stats(p, a.box)
        out.append(s)
        flag = ""
        if not a.box:
            flag = ("" if s["p1"] <= 15 else "  p1>15") + ("" if s["p99"] >= 215 else "  p99<215")
        print(f"{s['file']:34s} {s['p1']:6.1f} {s['p5']:6.1f} {s['p50']:6.1f} {s['p99']:6.1f} {s['p999']:6.1f} {s['max']:4d} "
              f"{100 * s['black']:7.2f} {100 * s['clip']:6.2f}  {s['mean']}{flag}", flush=True)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
