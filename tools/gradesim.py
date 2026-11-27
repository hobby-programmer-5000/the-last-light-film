"""tools/gradesim.py — simulate render.py's per-shot CDL grade on an existing still (no re-render).

Run with Blender's bundled Python (it has numpy, PyOpenColorIO and OpenImageIO):
  "C:/Program Files/Blender Foundation/Blender 5.3/5.3/python/bin/python.exe" tools/gradesim.py \
      build/stills/t1_S03_f00384.png --ev -1 --old -0.04,1.2 --new -0.2,1.35 [--power 1.0] [--out sim.png]

The still is inverted through the same OCIO display chain Blender uses (scene linear -> look
"AgX - Medium High Contrast" -> view AgX -> sRGB display), the old grade (offset,slope[,power]) and the
view exposure `--ev` are undone, the new grade is applied, and the result is pushed forward again.
Prints luma p1 / p50 / p99 / max, black and clip shares (as tools/histo.py) for old and new.
8-bit stills: clipped pixels stay clipped and crushed blacks stay black (they carry no information).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import OpenImageIO as oiio
import PyOpenColorIO as OCIO

CONFIG = os.environ.get("OCIO_CONFIG_BLENDER",
                        r"C:\Program Files\Blender Foundation\Blender 5.3\5.3\datafiles\colormanagement\config.ocio")
LOOK = "AgX - Medium High Contrast"


def processor(look=LOOK, view="AgX", display="sRGB"):
    cfg = OCIO.Config.CreateFromFile(CONFIG)
    src = "Linear Rec.709"
    group = OCIO.GroupTransform()
    if look:
        out_cs = cfg.getLook(look).getProcessSpace()      # result space of a single look
        lt = OCIO.LookTransform()
        lt.setSrc(src)
        lt.setDst(out_cs)
        lt.setLooks(look)
        group.appendTransform(lt)
        src = out_cs
    dvt = OCIO.DisplayViewTransform()
    dvt.setSrc(src)
    dvt.setDisplay(display)
    dvt.setView(view)
    dvt.setLooksBypass(bool(look))
    group.appendTransform(dvt)
    return cfg.getProcessor(group).getDefaultCPUProcessor()


PROC = None


def fwd(lin):
    """(N,3) post-exposure scene linear -> display 0..1."""
    global PROC
    if PROC is None:
        PROC = processor()
    a = np.ascontiguousarray(lin, np.float32).copy()
    PROC.applyRGB(a)
    return a


def _neutral_table():
    lx = np.linspace(-14.0, 8.0, 4000)
    y = fwd(np.repeat(np.exp2(lx)[:, None], 3, 1))[:, 1]
    y = np.maximum.accumulate(y)
    return lx, y


def inverse(disp, iters=40):
    """display (N,3) -> post-exposure linear (N,3), by fixed-point iteration preconditioned with the
    neutral curve's inverse (AgX mixes channels a little)."""
    lx, ny = _neutral_table()

    def ginv(v):
        return np.interp(np.clip(v, ny[0] + 1e-6, ny[-1] - 1e-6), ny, lx)

    tgt = ginv(disp)
    x = tgt.copy()
    for _ in range(iters):
        y = fwd(np.exp2(x))
        x = x + 0.8 * (tgt - ginv(y))
        x = np.clip(x, -14.0, 8.0)
    return np.exp2(x)


def load(path):
    inp = oiio.ImageInput.open(path)
    if inp is None:
        raise SystemExit(f"cannot open {path}")
    spec = inp.spec()
    px = inp.read_image(0, 0, 0, 3, "float")
    inp.close()
    return np.asarray(px, np.float32).reshape(spec.height, spec.width, 3)


def save(path, img):
    h, w, _ = img.shape
    out = oiio.ImageOutput.create(path)
    out.open(path, oiio.ImageSpec(w, h, 3, "uint8"))
    out.write_image(np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8))
    out.close()


def stats(img):
    d = np.round(np.clip(img, 0, 1) * 255.0)
    lum = d[..., 0] * 0.2126 + d[..., 1] * 0.7152 + d[..., 2] * 0.0722
    p = np.percentile(lum, [1, 50, 99])
    return dict(p1=round(float(p[0]), 1), p50=round(float(p[1]), 1), p99=round(float(p[2]), 1),
                max=int(d.max()), black=round(float((lum < 4).mean()) * 100, 2),
                clip=round(float((d.max(-1) >= 254).mean()) * 100, 2))


def parse_grade(s, veil=None):
    """'o,s[,p]' with o a scalar or 'r/g/b'; 'veil:k,s[,p]' -> per-channel offset -k*s*veil (dehaze)."""
    use_veil = s.startswith("veil:")
    if use_veil:
        s = s[5:]
    parts = s.split(",")
    o = [float(x) for x in parts[0].split("/")]
    o = np.array(o * 3 if len(o) == 1 else o, np.float32)
    sl = np.array([float(x) for x in parts[1].split("/")] * (3 if "/" not in parts[1] else 1), np.float32)         if len(parts) > 1 else np.ones(3, np.float32)
    pw = float(parts[2]) if len(parts) > 2 else 1.0
    if use_veil:
        o = -o[0] * sl * veil
    return o, sl, pw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("png")
    ap.add_argument("--ev", type=float, default=0.0, help="view exposure of the still's frame")
    ap.add_argument("--old", default="0,1,1", help="grade already in the still: offset,slope[,power]")
    ap.add_argument("--new", action="append", default=[], help="offset,slope[,power] (repeatable)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    img = load(a.png)
    h, w, _ = img.shape
    flat = img.reshape(-1, 3)
    q = np.round(flat * 255).astype(np.int32)
    code = (q[:, 0] << 16) | (q[:, 1] << 8) | q[:, 2]
    uniq, inv_idx = np.unique(code, return_inverse=True)
    ud = np.stack([(uniq >> 16) & 255, (uniq >> 8) & 255, uniq & 255], 1).astype(np.float32) / 255.0
    lin_u = inverse(ud)
    o, s, p = parse_grade(a.old)
    k = 2.0 ** a.ev
    pre_u = (np.power(np.maximum(lin_u / k, 0.0), 1.0 / p) - o) / s
    pre_px = pre_u[inv_idx]
    lum = pre_px @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    dark = pre_px[lum <= np.percentile(lum, 2)]
    veil = dark.mean(0)
    print(f"  veil (mean of darkest 2%, pre-grade linear) = {np.round(veil, 4).tolist()}")
    re = fwd(k * np.power(np.maximum(pre_u * s + o, 0.0), p))
    err = np.abs(re - ud).max(1)
    print(f"{os.path.basename(a.png)}: {len(uniq)} colours, round-trip error p99 {np.percentile(err, 99) * 255:.2f}/255")
    print(f"  as rendered            {stats(img)}")
    for spec in a.new:
        o2, s2, p2 = parse_grade(spec, veil)
        out_u = fwd(k * np.power(np.maximum(pre_u * s2 + o2, 0.0), p2))
        out = out_u[inv_idx].reshape(h, w, 3)
        print(f"  grade {spec:22s} offset {np.round(o2, 3).tolist()} slope {np.round(s2, 3).tolist()} power {p2:.2f}"
              f"  {stats(out)} mean #{''.join(f'{int(round(c * 255)):02X}' for c in out.reshape(-1, 3).mean(0))}")
        if a.out:
            base, ext = os.path.splitext(a.out)
            tag = spec.replace(":", "").replace(",", "_").replace("/", "-")
            save(f"{base}_{tag}{ext or '.png'}" if len(a.new) > 1 else a.out, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
