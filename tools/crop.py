"""tools/crop.py — crop (and enlarge) a region of a still for close inspection (Blender's python: OpenImageIO).

  "C:/Program Files/Blender Foundation/Blender 5.3/5.3/python/bin/python.exe" tools/crop.py in.png out.png x0,y0,x1,y1 [--zoom 3]
Box in fractions (0..1) or pixels. Nearest-neighbour enlargement.
"""
import argparse

import numpy as np
import OpenImageIO as oiio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("box")
    ap.add_argument("--zoom", type=int, default=3)
    a = ap.parse_args()
    inp = oiio.ImageInput.open(a.src)
    sp = inp.spec()
    px = np.asarray(inp.read_image(0, 0, 0, 3, "uint8")).reshape(sp.height, sp.width, 3)
    inp.close()
    v = [float(x) for x in a.box.split(",")]
    if all(0 <= x <= 1 for x in v):
        v = [v[0] * sp.width, v[1] * sp.height, v[2] * sp.width, v[3] * sp.height]
    x0, y0, x1, y1 = (int(round(x)) for x in v)
    c = px[y0:y1, x0:x1]
    c = np.repeat(np.repeat(c, a.zoom, 0), a.zoom, 1)
    out = oiio.ImageOutput.create(a.dst)
    out.open(a.dst, oiio.ImageSpec(c.shape[1], c.shape[0], 3, "uint8"))
    out.write_image(np.ascontiguousarray(c))
    out.close()


if __name__ == "__main__":
    main()
