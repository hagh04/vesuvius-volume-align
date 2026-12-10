"""Before/after checkerboard figure for an alignment."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from .transform import apply


def _u8(a, m=None):
    a = np.asarray(a, np.float32)
    v = a[(a > 0) if m is None else m]
    if v.size < 10:
        return np.zeros(a.shape, np.uint8)
    lo, hi = np.percentile(v, [1, 99])
    return np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)


def resample_plane(Fvol, Mvol, A, z_f_l0, view_um=40.0, size=900, centre_yx=None, half_extent_l0=None):
    """Fixed axial plane z = z_f_l0 (level-0 vox) and the moving volume sampled on the same plane through A."""
    lf = Fvol.level_for(view_um); Lf = Fvol.levels[lf]
    lm = Mvol.level_for(view_um); Lm = Mvol.levels[lm]
    H, W = Fvol.shape[1], Fvol.shape[2]
    cy, cx = centre_yx if centre_yx is not None else (H / 2, W / 2)
    he = half_extent_l0 if half_extent_l0 is not None else max(H, W) / 2
    ys = np.linspace(cy - he, cy + he, size); xs = np.linspace(cx - he, cx + he, size)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    pts = np.stack([np.full(yy.size, z_f_l0), yy.ravel(), xx.ravel()], 1)
    f = Lf.sample(Lf.from_l0(pts)).reshape(size, size)
    m = Lm.sample(Lm.from_l0(apply(np.linalg.inv(A), pts))).reshape(size, size)
    Lf.cache.clear(); Lm.cache.clear()
    return f, m, (he * 2 / size) * Fvol.px_um


def checker(f, m, n=8):
    h, w = f.shape
    yy, xx = np.meshgrid(np.arange(h) * n // h, np.arange(w) * n // w, indexing="ij")
    sel = (yy + xx) % 2 == 0
    fu, mu = _u8(f), _u8(m)
    return np.where(sel, fu, mu)


def figure(panels, titles, px_um, out_png, header=""):
    ims = []
    pxs = px_um if isinstance(px_um, (list, tuple)) else [px_um] * len(panels)
    for p, t, px_um in zip(panels, titles, pxs):
        im = Image.fromarray(p).convert("RGB")
        c = Image.new("RGB", (im.width, im.height + 46), (255, 255, 255)); c.paste(im, (0, 26))
        d = ImageDraw.Draw(c); d.text((4, 6), t, fill=(0, 0, 0))
        mm = 10.0 if 10000 / px_um < im.width - 60 else (2.0 if 2000 / px_um < im.width - 60 else 1.0)
        bar = int(round(mm * 1000 / px_um))
        d.rectangle([10, im.height + 32, 10 + bar, im.height + 38], fill=(0, 0, 0))
        d.text((16 + bar, im.height + 29), f"{mm:g} mm", fill=(0, 0, 0))
        ims.append(c)
    W = sum(i.width for i in ims) + 10 * (len(ims) - 1); H = max(i.height for i in ims) + 24
    can = Image.new("RGB", (W, H), (255, 255, 255)); x = 0
    ImageDraw.Draw(can).text((4, 4), header, fill=(0, 0, 0))
    for i in ims:
        can.paste(i, (x, 24)); x += i.width + 10
    can.save(out_png)
    return out_png
