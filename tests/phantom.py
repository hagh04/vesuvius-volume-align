"""Synthetic 'scroll' phantoms for tests: a tapered, wound papyrus spiral with an off-axis lump (no symmetry)."""
import numpy as np
from scipy import ndimage as ndi


def scroll(shape=(72, 72, 72), turns=3.5, seed=0):
    rng = np.random.default_rng(seed)
    Z, Y, X = np.mgrid[0:shape[0], 0:shape[1], 0:shape[2]].astype(np.float32)
    cz, cy, cx = (np.array(shape) - 1) / 2
    y, x = Y - cy - 3, X - cx + 2
    r = np.hypot(y, x); th = np.arctan2(y, x)
    taper = 1.0 + 0.35 * (Z - cz) / shape[0]               # radius changes with height -> z is not symmetric
    pitch = 4.2 * taper
    d = (r / pitch - th / (2 * np.pi)) % 1.0                # distance to the spiral sheet, in turns
    sheet = np.exp(-((np.minimum(d, 1 - d) * pitch) ** 2) / 1.2)
    sheet *= (r < pitch * turns) & (np.abs(Z - cz) < 0.42 * shape[0])
    lump = np.exp(-(((Z - cz - 12) ** 2) + (y - 9) ** 2 + (x + 6) ** 2) / 18.0)     # off-axis feature
    v = 170 * sheet + 120 * lump + 6 * ndi.gaussian_filter(rng.standard_normal(shape).astype(np.float32), 1.5)
    return np.clip(v, 0, 255).astype(np.uint8)


def warp(F, A_m2f, shape_m):
    """Moving volume such that moving voxel p shows fixed voxel A_m2f(p) (zyx)."""
    P = np.mgrid[0:shape_m[0], 0:shape_m[1], 0:shape_m[2]].reshape(3, -1).T.astype(np.float64)
    q = P @ A_m2f[:3, :3].T + A_m2f[:3, 3]
    return ndi.map_coordinates(F.astype(np.float32), q.T, order=1, cval=0).reshape(shape_m).astype(np.uint8)
