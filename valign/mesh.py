"""tifxyz surface meshes: read, transform into another volume, measure what lands inside it, write, verify."""
from __future__ import annotations

import io
import json
import os

import numpy as np

from .transform import apply
from .zarrio import http_get


def load_tifxyz(url_or_path):
    import tifffile

    def rd(n):
        p = f"{str(url_or_path).rstrip('/')}/{n}"
        if p.startswith("http"):
            b = http_get(p)
            if b is None:
                raise FileNotFoundError(p)
            return b
        return open(p, "rb").read()
    X, Y, Z = (tifffile.imread(io.BytesIO(rd(f"{c}.tif"))).astype(np.float64) for c in "xyz")
    return X, Y, Z, json.loads(rd("meta.json"))


def valid(X, Y, Z):
    return (X > 0) & (Y > 0) & (Z > 0) & np.isfinite(X) & np.isfinite(Y) & np.isfinite(Z)


def transform(X, Y, Z, A_zyx):
    v = valid(X, Y, Z)
    P = np.stack([Z, Y, X], -1).reshape(-1, 3)
    Q = apply(A_zyx, P).reshape(X.shape + (3,))
    Zo, Yo, Xo = (np.where(v, Q[..., i], -1.0) for i in range(3))
    return Xo, Yo, Zo


def cell_areas_um2(X, Y, Z, px_um):
    """Area of each grid cell (two triangles), NaN where any corner is invalid."""
    v = valid(X, Y, Z)
    P = np.stack([X, Y, Z], -1) * px_um
    a, b, c, d = P[:-1, :-1], P[:-1, 1:], P[1:, :-1], P[1:, 1:]
    t1 = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=-1)
    t2 = 0.5 * np.linalg.norm(np.cross(b - d, c - d), axis=-1)
    ok = v[:-1, :-1] & v[:-1, 1:] & v[1:, :-1] & v[1:, 1:]
    return np.where(ok, t1 + t2, np.nan)


def coverage(X, Y, Z, shape_zyx, px_um, mask_fn=None, margin=0):
    """cm^2 of the (already transformed) mesh inside the target volume bounds (and optional tissue mask)."""
    v = valid(X, Y, Z)
    inside = v & (Z >= margin) & (Y >= margin) & (X >= margin) & \
        (Z < shape_zyx[0] - margin) & (Y < shape_zyx[1] - margin) & (X < shape_zyx[2] - margin)
    if mask_fn is not None and inside.any():
        m = np.zeros_like(inside)
        idx = np.argwhere(inside)
        m[tuple(idx.T)] = mask_fn(np.stack([Z[inside], Y[inside], X[inside]], 1))
        inside = m
    ar = cell_areas_um2(X, Y, Z, px_um)
    cin = inside[:-1, :-1] & inside[:-1, 1:] & inside[1:, :-1] & inside[1:, 1:]
    tot = np.nansum(ar) / 1e8
    got = np.nansum(np.where(cin, ar, 0)) / 1e8
    rows = np.flatnonzero(inside.any(1)); cols = np.flatnonzero(inside.any(0))
    bbox = None
    if inside.any():
        P = np.stack([Z[inside], Y[inside], X[inside]], 1)
        bbox = [P.min(0)[::-1].tolist(), P.max(0)[::-1].tolist()]       # xyz like the catalogue
    return dict(total_cm2=float(tot), inside_cm2=float(got), overlap_ratio=float(got / tot) if tot else 0.0,
                node_rows=[int(rows[0]), int(rows[-1]) + 1] if len(rows) else None,
                node_cols=[int(cols[0]), int(cols[-1]) + 1] if len(cols) else None, bbox_transformed_xyz=bbox)


def write_tifxyz(out_dir, X, Y, Z, meta, extra=None):
    import tifffile
    os.makedirs(out_dir, exist_ok=True)
    for n, a in (("x", X), ("y", Y), ("z", Z)):
        tifffile.imwrite(os.path.join(out_dir, f"{n}.tif"), a.astype(np.float32))
    m = dict(meta); m.update(extra or {})
    if "bbox" in m and valid(X, Y, Z).any():
        v = valid(X, Y, Z)
        m["bbox"] = [[float(X[v].min()), float(Y[v].min()), float(Z[v].min())], [float(X[v].max()), float(Y[v].max()), float(Z[v].max())]]
    json.dump(m, open(os.path.join(out_dir, "meta.json"), "w"), indent=1)


def crop(X, Y, Z, rows, cols):
    return X[rows[0]:rows[1], cols[0]:cols[1]], Y[rows[0]:rows[1], cols[0]:cols[1]], Z[rows[0]:rows[1], cols[0]:cols[1]]


def render_check(src_vol, dst_vol, Xs, Ys, Zs, Xd, Yd, Zd, win_nodes=20, up=4, offsets=range(-3, 4), seed=0):
    """Verify a transferred mesh on one compact window (2*win_nodes nodes square, upsampled `up`x):
    sample the source volume on the source mesh and the target volume on the transferred mesh at the same
    surface points (small offsets along the target z) and report the best NCC. Both at ~source L0 voxel size."""
    v = valid(Xs, Ys, Zs) & valid(Xd, Yd, Zd)
    from scipy import ndimage as ndi
    good = ndi.binary_erosion(v, iterations=win_nodes)
    idx = np.argwhere(good if good.any() else v)
    if not len(idx):
        return dict(ncc=float("nan"), n=0)
    r, c = idx[len(idx) // 2]
    r0, r1 = max(0, r - win_nodes), min(v.shape[0] - 1, r + win_nodes); c0, c1 = max(0, c - win_nodes), min(v.shape[1] - 1, c + win_nodes)
    rr = np.linspace(r0, r1, (r1 - r0) * up + 1); cc = np.linspace(c0, c1, (c1 - c0) * up + 1)
    R, C = np.meshgrid(rr, cc, indexing="ij")
    def interp(A):
        return ndi.map_coordinates(A, [R.ravel(), C.ravel()], order=1)
    vm = ndi.map_coordinates(v.astype(np.float32), [R.ravel(), C.ravel()], order=1) > 0.999
    ps = np.stack([interp(Zs), interp(Ys), interp(Xs)], 1)[vm]
    pd = np.stack([interp(Zd), interp(Yd), interp(Xd)], 1)[vm]
    # compare at a common resolution: the coarser scan's voxel size (a 2.4 um rendering correlates poorly with a
    # 7.9 um one of the same, perfectly aligned surface, purely because of the sharpness difference)
    vox = max(src_vol.px_um, dst_vol.px_um) * 1.35
    Ls = src_vol.levels[src_vol.level_for(vox)]; Ld = dst_vol.levels[dst_vol.level_for(vox)]
    step = max(src_vol.px_um, dst_vol.px_um) / dst_vol.px_um          # z offsets in units of the coarser voxel
    a = Ls.sample(Ls.from_l0(ps))
    best = (-1.0, 0)
    for o in offsets:
        b = Ld.sample(Ld.from_l0(pd + np.array([o * step, 0, 0])))
        mm = (a > 0) & (b > 0)
        if mm.sum() < 100:
            continue
        x, y = a[mm] - a[mm].mean(), b[mm] - b[mm].mean()
        rcc = float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum() + 1e-9))
        if rcc > best[0]:
            best = (rcc, o)
    Ls.cache.clear(); Ld.cache.clear()
    return dict(ncc=best[0], best_z_offset_coarse_vox=best[1], compared_at_um=[src_vol.px_um * Ls.factor, dst_vol.px_um * Ld.factor], n=int(len(ps)), window_nodes=[[int(r0), int(r1)], [int(c0), int(c1)]])


def vc_render_commands(src_tifxyz, transferred_tifxyz, transform_json, volume_url, px_um, out_dir, n_slices=65):
    """Ready-to-paste VC3D commands (option names from villa volume-cartographer/apps/src/vc_render_tifxyz.cpp and
    its README example). (a) render the pre-transformed mesh we wrote; (b) render the ORIGINAL mesh with the
    transform applied on the fly via --affine (transform.json = {"transformation_matrix": 3x4 xyz rows})."""
    common = f'--scale 1 -g 0 --voxel-size {px_um} --voxel-unit micrometer --num-slices {n_slices}'
    return [f'vc_render_tifxyz -v "{volume_url}" -s "{transferred_tifxyz}" {common} --tif-output "{out_dir}/pretransformed/"',
            f'vc_render_tifxyz -v "{volume_url}" -s "{src_tifxyz}" --affine "{transform_json}" {common} --tif-output "{out_dir}/affine/"']
