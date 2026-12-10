"""Coarse, blind alignment on low-resolution copies of both volumes.

1. 2D search: one mid-height slice of the moving volume (resampled to the fixed grid) is matched by FFT
   cross-correlation against every slice of the fixed volume, over in-plane rotations and an x-flip.
2. 3D: the best candidates (with both z directions and both sign conventions) are scored by 3D NCC and the
   best one is optimised with Powell over a 7-parameter similarity (optionally +3 axis scales).
No stored matrix and no stage metadata are used.
"""
from __future__ import annotations

import time

import numpy as np
from scipy import ndimage as ndi, optimize

from .transform import similarity, apply


def _prep(a):
    a = ndi.gaussian_filter(a.astype(np.float32), 1.0)
    m = a > 0
    if m.sum() < 10:
        return np.zeros_like(a)
    a = a - a[m].mean(); a[~m] = 0
    return a / (a.std() + 1e-6)


def _pad(a, N):
    o = np.zeros((N, N), np.float32); h, w = a.shape
    h2, w2 = min(h, N), min(w, N)
    ys, xs = (h - h2) // 2, (w - w2) // 2
    o[(N - h2) // 2:(N - h2) // 2 + h2, (N - w2) // 2:(N - w2) // 2 + w2] = a[ys:ys + h2, xs:xs + w2]
    return o


def main_component(v, thr=None):
    """Keep only the largest connected component of above-threshold voxels (drops unmasked junk such as
    mounting hardware or saturated blocks that some exports contain). Returns the masked uint8 copy."""
    if not (v > 0).any():
        return v, 0.0
    t = thr if thr is not None else max(10, np.percentile(v[v > 0], 20))
    m = ndi.binary_opening(v > t, iterations=1)
    lab, n = ndi.label(m)
    if n <= 1:
        return v, 0.0
    sizes = ndi.sum(np.ones_like(lab, dtype=np.float32), lab, range(1, n + 1))
    keep = lab == (1 + int(np.argmax(sizes)))
    keep = ndi.binary_dilation(keep, iterations=2)
    dropped = 1 - sizes.max() / sizes.sum()
    return np.where(keep, v, 0).astype(v.dtype), float(dropped)


def tissue_z_range(v, thr=None):
    prof = (v > (thr if thr is not None else max(10, np.percentile(v[v > 0], 20) if (v > 0).any() else 10))).mean((1, 2))
    z = np.flatnonzero(prof > 0.02 * prof.max())
    return (int(z[0]), int(z[-1])) if len(z) else (0, v.shape[0] - 1)


def search2d(Fv, Mv_on_fgrid, theta_step=3.0, zm_frac=0.5, log=print):
    """Fv: fixed low-res (Z,Y,X); Mv_on_fgrid: moving low-res resampled to the same voxel size.
    One moving slice (at zm_frac of its tissue height) is matched against every fixed slice.
    Returns candidate list sorted by score: dict(score, zf, theta, flip, shift(dy,dx), zm)."""
    zlo, zhi = tissue_z_range(Mv_on_fgrid)
    zm = int(round(zlo + zm_frac * (zhi - zlo)))
    T = _prep(Mv_on_fgrid[zm])
    N = int(2 ** np.ceil(np.log2(max(Fv.shape[1:]) * 1.25 + max(T.shape) * 0.0)))
    N = max(N, int(2 ** np.ceil(np.log2(max(T.shape) * 1.1))))
    thetas = np.arange(0, 360, theta_step)
    tmpl = []
    for flip in (0, 1):
        Tf = T[:, ::-1] if flip else T
        for th in thetas:
            tmpl.append((flip, th, np.fft.rfft2(_pad(ndi.rotate(Tf, th, reshape=False, order=1), N))))
    FT = np.stack([t[2] for t in tmpl]).astype(np.complex64)
    t0 = time.time()
    zlo_f, zhi_f = tissue_z_range(Fv)
    done = {}

    def score_slice(z):
        if z in done or z < zlo_f or z > zhi_f:
            return
        Fz = np.conj(np.fft.rfft2(_pad(_prep(Fv[z]), N))).astype(np.complex64)
        c = np.fft.irfft2(FT * Fz[None], s=(N, N)).reshape(len(tmpl), -1)
        k = c.argmax(1)
        sc = c[np.arange(len(tmpl)), k] / (N * N)
        j = int(np.argmax(sc))
        dy, dx = np.unravel_index(k[j], (N, N))
        dy = dy - N if dy > N // 2 else dy; dx = dx - N if dx > N // 2 else dx
        done[z] = dict(score=float(sc[j]), zf=z, flip=tmpl[j][0], theta=float(tmpl[j][1]), shift=(int(dy), int(dx)), zm=zm, N=N)
    for z in range(zlo_f, zhi_f + 1, 4):              # coarse pass every 4th slice ...
        score_slice(z)
    for r in sorted(done.values(), key=lambda r: -r["score"])[:6]:   # ... then every slice around the best hits
        for z in range(r["zf"] - 4, r["zf"] + 5):
            score_slice(z)
    best = sorted(done.values(), key=lambda r: -r["score"])
    log(f"  2D search (moving slice {zm}, {zm_frac:.0%} of height): {len(done)} fixed slices x {len(tmpl)} templates in {time.time() - t0:.0f} s; "
        f"top: score {best[0]['score']:.3f} zf {best[0]['zf']} theta {best[0]['theta']} flip {best[0]['flip']} shift {best[0]['shift']}")
    return best


class NCC3D:
    """3D NCC between moving low-res voxels (sampled points) and the fixed low-res volume."""

    def __init__(self, Fv, f_fac, f_off, Mv, m_fac, m_off, n_pts=150000, seed=0):
        self.F = ndi.gaussian_filter(Fv, 0.7)          # stays uint8
        self.f_fac, self.f_off = f_fac, np.asarray(f_off, float)
        Ms = ndi.gaussian_filter(Mv, 0.7)
        thr = max(10, np.percentile(Ms[Ms > 0], 30)) if (Ms > 0).any() else 10
        idx = np.argwhere(Ms > thr)
        rng = np.random.default_rng(seed)
        idx = idx[rng.choice(len(idx), min(n_pts, len(idx)), replace=False)]
        self.vals = Ms[tuple(idx.T)].astype(np.float32)
        self.p_m = idx * m_fac + np.asarray(m_off, float)        # moving level-0 zyx

    def __call__(self, A):
        q = (apply(A, self.p_m) - self.f_off) / self.f_fac
        s = ndi.map_coordinates(self.F, q.T, order=1, cval=0.0, output=np.float32)
        m = s > 0
        if m.sum() < 500:
            return 0.0, float(m.mean())
        a = self.vals[m] - self.vals[m].mean(); b = s[m] - s[m].mean()
        return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9)), float(m.mean())


def init_candidates(c, Fshape_lr, f_vox_um, f_fac, f_off, m_px_um, f_px_um, m_lr_vox_um, Mshape_lr_on_f, m_fac_on_f, m_off):
    """Turn one 2D-search hit into similarity matrices (moving L0 zyx -> fixed L0 zyx) for all sign conventions."""
    s0 = m_px_um / f_px_um
    N = c["N"]
    # centres in level-0 coordinates
    cy_f = (Fshape_lr[1] / 2.0 - 0.5) * f_fac + f_off[1]; cx_f = (Fshape_lr[2] / 2.0 - 0.5) * f_fac + f_off[2]
    cy_m = (Mshape_lr_on_f[1] / 2.0 - 0.5) * m_fac_on_f + m_off[1]; cx_m = (Mshape_lr_on_f[2] / 2.0 - 0.5) * m_fac_on_f + m_off[2]
    z_f = c["zf"] * f_fac + f_off[0]; z_m = c["zm"] * m_fac_on_f + m_off[0]
    out = []
    for zs in (1, -1):
        for ts in (1, -1):
            for ds in (1, -1):
                th = np.deg2rad(ts * c["theta"])
                Rp = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
                Fl = np.diag([1.0, -1.0]) if c["flip"] else np.eye(2)
                M = np.zeros((3, 3)); M[0, 0] = zs * s0; M[1:, 1:] = s0 * Rp @ Fl
                t_yx = np.array([cy_f, cx_f]) + ds * np.array(c["shift"]) * f_fac - M[1:, 1:] @ np.array([cy_m, cx_m])
                A = np.eye(4); A[:3, :3] = M
                A[:3, 3] = [z_f - zs * s0 * z_m, t_yx[0], t_yx[1]]
                out.append(dict(A=A, zsign=zs, tsign=ts, dsign=ds))
    return out


def orientation_grid(ncc: "NCC3D", Fv, f_fac, f_off, Mv, m_fac, m_off, s0, step=15):
    """Blind 3D orientation search: centroid-matched similarity at nominal scale for every z direction,
    x mirror and in-plane rotation. Catches scans taken upside down, which a single 2D slice cannot."""
    def centre(v, fac, off):
        thr = max(10, np.percentile(v[v > 0], 30)) if (v > 0).any() else 10
        return np.argwhere(v > thr).mean(0) * fac + np.asarray(off, float)
    cf, cm = centre(Fv, f_fac, f_off), centre(Mv, m_fac, m_off)
    out = []
    for zs in (1, -1):
        for fl in (1, -1):
            for th in range(0, 360, step):
                p = np.zeros(7); p[1] = th
                A = similarity(p, cm, cf, s0, np.diag([zs, 1.0, fl]))
                out.append(dict(A=A, ncc=ncc(A)[0], zsign=zs, tsign=th, dsign=fl, hit=dict(zf=None, theta=th, flip=int(fl < 0))))
    out.sort(key=lambda v: -v["ncc"])
    return out


def optimise(ncc: NCC3D, A0, c_m, model="similarity", rounds=1, log=print):
    """Staged Powell around A0: translation, then rotation, then all similarity parameters (+3 axis scales
    for model='scaled'). Staging keeps the scale from drifting before the pose is right."""
    M0 = A0[:3, :3]
    s0 = np.cbrt(abs(np.linalg.det(M0)))
    R0 = M0 / s0                                   # orthogonal (possibly improper)
    c_f = apply(A0, c_m)[0]
    n = 10 if model == "scaled" else 7

    def mat(p):
        Ad = similarity(p, np.zeros(3), np.zeros(3), 1.0)
        A = np.eye(4); A[:3, :3] = s0 * Ad[:3, :3] @ R0
        A[:3, 3] = c_f + np.asarray(p[4:7]) - A[:3, :3] @ c_m
        return A
    f = lambda p: -ncc(mat(p))[0]
    best = np.zeros(n)
    v0 = -f(best)
    stages = [[4, 5, 6], [1, 2, 3], list(range(n))]
    val = v0
    for _ in range(rounds):
        for idx in stages:
            def g(x, idx=idx):
                q = best.copy(); q[idx] = x; return f(q)
            r = optimize.minimize(g, best[idx], method="Powell", options=dict(xtol=1e-3, ftol=1e-6, maxfev=3000))
            best[idx] = r.x; val = -r.fun
    log(f"  3D Powell ({model}, staged): NCC {v0:.3f} -> {val:.3f}")
    return mat(best), float(val)


def solve(Fv, Mv, f_fac, f_off, m_fac, m_off, f_um, m_um, px_m_um, px_f_um, model="similarity", zm_fracs=(0.15, 0.5, 0.85), log=print):
    """Full blind coarse stage on two low-resolution arrays (no I/O; used by the pipeline and the tests).

    Fv, Mv: low-res uint8 copies; *_fac / *_off map low-res voxel index -> level-0 voxel (zyx);
    f_um / m_um: their voxel sizes; px_*_um: level-0 pixel sizes.
    Returns dict(A, ncc, ncc_obj, c_m, hits, grid_best, frac_inside, junk_dropped).
    """
    Fv, drop_f = main_component(Fv)
    Mv, drop_m = main_component(Mv)
    zoom = m_um / f_um
    Mg = ndi.zoom(Mv, zoom, order=1) if abs(zoom - 1) > 0.02 else Mv
    # templates at several heights: scans that only share one end (a scroll scanned in two parts) have no
    # common tissue at the moving mid-height
    hits = []
    for fr in zm_fracs:
        hits += search2d(Fv, Mg, zm_frac=fr, log=log)[:6]
    hits.sort(key=lambda h: -h["score"])
    del Mg
    ncc = NCC3D(Fv, f_fac, f_off, Mv, m_fac, m_off)
    c_m = np.median(ncc.p_m, 0)
    seen, cands = [], []
    for h in hits:
        if any(h["zm"] == s["zm"] and abs(h["zf"] - s["zf"]) < 4 and abs((h["theta"] - s["theta"] + 180) % 360 - 180) < 7 and h["flip"] == s["flip"] for s in seen):
            continue
        seen.append(h)
        for v in init_candidates(h, Fv.shape, f_um, f_fac, f_off, px_m_um, px_f_um, m_um, Mv.shape, m_fac / zoom, m_off):
            v["ncc"] = ncc(v["A"])[0]; v["hit"] = h; cands.append(v)
        if len(seen) >= 6:
            break
    grid = orientation_grid(ncc, Fv, f_fac, f_off, Mv, m_fac, m_off, px_m_um / px_f_um)
    log(f"  3D orientation grid: best NCC {grid[0]['ncc']:.3f} (z sign {grid[0]['zsign']}, mirror {grid[0]['dsign']}, rot {grid[0]['tsign']})")
    cands += grid[:3]
    cands.sort(key=lambda v: -v["ncc"])
    best = None
    for v in cands[:4]:
        A1, n1 = optimise(ncc, v["A"], c_m, model="similarity", log=log)
        if best is None or n1 > best[1]:
            best = (A1, n1)
    A, val = best
    if model == "scaled":
        A, val = optimise(ncc, A, c_m, model="scaled", log=log)
    q = apply(A, ncc.p_m)
    inF = np.all((q >= 0) & (q < np.array(Fv.shape) * f_fac), axis=1)
    return dict(A=A, ncc=float(val), ncc_obj=ncc, c_m=c_m, hits=hits, grid_best=grid[0], frac_inside=float(inF.mean()),
                junk_dropped=[drop_f, drop_m], Fv=Fv, Mv=Mv)


def overlap_ok(res, min_inside=0.05, min_ncc=0.3):
    """The fail-clean rule: refuse to go on (and never write a transform) without convincing low-res overlap."""
    return res["frac_inside"] >= min_inside and res["ncc"] >= min_ncc
