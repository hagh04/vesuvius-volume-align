"""Fine refinement on full-resolution crop pairs ("sites").

For each site: a cube of the fixed volume at level 0 and the matching cube of the moving volume at the level
whose voxel size is closest to the fixed level-0 voxel. The moving cube is resampled through the current
transform, a 3D phase correlation finds the integer residual shift, Powell refines it to sub-voxel precision
(NCC), and a half-cube split gives a precision estimate. Site correspondences are then fitted with a
similarity (Umeyama) or a 12-parameter affine, with leave-one-out errors.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi, optimize

from .transform import apply, umeyama, affine_fit


def _ncc(a, b):
    m = (a > 0) & (b > 0)
    if m.sum() < 200:
        return 0.0
    a, b = a[m] - a[m].mean(), b[m] - b[m].mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))


def pick_sites(ncc_lowres, A, n_sites=10, seed=1):
    """Spread sites over the overlap: n_sites/2 heights x 2 radii, inside tissue that maps inside the fixed volume."""
    p = ncc_lowres.p_m
    q = (apply(A, p) - ncc_lowres.f_off) / ncc_lowres.f_fac
    ok = np.all((q > 8) & (q < np.array(ncc_lowres.F.shape) - 8), axis=1)
    p = p[ok]
    if len(p) < n_sites:
        raise RuntimeError("too little overlap to place fine sites")
    nh = max(2, n_sites // 2)
    zq = np.quantile(p[:, 0], np.linspace(0.1, 0.9, nh))
    c = np.median(p, 0)
    r = np.hypot(p[:, 1] - c[1], p[:, 2] - c[2]); rmax = np.percentile(r, 95)
    sites = []
    k = 0
    for zi, z in enumerate(zq):
        for rf in (0.35, 0.7):
            ang = np.deg2rad(40 + 137 * k)
            tgt = np.array([z, c[1] + rf * rmax * np.sin(ang), c[2] + rf * rmax * np.cos(ang)])
            i = int(np.argmin(np.linalg.norm((p - tgt) * np.array([1.0, 1, 1]), axis=1)))
            sites.append(p[i].copy()); k += 1
    return np.array(sites[:n_sites])


def refine_site(Fvol, Mvol, A, c_m, half_f=96, min_vox_um=7.5, log=print):
    """Returns dict with residual d (fixed L0 vox), NCC before/after, half-split precision.
    Works on the fixed level whose voxel is ~>= min_vox_um (L0 for 7.9-9.4 um scans, L1/L2 for 2.4 um scans)
    and the moving level closest to it."""
    lf = 0
    while lf + 1 < len(Fvol.levels) and Fvol.px_um * Fvol.levels[lf].factor < min_vox_um * 0.99:
        lf += 1
    Lf = Fvol.levels[lf]
    f_um = Fvol.px_um * Lf.factor
    lm = Mvol.level_for(f_um * 1.2)
    Lm = Mvol.levels[lm]
    c_f = apply(A, c_m)[0]
    lo_f = np.round(Lf.from_l0(c_f)).astype(int) - half_f            # fixed-level voxel coords
    Fc = Lf.box(lo_f, lo_f + 2 * half_f).astype(np.float32)
    if (Fc > 0).mean() < 0.2:
        return None
    # moving box (level lm) covering the fixed cube through A^-1, plus margin
    Ainv = np.linalg.inv(A)
    corners = np.array([[z, y, x] for z in (0, 2 * half_f) for y in (0, 2 * half_f) for x in (0, 2 * half_f)]) + lo_f
    cm = Lm.from_l0(apply(Ainv, Lf.to_l0(corners)))
    mlo = np.floor(cm.min(0)).astype(int) - 6; mhi = np.ceil(cm.max(0)).astype(int) + 6
    Mc = Lm.box(mlo, mhi).astype(np.float32)
    Lf.cache.clear(); Lm.cache.clear()
    Fc = ndi.gaussian_filter(Fc, 0.6); Mc = ndi.gaussian_filter(Mc, 0.6 * max(1.0, f_um / (Mvol.px_um * Lm.factor)))
    # resample moving cube onto the fixed cube grid through A
    R = np.zeros_like(Fc)
    yy, xx = np.meshgrid(np.arange(2 * half_f), np.arange(2 * half_f), indexing="ij")
    for z in range(2 * half_f):                       # slice by slice: RAM-light
        g = np.stack([np.full(yy.size, z), yy.ravel(), xx.ravel()], 1) + lo_f
        src = Lm.from_l0(apply(Ainv, Lf.to_l0(g))) - mlo
        R[z] = ndi.map_coordinates(Mc, src.T, order=1, cval=0.0, output=np.float32).reshape(yy.shape)
    n0 = _ncc(Fc, R)
    # integer shift by phase correlation (windowed, zero-mean)
    w = np.hanning(2 * half_f).astype(np.float32)
    W = w[:, None, None] * w[None, :, None] * w[None, None, :]
    a = (Fc - Fc[Fc > 0].mean()) * (Fc > 0) * W; b = (R - (R[R > 0].mean() if (R > 0).any() else 0)) * (R > 0) * W
    X = np.fft.rfftn(a) * np.conj(np.fft.rfftn(b))
    X /= np.abs(X) + 1e-6
    cc = np.fft.irfftn(X, s=a.shape, axes=tuple(range(a.ndim)))
    k = np.array(np.unravel_index(int(np.argmax(cc)), cc.shape))
    k = np.where(k > half_f, k - 2 * half_f, k).astype(float)       # fixed(x) ~ R(x - k)  -> d = +k
    del X, cc, a, b, W
    # sub-voxel Powell on point samples of the moving cube interior (moving level coords)
    inner = np.stack(np.meshgrid(*[np.arange(8, s - 8, 2) for s in Mc.shape], indexing="ij"), -1).reshape(-1, 3)
    vals = Mc[tuple(inner.T)]
    keep = vals > 0
    inner, vals = inner[keep], vals[keep]
    p_l0 = Lm.to_l0(inner + mlo)
    base = Lf.from_l0(apply(A, p_l0)) - lo_f

    def score(d, sel=slice(None)):
        s = ndi.map_coordinates(Fc, (base[sel] + d).T, order=1, cval=0.0, output=np.float32)
        return _ncc(vals[sel], s)

    def refine(sel=slice(None), start=None):
        best = None
        for s0 in ([start] if start is not None else []) + [np.zeros(3)]:
            r = optimize.minimize(lambda d: -score(d, sel), s0, method="Powell", options=dict(xtol=0.02, ftol=1e-6, maxfev=600))
            if best is None or r.fun < best.fun:
                best = r
        return best.x, -best.fun
    d, n1 = refine(start=k)
    zmid = np.median(base[:, 0])
    halves = [refine(base[:, 0] < zmid, d)[0], refine(base[:, 0] >= zmid, d)[0]]
    if np.linalg.norm(d - k) > 3 and score(k) > n1 - 0.01:          # Powell wandered: keep the FFT peak
        d = k
    return dict(c_m=c_m.tolist(), c_f=(c_f + d * Lf.factor).tolist(), d_vox_l0=(d * Lf.factor).tolist(),
                d_um=float(np.linalg.norm(d) * f_um), fft_shift_l0=(k * Lf.factor).tolist(), ncc_before=n0, ncc_after=n1,
                half_diff_um=float(np.linalg.norm(halves[0] - halves[1]) * f_um), fixed_level=lf, moving_level=lm, cube_um=2 * half_f * f_um)


def fit_sites(sites, reflect=False, model="similarity", px_f_um=1.0):
    src = np.array([s["c_m"] for s in sites]); dst = np.array([s["c_f"] for s in sites])
    fit = (lambda a, b: affine_fit(a, b)) if model == "affine" else (lambda a, b: umeyama(a, b, reflect))
    A = fit(src, dst)
    res = np.linalg.norm(apply(A, src) - dst, axis=1) * px_f_um
    loo = []
    for i in range(len(src)):
        k = [j for j in range(len(src)) if j != i]
        Ai = fit(src[k], dst[k])
        loo.append(float(np.linalg.norm(apply(Ai, src[i:i + 1])[0] - dst[i]) * px_f_um))
    return A, dict(fit_rms_um=float(np.sqrt((res ** 2).mean())), fit_res_um=res.tolist(),
                   loo_rms_um=float(np.sqrt((np.array(loo) ** 2).mean())), loo_um=loo, loo_max_um=float(max(loo)))
