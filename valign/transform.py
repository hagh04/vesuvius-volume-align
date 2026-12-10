"""Transforms. Internally: 4x4 homogeneous matrices acting on zyx level-0 voxel coordinates.
Officially (Vesuvius `volume_transforms`): 3x4 matrices acting on xyz level-0 voxel coordinates, from -> to."""
from __future__ import annotations

import datetime as _dt

import numpy as np
from scipy.spatial.transform import Rotation as Rot

P = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], float)     # zyx <-> xyz permutation (its own inverse)


def apply(A, p):
    p = np.atleast_2d(np.asarray(p, np.float64))
    return p @ A[:3, :3].T + A[:3, 3]


def zyx_to_official(A):
    """4x4 zyx -> 3x4 xyz (list of lists)."""
    M = P @ A[:3, :3] @ P
    t = P @ A[:3, 3]
    return np.hstack([M, t[:, None]]).tolist()


def official_to_zyx(M34):
    M = np.asarray(M34, np.float64)
    A = np.eye(4); A[:3, :3] = P @ M[:, :3] @ P; A[:3, 3] = P @ M[:, 3]
    return A


def similarity(params, c_m, c_f, s0, D=np.eye(3)):
    """params = [log-scale, rz, ry, rx (deg), tz, ty, tx (fixed L0 vox)] (+ optional 3 log axis scales).
    p_f = s0*e^ls * R * S_axis * D (p_m - c_m) + c_f + t"""
    ls, rz, ry, rx, tz, ty, tx = params[:7]
    R = Rot.from_euler("zyx", [rz, ry, rx], degrees=True).as_matrix()
    Sx = np.diag(np.exp(params[7:10])) if len(params) >= 10 else np.eye(3)
    M = s0 * np.exp(ls) * R @ Sx @ D
    A = np.eye(4); A[:3, :3] = M; A[:3, 3] = np.asarray(c_f) + np.array([tz, ty, tx]) - M @ np.asarray(c_m)
    return A


def umeyama(src, dst, reflect=False):
    """Least-squares similarity dst ~ s R src + t. reflect=True fits an improper (det<0) R."""
    src = np.asarray(src, float); dst = np.asarray(dst, float)
    ms, md = src.mean(0), dst.mean(0); S, Dd = src - ms, dst - md
    U, s, Vt = np.linalg.svd(Dd.T @ S / len(src))
    want = -1.0 if reflect else 1.0
    E = np.eye(3); E[2, 2] = want * np.sign(np.linalg.det(U) * np.linalg.det(Vt))
    R = U @ E @ Vt
    sc = (s * np.diag(E)).sum() / (S ** 2).sum() * len(src)
    A = np.eye(4); A[:3, :3] = sc * R; A[:3, 3] = md - sc * R @ ms
    return A


def affine_fit(src, dst):
    X = np.hstack([np.asarray(src, float), np.ones((len(src), 1))])
    sol, *_ = np.linalg.lstsq(X, np.asarray(dst, float), rcond=None)
    A = np.eye(4); A[:3, :3] = sol[:3].T; A[:3, 3] = sol[3]
    return A


def decompose(A):
    M = A[:3, :3]
    det = np.linalg.det(M)
    s = np.cbrt(abs(det))
    U, sv, Vt = np.linalg.svd(M)
    return dict(scale=float(s), det_sign=int(np.sign(det)), axis_scales=sv.tolist(),
                anisotropy=float(sv.max() / sv.min()))


def compare(A_est, A_ref, pts_from, px_to_um):
    """Displacement between two from->to transforms at the given from-space points, in to-space um and voxels."""
    d = np.linalg.norm(apply(A_est, pts_from) - apply(A_ref, pts_from), axis=1)
    return dict(rms_vox=float(np.sqrt((d ** 2).mean())), max_vox=float(d.max()), median_vox=float(np.median(d)),
                rms_um=float(np.sqrt((d ** 2).mean()) * px_to_um), max_um=float(d.max() * px_to_um),
                median_um=float(np.median(d) * px_to_um))


def official_pair(from_vid, to_vid, A_from_to_zyx, revision=1, created=None):
    """The two `volume_transforms` elements (forward and inverse) exactly as the Vesuvius catalogue writes them:
    the forward one is the stored step, the inverse one derives from it with inverted=true and a '⁻¹' path."""
    created = created or _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()
    step = {"from_volume_id": from_vid, "to_volume_id": to_vid, "revision": revision}
    fwd = {"from_volume_id": from_vid,
           "transforms": [{"to_volume_id": to_vid, "revision": revision, "created": created,
                           "steps": [dict(step, inverted=False)], "matrix": zyx_to_official(A_from_to_zyx),
                           "derivation_path": f"{from_vid}-{to_vid}"}]}
    inv = {"from_volume_id": to_vid,
           "transforms": [{"to_volume_id": from_vid, "revision": revision, "created": created,
                           "steps": [dict(step, inverted=True)], "matrix": zyx_to_official(np.linalg.inv(A_from_to_zyx)),
                           "derivation_path": f"{from_vid}-{to_vid}\u207b\u00b9"}]}
    return [fwd, inv]
