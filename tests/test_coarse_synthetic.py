"""Blind coarse alignment on synthetic scroll phantoms: upside-down scans, mirrored scans, rotation, scale,
and clean refusal on unrelated inputs."""
import numpy as np
import pytest
from scipy import ndimage as ndi

from phantom import scroll, warp
from valign import coarse
from valign.transform import compare, similarity

quiet = lambda *a, **k: None


def run(F, A_true, s=1.0):
    shp = tuple(int(round(n / s)) for n in F.shape)
    M = warp(F, A_true, shp)
    r = coarse.solve(F, M, 1, np.zeros(3), 1, np.zeros(3), 1.0, 1.0, s, 1.0, log=quiet)
    pts = np.argwhere(M > 60)[::40].astype(float)
    return r, compare(r["A"], A_true, pts, 1.0)["rms_vox"]


@pytest.mark.parametrize("name,D,theta", [
    ("upside-down (z flip) + 37 deg", np.diag([-1.0, 1, 1]), 37),
    ("mirror (x flip) + 200 deg", np.diag([1.0, 1, -1]), 200),
    ("upside-down + mirror + 123 deg", np.diag([-1.0, 1, -1]), 123),
])
def test_recovers_flips_and_rotation(name, D, theta):
    F = scroll()
    c = (np.array(F.shape) - 1) / 2
    p = np.zeros(7); p[1] = theta; p[4:] = [1.5, -2.0, 1.0]
    r, err = run(F, similarity(p, c, c, 1.0, D))
    assert coarse.overlap_ok(r), name
    assert err < 1.0, f"{name}: {err:.2f} voxels"
    assert np.sign(np.linalg.det(r["A"][:3, :3])) == np.sign(np.linalg.det(D))


def test_recovers_scale_and_rotation():
    F = scroll(shape=(56, 56, 56))
    s = 0.5; c = (np.array(F.shape) - 1) / 2
    p = np.zeros(7); p[1] = 90
    r, err = run(F, similarity(p, c / s, c, s), s=s)
    assert coarse.overlap_ok(r) and err < 1.0


def test_refuses_unrelated_volume():
    F = scroll()
    noise = ndi.gaussian_filter(np.random.default_rng(3).integers(0, 255, F.shape).astype(np.float32), 3).astype(np.uint8)
    r = coarse.solve(F, noise, 1, np.zeros(3), 1, np.zeros(3), 1.0, 1.0, 1.0, 1.0, log=quiet)
    assert not coarse.overlap_ok(r), f"unrelated input accepted (NCC {r['ncc']:.3f})"


def test_main_component_drops_junk():
    F = scroll()
    J = F.copy(); J[2:8, 2:8, 2:8] = 255          # detached saturated block, like unmasked mounting hardware
    kept, dropped = coarse.main_component(J)
    assert kept[2:8, 2:8, 2:8].max() == 0 and dropped > 0


def test_two_part_scan_with_end_overlap():
    """A scroll scanned in two parts (Paris4 2023 case): the scans share only one end, so the moving
    mid-height slice has no counterpart; templates at several heights must still find the pose."""
    T = scroll(shape=(110, 64, 64))
    other = np.roll(scroll(shape=(110, 64, 64), turns=2.2, seed=7), (9, -11), axis=(1, 2))[:, ::-1]
    T[72:] = other[72:]                                  # beyond the overlap the moving scan shows tissue the fixed never saw
    T[:4] = 0; T[-4:] = 0
    F, M = T[:72].copy(), T[50:].copy()                  # overlap = fixed 50..71 = moving 0..21 (37% of moving)
    r = coarse.solve(F, M, 1, np.zeros(3), 1, np.zeros(3), 1.0, 1.0, 1.0, 1.0, log=quiet)
    A_true = np.eye(4); A_true[0, 3] = 50
    pts = np.argwhere(M[:20] > 60)[::20].astype(float)
    err = compare(r["A"], A_true, pts, 1.0)["rms_vox"]
    assert coarse.overlap_ok(r) and err < 1.5, f"NCC {r['ncc']:.3f}, err {err:.2f} vox"
    old = coarse.solve(F, M, 1, np.zeros(3), 1, np.zeros(3), 1.0, 1.0, 1.0, 1.0, zm_fracs=(0.5,), log=quiet)
    assert compare(old["A"], A_true, pts, 1.0)["rms_vox"] > 10     # mid-height template alone gets this wrong
