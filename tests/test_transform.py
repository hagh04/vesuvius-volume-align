import numpy as np
import pytest
from valign.transform import (apply, compare, decompose, official_pair, official_to_zyx, similarity, umeyama,
                              affine_fit, zyx_to_official)
from valign.fine import fit_sites


def rand_sim(rng, reflect=False):
    p = np.r_[rng.normal(0, 0.3), rng.uniform(-180, 180, 3), rng.normal(0, 50, 3)]
    D = np.diag([-1.0, 1, 1]) if reflect else np.eye(3)
    return similarity(p, rng.uniform(0, 1000, 3), rng.uniform(0, 1000, 3), 0.27, D)


def test_official_roundtrip_and_axis_order():
    A = rand_sim(np.random.default_rng(0))
    assert np.allclose(official_to_zyx(zyx_to_official(A)), A)
    # official matrices act on xyz: check against applying the zyx matrix to reversed coordinates
    M = np.asarray(zyx_to_official(A)); p_zyx = np.array([10.0, 20.0, 30.0])
    assert np.allclose(M[:, :3] @ p_zyx[::-1] + M[:, 3], apply(A, p_zyx)[0][::-1])


@pytest.mark.parametrize("reflect", [False, True])
def test_umeyama_recovers_similarity(reflect):
    rng = np.random.default_rng(1)
    A = rand_sim(rng, reflect); src = rng.uniform(0, 2000, (12, 3))
    B = umeyama(src, apply(A, src), reflect=reflect)
    assert np.allclose(B, A, atol=1e-6)
    assert decompose(B)["det_sign"] == (-1 if reflect else 1)


def test_affine_fit_and_loo():
    rng = np.random.default_rng(2)
    A = rand_sim(rng); A[:3, :3] *= np.diag([1.0, 1.02, 0.99])
    src = rng.uniform(0, 2000, (10, 3)); dst = apply(A, src)
    assert np.allclose(affine_fit(src, dst), A, atol=1e-6)
    sites = [dict(c_m=s, c_f=d) for s, d in zip(src, dst + rng.normal(0, 0.5, dst.shape))]
    _, qa = fit_sites(sites, model="affine", px_f_um=2.0)
    assert qa["fit_rms_um"] < 2.0 and qa["loo_rms_um"] >= qa["fit_rms_um"]


def test_compare_units():
    A = np.eye(4); B = np.eye(4); B[:3, 3] = [3, 4, 0]
    r = compare(A, B, np.zeros((5, 3)), px_to_um=2.0)
    assert r["rms_vox"] == pytest.approx(5.0) and r["rms_um"] == pytest.approx(10.0)


def test_official_pair_matches_catalogue_schema():
    A = np.eye(4); A[:3, :3] *= 0.25; A[:3, 3] = [100, -5, 7]
    fwd, inv = official_pair("a", "b", A, created="2026-01-01T00:00:00+00:00")
    for e, frm, to, invd, path in ((fwd, "a", "b", False, "a-b"), (inv, "b", "a", True, "a-b\u207b\u00b9")):
        assert set(e) == {"from_volume_id", "transforms"} and e["from_volume_id"] == frm
        t = e["transforms"][0]
        assert set(t) == {"to_volume_id", "revision", "created", "steps", "matrix", "derivation_path"}
        assert t["to_volume_id"] == to and t["derivation_path"] == path
        assert t["steps"] == [{"from_volume_id": "a", "to_volume_id": "b", "revision": 1, "inverted": invd}]
        assert np.asarray(t["matrix"]).shape == (3, 4)
    Mf = official_to_zyx(fwd["transforms"][0]["matrix"]); Mi = official_to_zyx(inv["transforms"][0]["matrix"])
    assert np.allclose(Mf @ Mi, np.eye(4))


def test_bent_scroll_is_flagged_not_fitted():
    """Sites from a scroll that bowed between scans: each is exact, but no global matrix fits them (PHerc1451 case)."""
    from valign.pipeline import _band_fits
    rng = np.random.default_rng(4)
    z = np.repeat(np.linspace(0, 50000, 5), 2); src = np.c_[z, rng.uniform(5000, 15000, (10, 2))]
    dst = src * 0.278
    dst[:, 1] += 20.0 * np.sin(np.pi * z / 50000) - 10           # smooth bow, ~20 fixed voxels peak
    sites = [dict(c_m=a, c_f=b) for a, b in zip(src, dst)]
    _, qa = fit_sites(sites, model="similarity", px_f_um=8.64)
    assert qa["loo_rms_um"] > 4 * 8.64                            # the pipeline's default rule rejects it
    bands = _band_fits(sites, 8.64)
    assert min(r for _, r in bands) < qa["fit_rms_um"]             # and local bands fit better than the global
