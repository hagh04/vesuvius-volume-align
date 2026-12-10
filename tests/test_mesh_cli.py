import json
import numpy as np
import pytest
from valign import mesh
from valign.cli import _is_catalogue_ref, align_main, load_transform
from valign.transform import zyx_to_official


def plane(n=21, step=10.0, z=50.0):
    Y, X = np.mgrid[0:n, 0:n].astype(np.float64) * step + 20
    return X, Y, np.full_like(X, z)


def test_coverage_area_and_bounds():
    X, Y, Z = plane()                                   # 200 x 200 vox at 10 um = 2 mm x 2 mm = 0.04 cm2
    cov = mesh.coverage(X, Y, Z, (100, 1000, 1000), px_um=10.0)
    assert cov["total_cm2"] == pytest.approx(0.04) and cov["overlap_ratio"] == pytest.approx(1.0)
    cov2 = mesh.coverage(X, Y, Z, (100, 1000, 120), px_um=10.0)   # x cut at 120 vox
    assert 0 < cov2["inside_cm2"] < cov["inside_cm2"]


def test_mesh_transform_matches_matrix():
    X, Y, Z = plane()
    A = np.eye(4); A[:3, :3] *= 2.0; A[:3, 3] = [1, 2, 3]          # zyx
    Xo, Yo, Zo = mesh.transform(X, Y, Z, A)
    assert np.allclose(Xo, 2 * X + 3) and np.allclose(Yo, 2 * Y + 2) and np.allclose(Zo, 2 * Z + 1)


def test_catalogue_ref_parsing():
    assert _is_catalogue_ref("PHerc0846A:20260319102732")
    assert not _is_catalogue_ref("https://host/scan.zarr")
    assert not _is_catalogue_ref("C:\\data\\scan.zarr") and not _is_catalogue_ref("D:/data/scan.zarr")


def test_load_transform_both_formats(tmp_path):
    A = np.eye(4); A[:3, 3] = [5, 6, 7]
    p1 = tmp_path / "t.json"; p1.write_text(json.dumps({"transformation_matrix": zyx_to_official(A)}))
    p2 = tmp_path / "vt.json"; p2.write_text(json.dumps([{"from_volume_id": "a", "transforms": [{"to_volume_id": "b", "matrix": zyx_to_official(A)}]}]))
    assert np.allclose(load_transform(p1), A) and np.allclose(load_transform(p2), A)


def test_cli_requires_an_action():
    with pytest.raises(SystemExit):
        align_main(["--vol-a", "x:1", "--vol-b", "x:2"])
