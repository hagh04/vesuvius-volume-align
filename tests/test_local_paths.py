"""v0.1.1: local OME-Zarr paths (plain, trailing slash, file:// URL, single level array, '.' key separator,
uncompressed) and friendly errors for mistyped catalogue IDs and missing paths."""
import json
import os
import pathlib

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from omezarr_util import write_omezarr
from phantom import scroll, warp
from valign.cli import align_main, load_transform
from valign.transform import compare
from valign.zarrio import Volume


@pytest.fixture(scope="module")
def vol():
    rng = np.random.default_rng(0)
    return rng.integers(1, 255, (70, 50, 40), dtype=np.uint8)


@pytest.mark.parametrize("sep,comp", [("/", "zlib"), (".", None)])
def test_local_volume_reads_exactly(tmp_path, vol, sep, comp):
    root = write_omezarr(str(tmp_path / "v.zarr"), vol, levels=2, chunks=16, separator=sep, compressor=comp)
    for spec in (root, root + "/", root + os.sep, pathlib.Path(root).as_uri()):
        V = Volume(spec, 9.0)
        assert V.shape == vol.shape and len(V.levels) == 2 and V.levels[1].factor == 2
        assert np.array_equal(V.levels[0].box((0, 0, 0), vol.shape), vol)
    single = Volume(os.path.join(root, "0"), 9.0)                     # pointing at the level-0 array itself
    assert len(single.levels) == 1 and np.array_equal(single.levels[0].box((5, 5, 5), (20, 30, 25)), vol[5:20, 5:30, 5:25])


def test_relative_path_with_cwd(tmp_path, vol, monkeypatch):
    write_omezarr(str(tmp_path / "rel.zarr"), vol, levels=1, chunks=16)
    monkeypatch.chdir(tmp_path)
    assert Volume("rel.zarr", 9.0).shape == vol.shape


def test_cli_aligns_local_omezarr_directories(tmp_path):
    """End to end: the real CLI on two local OME-Zarr directories with a known rotation + shift (~3 min)."""
    F = (scroll((224, 224, 224), turns=9).astype(np.int32) + 20).clip(0, 255).astype(np.uint8)
    c = (np.array(F.shape) - 1) / 2
    A = np.eye(4); A[:3, :3] = Rotation.from_euler("z", 25, degrees=True).as_matrix()
    A[:3, 3] = c - A[:3, :3] @ c + [2, -3, 1.5]
    M = warp(F, A, F.shape)
    fz = write_omezarr(str(tmp_path / "fixed.zarr"), F)
    mz = write_omezarr(str(tmp_path / "moving.zarr"), M, separator=".", compressor=None)
    out = str(tmp_path / "t.json")
    rc = align_main(["--vol-a", mz, "--px-a", "9", "--vol-b", fz + "/", "--px-b", "9",
                     "--out-transform", out, "--lowres-um", "60", "--sites", "4"])
    assert rc == 0 and os.path.exists(out)
    pts = np.argwhere(M > 60)[::40].astype(float)
    assert compare(load_transform(out), A, pts, 9.0)["rms_vox"] < 1.0
    # and the verifier accepts the transform it wrote
    assert align_main(["--vol-a", mz, "--px-a", "9", "--vol-b", fz, "--px-b", "9", "--check-only", out,
                       "--lowres-um", "60", "--sites", "4"]) == 0


@pytest.fixture()
def catalog(tmp_path):
    p = tmp_path / "metadata.json"
    vols = {v: {"long_id": f"{v}-9.362um-masked.zarr", "properties": {"pixel_size_um": 9.362}} for v in ("20250728152254", "20260319102732")}
    p.write_text(json.dumps({"samples": {"PHerc0846A": {"sample": {"properties": {}}, "volumes": vols, "segments": {}},
                                         "PHerc0846B": {"sample": {"properties": {}}, "volumes": {}, "segments": {}}}}))
    return str(p)


def test_mistyped_volume_id_is_friendly(catalog, tmp_path, capsys):
    rc = align_main(["--vol-a", "PHerc0846A:20260319102733", "--vol-b", "PHerc0846A:20250728152254",
                     "--out-transform", str(tmp_path / "t.json"), "--catalog", catalog])
    err = capsys.readouterr().err
    assert rc == 2 and "Traceback" not in err
    assert "unknown volume ID '20260319102733'" in err and "20260319102732" in err and "20250728152254" in err


def test_mistyped_sample_is_friendly(catalog, tmp_path, capsys):
    rc = align_main(["--vol-a", "PHerc846A:20260319102732", "--vol-b", "PHerc0846A:20250728152254",
                     "--out-transform", str(tmp_path / "t.json"), "--catalog", catalog])
    err = capsys.readouterr().err
    assert rc == 2 and "unknown sample 'PHerc846A'" in err and "PHerc0846A" in err


def test_missing_local_path_is_friendly(tmp_path, capsys):
    rc = align_main(["--vol-a", str(tmp_path / "nope.zarr"), "--px-a", "9", "--vol-b", str(tmp_path / "nope2.zarr"),
                     "--px-b", "9", "--out-transform", str(tmp_path / "t.json")])
    err = capsys.readouterr().err
    assert rc == 2 and "cannot open volume" in err and "Traceback" not in err


def test_missing_px_is_friendly(tmp_path, vol, capsys):
    root = write_omezarr(str(tmp_path / "v.zarr"), vol, levels=1, chunks=16)
    rc = align_main(["--vol-a", root, "--vol-b", root, "--px-b", "9", "--out-transform", str(tmp_path / "t.json")])
    assert rc == 2 and "--px-a/--px-b" in capsys.readouterr().err
