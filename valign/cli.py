"""vesuvius-align: blind registration of two scans of the same Herculaneum scroll.

Volumes are given either as a catalogue reference  SAMPLE:VOLUME_ID  (pixel size, ground truth and existing
meshes come from the Vesuvius open-data catalogue) or as an OME-Zarr URL / local path (then pass --px-a/--px-b).

  vesuvius-align --vol-a PHerc0846A:20260319102732 --vol-b PHerc0846A:20250728152254 --out-transform 0846A.json
  vesuvius-align --vol-a https://.../scanA.zarr --px-a 2.4 --vol-b https://.../scanB.zarr --px-b 9.36 --out-transform t.json
  vesuvius-align --vol-a /data/scanA.zarr --px-a 2.4 --vol-b D:\\data\\scanB.zarr --px-b 9.36 --out-transform t.json
  vesuvius-align --vol-a PHerc0009B:20260319104112 --vol-b PHerc0009B:20250521125136 --out-transform t.json --transfer-meshes
  vesuvius-align --vol-a ... --vol-b ... --check-only t.json        # verify an existing transform, fit nothing

vol-a is the volume to link (moving), vol-b the reference (fixed). The transform maps vol-a level-0 voxels to
vol-b level-0 voxels (3x4, xyz rows), exactly like the catalogue's volume_transforms and vc_render_tifxyz --affine.
Exit code 0 = aligned / check passed, 2 = failed cleanly (no transform written).
"""
from __future__ import annotations

import argparse
import json
import os
import sys


import re

_CAT_REF = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]*:[A-Za-z0-9_.-]+$")


class SpecError(Exception):
    """A user input problem: printed as one friendly line, exit code 2, no traceback."""


def _is_catalogue_ref(spec):
    """SAMPLE:VOLUME_ID (no slashes); anything else is a URL or a filesystem path."""
    if spec.startswith(("http://", "https://", "s3://", "file://")) or os.path.exists(spec):
        return False
    if len(spec) > 2 and spec[1] == ":" and spec[2] in "\\/":       # Windows drive path
        return False
    return bool(_CAT_REF.match(spec))


def _catalogue_volume(cat, sample, vid):
    import difflib
    if sample not in cat.samples:
        close = difflib.get_close_matches(sample, list(cat.samples), n=5, cutoff=0.5)
        hint = f" Did you mean: {', '.join(close)}?" if close else ""
        raise SpecError(f"unknown sample '{sample}' in the open-data catalogue.{hint} "
                        f"(list a sample's volumes with: python -m valign list SAMPLE)")
    vols = cat.samples[sample].get("volumes") or {}
    if vid not in vols:
        rows = [f"    {v}  {(vols[v].get('properties') or {}).get('pixel_size_um', '?')} um  {vols[v].get('long_id', '')}" for v in sorted(vols)]
        close = difflib.get_close_matches(vid, list(vols), n=3, cutoff=0.6)
        hint = f" Did you mean {' or '.join(close)}?" if close else ""
        raise SpecError(f"unknown volume ID '{vid}' for {sample}.{hint} Valid volume IDs:\n" + "\n".join(rows))
    return vols[vid]


def _parse_vol(spec, px, cat_path, _cache={}):
    from .zarrio import Volume
    if _is_catalogue_ref(spec):
        sample, vid = spec.split(":", 1)
        from .catalog import Catalog
        if "cat" not in _cache:
            _cache["cat"] = Catalog(cat_path)
        cat = _cache["cat"]
        _catalogue_volume(cat, sample, vid)
        return Volume(cat.volume_url(sample, vid), cat.px_um(sample, vid)), sample, vid, cat
    if px is None:
        raise SpecError(f"--px-a/--px-b (level-0 voxel size in um) is required for a URL/path volume: {spec}")
    try:
        vol = Volume(spec, float(px))
    except (FileNotFoundError, ValueError) as e:
        raise SpecError(f"cannot open volume {spec}: {e}") from None
    name = os.path.basename(str(spec).rstrip("/\\")).split(".")[0] or "volume"
    return vol, None, name, None


def load_transform(path):
    """Read {'transformation_matrix': 3x4|4x4} or a volume_transforms list; returns the internal zyx 4x4."""
    from .transform import official_to_zyx
    d = json.load(open(path))
    if isinstance(d, list):
        d = d[0]["transforms"][0]
    return official_to_zyx(d.get("transformation_matrix") or d.get("matrix"))


def align_main(argv=None):
    ap = argparse.ArgumentParser(prog="vesuvius-align", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vol-a", required=True, help="volume to link (moving): SAMPLE:VOLUME_ID or OME-Zarr URL/path")
    ap.add_argument("--vol-b", required=True, help="reference volume (fixed): SAMPLE:VOLUME_ID or OME-Zarr URL/path")
    ap.add_argument("--px-a", type=float, help="level-0 voxel size of vol-a in um (URL/path volumes only)")
    ap.add_argument("--px-b", type=float, help="level-0 voxel size of vol-b in um (URL/path volumes only)")
    ap.add_argument("--out-transform", help="write the a->b transform here ({'transformation_matrix': 3x4 xyz rows})")
    ap.add_argument("--out-dir", default=None, help="report, volume_transforms.json, checkerboard PNG (default: next to the transform)")
    ap.add_argument("--transfer-meshes", action="store_true", help="carry every existing tifxyz mesh into vol-a (catalogue volumes only)")
    ap.add_argument("--check-only", metavar="TRANSFORM_JSON", help="verify an existing a->b transform instead of fitting one")
    ap.add_argument("--model", default="similarity", choices=["similarity", "scaled"], help="coarse model ('scaled' adds 3 axis scales)")
    ap.add_argument("--sites", type=int, default=10, help="number of full-resolution verification/refinement crops")
    ap.add_argument("--lowres-um", type=float, default=300.0)
    ap.add_argument("--catalog", default=None, help="local metadata.json (default: fetched from the open-data bucket)")
    ap.add_argument("--no-gt", action="store_true", help="do not score against a published matrix even if one exists")
    a = ap.parse_args(argv)
    if not a.out_transform and not a.check_only:
        ap.error("give --out-transform (align) or --check-only TRANSFORM_JSON (verify)")
    try:
        M, sa, ida, cat_a = _parse_vol(a.vol_a, a.px_a, a.catalog)
        F, sb, idb, cat_b = _parse_vol(a.vol_b, a.px_b, a.catalog)
        if a.check_only and not os.path.isfile(a.check_only):
            raise SpecError(f"transform file not found: {a.check_only}")
    except SpecError as e:
        print(f"vesuvius-align: error: {e}", file=sys.stderr)
        return 2
    if a.transfer_meshes and not (cat_a and cat_b and sa == sb):
        ap.error("--transfer-meshes needs both volumes as SAMPLE:VOLUME_ID of the same sample")
    out_dir = a.out_dir or os.path.join(os.path.dirname(os.path.abspath(a.out_transform or a.check_only)), f"valign_{ida}_to_{idb}")
    from . import pipeline
    if a.check_only:
        rep = pipeline.check_transform(F, M, load_transform(a.check_only), out_dir, n_sites=a.sites, lowres_um=a.lowres_um)
        return 0 if rep["status"] == "PASS" else 2
    cat = cat_a if (cat_a and sa == sb) else None
    rep = pipeline.align_volumes(F, M, out_dir, moving_id=ida, fixed_id=idb, sample=sa or "unknown", cat=cat,
                                 lowres_um=a.lowres_um, n_sites=a.sites, model=a.model, gt=not a.no_gt,
                                 transfer_segments=a.transfer_meshes)
    if rep.get("status") != "OK":
        print(f"vesuvius-align: {rep.get('status')} -- no transform written", file=sys.stderr)
        return 2
    src = os.path.join(out_dir, f"transform_{ida}-to-{idb}.json")
    if os.path.abspath(src) != os.path.abspath(a.out_transform):
        os.makedirs(os.path.dirname(os.path.abspath(a.out_transform)), exist_ok=True)
        with open(src) as f_in, open(a.out_transform, "w") as f_out:
            f_out.write(f_in.read())
    print(f"wrote {a.out_transform}  (report and volume_transforms.json in {out_dir})")
    return 0


def main(argv=None):
    """Maintenance: `python -m valign list SAMPLE` and `python -m valign bench --out DIR`."""
    ap = argparse.ArgumentParser(prog="python -m valign")
    ap.add_argument("--catalog", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s1 = sub.add_parser("list"); s1.add_argument("sample")
    s2 = sub.add_parser("bench"); s2.add_argument("--out", required=True); s2.add_argument("--only", nargs="*")
    s2.add_argument("--spec", default=os.path.join(os.path.dirname(__file__), "..", "benchmark", "bench.json"))
    args = ap.parse_args(argv)
    from .catalog import Catalog
    cat = Catalog(args.catalog)
    if args.cmd == "list":
        if args.sample not in cat.samples:
            import difflib
            close = difflib.get_close_matches(args.sample, list(cat.samples), n=5, cutoff=0.5)
            print(f"python -m valign: error: unknown sample '{args.sample}'" + (f". Did you mean: {', '.join(close)}?" if close else ""), file=sys.stderr)
            return 2
        s = cat.sample(args.sample)
        for vid, v in s["volumes"].items():
            print(vid, v["long_id"], v["properties"].get("pixel_size_um"), "um")
        print("published links:", sorted(cat.linked_pairs(args.sample)))
        from collections import Counter
        print("segments by volume:", dict(Counter(g["volume_id"] for g in cat.segments(args.sample))))
    else:
        from .pipeline import align_pair
        for job in json.load(open(args.spec)):
            if args.only and job["sample"] not in args.only:
                continue
            od = os.path.join(args.out, job["name"])
            if os.path.exists(os.path.join(od, "report.json")):
                print("skip (done):", job["name"]); continue
            align_pair(job["sample"], job["moving"], job["fixed"], od, cat, model=job.get("model", "similarity"),
                       gt=job.get("gt", True), transfer_segments=job.get("segments", True))
    return 0


if __name__ == "__main__":
    sys.exit(align_main())
