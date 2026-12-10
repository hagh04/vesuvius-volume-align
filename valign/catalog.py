"""Read the Vesuvius open-data catalogue (metadata.json): volumes, published volume_transforms, segments."""
from __future__ import annotations

import json
import os

from .zarrio import fetch_json

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
MIRRORS = {"s3://vesuvius-challenge-open-data": BUCKET.rstrip("/"),
           "https://data.aws.ash2txt.org": "https://data.aws.ash2txt.org"}


class Catalog:
    def __init__(self, path_or_url: str | None = None):
        src = path_or_url or BUCKET + "metadata.json"
        if os.path.exists(src):
            self.raw = json.load(open(src, encoding="utf-8"))
        else:
            self.raw = fetch_json(src)
        self.samples = self.raw["samples"]

    def sample(self, name):
        return self.samples[name]

    def volume(self, name, vid):
        return self.samples[name]["volumes"][vid]

    def volume_url(self, name, vid):
        v = self.volume(name, vid)
        for d in v.get("data") or []:
            for o in d.get("origins") or []:
                for r in o.get("access_roots") or []:
                    root = MIRRORS.get(r["url"].rstrip("/"))
                    if root:
                        return f"{root}/{o['path'].strip('/')}"
        return f"{BUCKET}{name}/volumes/{v['long_id']}"

    def px_um(self, name, vid):
        return float(self.volume(name, vid)["properties"]["pixel_size_um"])

    def published(self, name, from_vid, to_vid):
        """Official 3x4 matrix (xyz rows, from-volume L0 voxel -> to-volume L0 voxel), or None."""
        vt = (self.samples[name]["sample"].get("properties") or {}).get("volume_transforms") or []
        for e in vt:
            if e["from_volume_id"] != from_vid:
                continue
            for t in e["transforms"]:
                if t["to_volume_id"] == to_vid:
                    return t
        return None

    def linked_pairs(self, name):
        vt = (self.samples[name]["sample"].get("properties") or {}).get("volume_transforms") or []
        return {(e["from_volume_id"], t["to_volume_id"]) for e in vt for t in e["transforms"]}

    def segments(self, name, volume_id=None):
        out = []
        for sid, g in (self.samples[name].get("segments") or {}).items():
            if volume_id and g.get("original_volume_id") != volume_id:
                continue
            path = None
            for d in g.get("data") or []:
                if d.get("type") == "tifxyz":
                    for o in d.get("origins") or []:
                        for r in o.get("access_roots") or []:
                            root = MIRRORS.get(r["url"].rstrip("/"))
                            if root:
                                path = f"{root}/{o['path'].strip('/')}"
            out.append(dict(id=sid, long_id=g.get("long_id"), volume_id=g.get("original_volume_id"), tifxyz=path,
                            downscale=float((g.get("properties") or {}).get("original_volume_downscale") or 1),
                            volume_coverage=(g.get("properties") or {}).get("volume_coverage"),
                            bbox=((g.get("creation") or {}).get("metadata") or {}).get("bbox")))
        return out
