"""Write small local OME-Zarr (v2, multiscale) volumes for tests."""
import json, os
import numpy as np


def write_omezarr(root, vol, levels=3, chunks=32, separator="/", compressor="zlib"):
    codec = None
    if compressor:
        try:
            import numcodecs
            codec = numcodecs.get_codec({"id": compressor, "level": 1})
        except ImportError:
            codec = None
    os.makedirs(root, exist_ok=True)
    json.dump({"zarr_format": 2}, open(os.path.join(root, ".zgroup"), "w"))
    json.dump({"multiscales": [{"version": "0.4", "axes": [{"name": a, "type": "space"} for a in "zyx"],
               "datasets": [{"path": str(i), "coordinateTransformations": [{"type": "scale", "scale": [2.0 ** i] * 3}]}
                            for i in range(levels)]}]}, open(os.path.join(root, ".zattrs"), "w"))
    a = vol
    for lv in range(levels):
        d = os.path.join(root, str(lv)); os.makedirs(d, exist_ok=True)
        json.dump({"zarr_format": 2, "shape": list(a.shape), "chunks": [chunks] * 3, "dtype": "|u1", "fill_value": 0, "order": "C",
                   "filters": None, "dimension_separator": separator, "compressor": codec.get_config() if codec else None},
                  open(os.path.join(d, ".zarray"), "w"))
        for i in range(0, a.shape[0], chunks):
            for j in range(0, a.shape[1], chunks):
                for k in range(0, a.shape[2], chunks):
                    c = np.zeros((chunks,) * 3, np.uint8); b = a[i:i + chunks, j:j + chunks, k:k + chunks]
                    if not b.any():
                        continue                       # missing chunk = fill value
                    c[:b.shape[0], :b.shape[1], :b.shape[2]] = b
                    key = separator.join(str(v // chunks) for v in (i, j, k))
                    p = os.path.join(d, *key.split("/")); os.makedirs(os.path.dirname(p), exist_ok=True)
                    raw = c.tobytes(); open(p, "wb").write(codec.encode(raw) if codec else raw)
        s = [n // 2 * 2 for n in a.shape]
        a = a[:s[0], :s[1], :s[2]].reshape(s[0] // 2, 2, s[1] // 2, 2, s[2] // 2, 2).mean((1, 3, 5)).round().astype(np.uint8)
    return root
