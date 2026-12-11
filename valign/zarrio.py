"""Streaming access to OME-Zarr v2 volumes: over HTTPS (Vesuvius open data), s3:// (anonymous) or local paths.

Only what alignment needs: per-level metadata, dense boxes, trilinear point sampling,
and memory-light whole-volume low-resolution loading (slab by slab, block-averaged).
No local chunk cache on disk; an in-RAM LRU cache with a byte cap.
"""
from __future__ import annotations

import concurrent.futures as cf
import gzip
import json
import os
import time
import urllib.parse
import urllib.error
import urllib.request
from collections import OrderedDict

import numpy as np

USER_AGENT = "valign/0.1.1 (vesuvius volume alignment tool)"


def is_remote(loc: str) -> bool:
    return str(loc).startswith(("http://", "https://", "s3://"))


def s3_to_https(url: str) -> str:
    """s3://bucket/key -> https://bucket.s3.amazonaws.com/key (anonymous public read)."""
    if not url.startswith("s3://"):
        return url
    bucket, _, key = url[5:].partition("/")
    return f"https://{bucket}.s3.amazonaws.com/{key}"


def local_path(loc: str) -> str:
    """Plain path or file:// URL -> filesystem path (works on Windows and POSIX)."""
    loc = str(loc)
    if loc.startswith("file://"):
        p = urllib.parse.unquote(urllib.parse.urlparse(loc).path)
        if os.name == "nt" and len(p) > 2 and p[0] == "/" and p[2] == ":":   # file:///C:/x -> C:/x
            p = p[1:]
        return p
    return os.path.expanduser(loc)


def join(loc: str, *parts: str) -> str:
    """Join zarr keys onto a URL or a local path without breaking either."""
    if is_remote(loc):
        return "/".join([str(loc).rstrip("/")] + [p.strip("/") for p in parts])
    return os.path.join(local_path(loc), *[p for part in parts for p in part.split("/") if p])


def http_get(url: str, retries: int = 6, timeout: int = 120):
    """GET bytes; None on 403/404 (missing zarr chunk = fill value)."""
    req = urllib.request.Request(s3_to_https(url), headers={"User-Agent": USER_AGENT})
    for t in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
            time.sleep(1.5 * (t + 1))
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            time.sleep(1.5 * (t + 1))
    raise RuntimeError(f"GET failed after {retries} tries: {url}")


def read_bytes(loc: str):
    """Bytes of a URL or a local file; None when it does not exist (missing zarr chunk = fill value)."""
    if is_remote(loc):
        return http_get(loc)
    p = local_path(loc)
    if not os.path.isfile(p):
        return None
    with open(p, "rb") as f:
        return f.read()


def fetch_json(loc: str):
    b = read_bytes(loc)
    if b is None:
        raise FileNotFoundError(loc)
    if b[:2] == b"\x1f\x8b":
        b = gzip.decompress(b)
    return json.loads(b)


class Level:
    """One pyramid level of a zarr v2 array (uint8; compressor null or any numcodecs codec)."""

    def __init__(self, url: str, factor: int, cache_mb: float = 256, workers: int = 16, offset_mode: str = "mean"):
        self.url = url if not is_remote(url) else url.rstrip("/")
        za = fetch_json(join(self.url, ".zarray"))
        if za["dtype"] not in ("|u1", "uint8"):
            raise ValueError(f"only uint8 volumes are supported, got {za['dtype']}")
        self.codec = None
        if za.get("compressor"):
            import numcodecs
            self.codec = numcodecs.get_codec(za["compressor"])
        self.shape = tuple(za["shape"]); self.ch = tuple(za["chunks"])
        self.sep = za.get("dimension_separator", ".")
        self.fill = za.get("fill_value") or 0
        self.factor = factor
        # level voxel i covers level-0 voxels [i*f, (i+1)*f); its centre is i*f + (f-1)/2 for mean pooling
        self.offset = (factor - 1) / 2.0 if offset_mode == "mean" else 0.0
        self.cache: OrderedDict = OrderedDict()
        self.max_chunks = max(8, int(cache_mb * 1e6 / np.prod(self.ch)))
        self.workers = workers
        self.bytes = 0

    # level <-> level-0 voxel coordinates
    def to_l0(self, p):
        return np.asarray(p, np.float64) * self.factor + self.offset

    def from_l0(self, p):
        return (np.asarray(p, np.float64) - self.offset) / self.factor

    def _get(self, c):
        b = read_bytes(join(self.url, self.sep.join(map(str, c))))
        if b is None:
            return c, None
        self.bytes += len(b)
        if self.codec is not None:
            b = self.codec.decode(b)
        return c, np.frombuffer(b, np.uint8).reshape(self.ch)

    def ensure(self, cids):
        need = [c for c in cids if c not in self.cache]
        if need:
            with cf.ThreadPoolExecutor(self.workers) as ex:
                for c, a in ex.map(self._get, need):
                    self.cache[c] = a
        for c in cids:
            if c in self.cache:
                self.cache.move_to_end(c)
        while len(self.cache) > self.max_chunks:
            self.cache.popitem(last=False)

    def box(self, lo, hi):
        """Dense uint8 box [lo, hi) in level voxels (zyx); zeros outside the volume."""
        lo = np.asarray(lo, int); hi = np.asarray(hi, int)
        out = np.zeros(tuple(np.maximum(hi - lo, 1)), np.uint8)
        clo = np.maximum(lo, 0); chi = np.minimum(hi, self.shape)
        if np.any(chi <= clo):
            return out
        rng = [range(clo[i] // self.ch[i], (chi[i] - 1) // self.ch[i] + 1) for i in range(3)]
        cids = [(a, b, c) for a in rng[0] for b in rng[1] for c in rng[2]]
        # fetch in groups so the RAM cache never has to hold the whole box twice
        step = max(1, self.max_chunks // 2)
        for k in range(0, len(cids), step):
            grp = cids[k:k + step]
            self.ensure(grp)
            for c in grp:
                a = self.cache.get(c)
                if a is None:
                    continue
                g = np.array(c) * np.array(self.ch)
                s = np.maximum(clo, g); e = np.minimum(chi, g + np.array(self.ch))
                out[s[0]-lo[0]:e[0]-lo[0], s[1]-lo[1]:e[1]-lo[1], s[2]-lo[2]:e[2]-lo[2]] = \
                    a[s[0]-g[0]:e[0]-g[0], s[1]-g[1]:e[1]-g[1], s[2]-g[2]:e[2]-g[2]]
        return out

    def sample(self, zyx_level, max_box_vox: float = 4e7):
        """Trilinear sample at (N,3) level-voxel coords -> float32 (N,), 0 outside.
        Dense-box path for compact point sets; chunk-sparse path (only touched chunks) for scattered ones."""
        from scipy import ndimage as ndi
        P = np.asarray(zyx_level, np.float64)
        out = np.zeros(len(P), np.float32)
        m = np.all(np.isfinite(P), axis=1)
        m &= np.all((P > -1) & (P < np.array(self.shape)), axis=1)
        if not m.any():
            return out
        Q = P[m]
        lo = np.floor(Q.min(0)).astype(int); hi = np.floor(Q.max(0)).astype(int) + 2
        f = np.floor(Q).astype(np.int64)
        ch = np.array(self.ch)
        cid = np.unique(f // ch, axis=0)
        box_chunks = np.prod((np.minimum(hi, self.shape) - 1) // ch - np.maximum(lo, 0) // ch + 1)
        if np.prod(hi - lo) <= max_box_vox and box_chunks <= 2 * len(cid) + 8:
            b = self.box(lo, hi)
            out[m] = ndi.map_coordinates(b, (Q - lo).T, order=1, cval=0.0, output=np.float32)
            return out
        # chunk-sparse trilinear
        w = Q - f
        acc = np.zeros(len(Q), np.float32)
        corners = [(dz, dy, dx) for dz in (0, 1) for dy in (0, 1) for dx in (0, 1)]
        allc = np.unique(np.concatenate([(f + np.array(c)) // ch for c in corners]), axis=0)
        allc = [tuple(c) for c in allc if np.all((c >= 0) & (c * ch < np.array(self.shape)))]
        step = max(1, self.max_chunks // 2)
        vals = {c: np.zeros(len(Q), np.float32) for c in corners}
        for k in range(0, len(allc), step):
            grp = allc[k:k + step]
            self.ensure(grp)
            gset = {g: self.cache.get(g) for g in grp}
            for c in corners:
                q = f + np.array(c)
                qc = q // ch
                key = qc[:, 0] * 1_000_000_000 + qc[:, 1] * 100_000 + qc[:, 2]
                for g, a in gset.items():
                    if a is None:
                        continue
                    sel = key == g[0] * 1_000_000_000 + g[1] * 100_000 + g[2]
                    if sel.any():
                        loc = q[sel] - np.array(g) * ch
                        vals[c][sel] = a[loc[:, 0], loc[:, 1], loc[:, 2]]
        for (dz, dy, dx), v in vals.items():
            acc += v * (w[:, 0] if dz else 1 - w[:, 0]) * (w[:, 1] if dy else 1 - w[:, 1]) * (w[:, 2] if dx else 1 - w[:, 2])
        out[m] = acc
        return out


class Volume:
    """An OME-Zarr volume: list of levels with level-0 voxel size in um."""

    def __init__(self, root_url: str, px_um: float, cache_mb: float = 256, offset_mode: str = "mean", max_levels: int = 8):
        self.root = str(root_url).rstrip("/\\") if is_remote(root_url) else os.path.normpath(local_path(root_url))
        self.px_um = float(px_um)
        self.offset_mode = offset_mode
        self.levels = []
        if not is_remote(self.root) and not os.path.isdir(self.root):
            raise FileNotFoundError(f"no such OME-Zarr directory: {self.root}")
        if read_bytes(join(self.root, "zarr.json")) is not None and read_bytes(join(self.root, ".zarray")) is None \
                and read_bytes(join(self.root, "0", ".zarray")) is None:
            raise ValueError(f"{self.root} is a zarr v3 store; vesuvius-align reads zarr v2 / OME-Zarr 0.4 volumes")
        if read_bytes(join(self.root, ".zarray")) is not None:
            # a single array (e.g. ".../volume.zarr/0") rather than the multiscale group: use it as level 0 only
            self.levels.append(Level(self.root, 1, cache_mb, offset_mode=offset_mode))
        else:
            for path, factor in self._datasets(max_levels):
                try:
                    self.levels.append(Level(join(self.root, path), factor, cache_mb, offset_mode=offset_mode))
                except FileNotFoundError:
                    break
        if not self.levels:
            raise FileNotFoundError(f"no zarr arrays found under {self.root} (expected an OME-Zarr group with 0/.zarray, "
                                    f"1/.zarray, ... or a single array with .zarray)")
        self.shape = self.levels[0].shape

    def _datasets(self, max_levels):
        """(path, level-0 voxels per level voxel) from OME-Zarr multiscales metadata, else 0, 1, 2, ... with 2**i."""
        try:
            ms = fetch_json(join(self.root, ".zattrs"))["multiscales"][0]
            out = []
            for d in ms["datasets"]:
                sc = next((t["scale"] for t in d.get("coordinateTransformations", []) if t.get("type") == "scale"), None)
                out.append((d["path"], sc))
            if out and all(sc for _, sc in out):
                s0 = out[0][1][-1]
                return [(p, int(round(sc[-1] / s0))) for p, sc in out][:max_levels]
            if out:
                return [(p, 2 ** i) for i, (p, _) in enumerate(out)][:max_levels]
        except (FileNotFoundError, KeyError, IndexError, TypeError, ValueError):
            pass
        return [(str(i), 2 ** i) for i in range(max_levels)]

    def level_for(self, voxel_um: float) -> int:
        """Finest level whose voxel size is <= voxel_um (or the coarsest available)."""
        best = 0
        for i, L in enumerate(self.levels):
            if self.px_um * L.factor <= voxel_um * 1.0001:
                best = i
        return best

    def lowres(self, target_um: float, zrange_l0=None, log=print):
        """Whole volume (optionally a z-range of level-0 voxels) block-averaged to ~target_um voxels.

        Returns (uint8 array, voxel_um, factor_from_l0, offset_l0) where level-0 coordinate of
        low-res voxel i is i*factor + offset_l0. Streams one 128-slice slab at a time (RAM-light)."""
        lv = self.level_for(target_um)
        L = self.levels[lv]
        f = max(1, int(round(target_um / (self.px_um * L.factor))))
        Z = L.shape[0]
        z0, z1 = 0, Z
        if zrange_l0 is not None:
            z0 = max(0, int(np.floor(L.from_l0(zrange_l0[0]))) // f * f)
            z1 = min(Z, int(np.ceil(L.from_l0(zrange_l0[1]))) + f)
        ny, nx = L.shape[1] // f, L.shape[2] // f
        nz = (z1 - z0) // f
        out = np.zeros((nz, ny, nx), np.uint8)
        slab = L.ch[0] if L.ch[0] % f == 0 else L.ch[0] * f
        t = time.time()
        for zs in range(z0, z0 + nz * f, slab):
            ze = min(zs + slab, z0 + nz * f)
            b = L.box((zs, 0, 0), (ze, ny * f, nx * f))
            k = (ze - zs) // f
            v = b[:k * f].reshape(k, f, ny, f, nx, f).mean(axis=(1, 3, 5), dtype=np.float32)
            out[(zs - z0) // f:(zs - z0) // f + k] = np.clip(np.rint(v), 0, 255).astype(np.uint8)
            del b, v
        L.cache.clear()
        fac = L.factor * f
        off = L.offset + (f - 1) / 2.0 * L.factor + z0 * L.factor * np.array([1, 0, 0])
        off = np.array([L.offset + (f - 1) / 2.0 * L.factor + z0 * L.factor,
                        L.offset + (f - 1) / 2.0 * L.factor,
                        L.offset + (f - 1) / 2.0 * L.factor])
        log(f"  lowres {os.path.basename(self.root.rstrip('/'))}: level {lv} x{f} -> {out.shape} @ {self.px_um * fac:.1f} um "
            f"({L.bytes / 1e6:.0f} MB read, {time.time() - t:.0f} s)")
        return out, self.px_um * fac, fac, off
