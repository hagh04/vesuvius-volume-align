"""End-to-end: blind alignment of one volume pair, QA, official JSON, checkerboard, mesh transfer."""
from __future__ import annotations

import json
import os
import time

import numpy as np
from scipy import ndimage as ndi

from . import coarse, fine, mesh, viz
from .catalog import Catalog
from .transform import (apply, similarity, official_to_zyx, zyx_to_official, compare, decompose, official_pair)
from .zarrio import Volume


def _log_to(path):
    f = open(path, "a", encoding="utf-8")

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True); f.write(s + "\n"); f.flush()
    return log


def published_revisions(cat, sample, from_vid, to_vid):
    """All published matrices between the pair (latest volume_transforms entry + every volume-transform data file
    revision), as from->to zyx 4x4."""
    out = {}
    t = cat.published(sample, from_vid, to_vid)
    if t:
        out[f"volume_transforms_rev{t.get('revision')}"] = official_to_zyx(t["matrix"])
    for d in cat.sample(sample)["sample"].get("data") or []:
        if d.get("type") != "volume-transform":
            continue
        path = d["origins"][0]["path"].rstrip("/").split("/")[-1]          # <from>-to-<to>-rN
        try:
            a, b = path.split("-to-"); b, rev = b.rsplit("-", 1)
        except ValueError:
            continue
        M = (d.get("properties") or {}).get("transformation_matrix")
        if not M:
            continue
        A = official_to_zyx(M)
        if a == from_vid and b == to_vid:
            out[f"file_{rev}"] = A
        elif a == to_vid and b == from_vid:
            out[f"file_{rev}_inverted"] = np.linalg.inv(A)
    return out


def align_pair(sample, moving_vid, fixed_vid, outdir, cat: Catalog | None = None, **kw):
    """Catalogue mode: volumes by id (pixel sizes, ground truth and segments come from the catalogue)."""
    cat = cat or Catalog()
    F = Volume(cat.volume_url(sample, fixed_vid), cat.px_um(sample, fixed_vid))
    M = Volume(cat.volume_url(sample, moving_vid), cat.px_um(sample, moving_vid))
    return align_volumes(F, M, outdir, moving_vid, fixed_vid, sample=sample, cat=cat, **kw)


def align_volumes(F: Volume, M: Volume, outdir, moving_id="moving", fixed_id="fixed", sample="unknown", cat=None,
                  lowres_um=300.0, n_sites=10, model="similarity", gt=True, transfer_segments=True, max_seg_write=6, max_loo_fixed_vox=4.0, log=None):
    """Blind alignment of M (moving) onto F (fixed). Works on any two uint8 OME-Zarr volumes; `cat` is optional and
    only adds ground-truth scoring and mesh transfer."""
    os.makedirs(outdir, exist_ok=True)
    log = log or _log_to(os.path.join(outdir, "log.txt"))
    T0 = time.time()
    log(f"== {sample}: moving {moving_id} ({M.px_um} um, {M.shape}) -> fixed {fixed_id} ({F.px_um} um, {F.shape})")
    rep = dict(sample=sample, moving=moving_id, fixed=fixed_id, px_moving_um=M.px_um, px_fixed_um=F.px_um,
               shape_moving=list(M.shape), shape_fixed=list(F.shape))
    state_f = os.path.join(outdir, "state.json")
    if os.path.exists(state_f):
        stt = json.load(open(state_f))
        log("  resuming from saved fit (state.json)")
        return _finish(cat, sample, F, M, moving_id, fixed_id, outdir, stt, gt, transfer_segments, max_seg_write, log, T0)
    # ---------------- low-res copies (blind: no stored matrix, no stage metadata)
    Fv, f_um, f_fac, f_off = F.lowres(lowres_um, log=log)
    Mv, m_um, m_fac, m_off = M.lowres(lowres_um, log=log)
    co = coarse.solve(Fv, Mv, f_fac, f_off, m_fac, m_off, f_um, m_um, M.px_um, F.px_um, model=model, log=log)
    del Fv, Mv
    ncc, A_coarse, ncc_coarse = co["ncc_obj"], co["A"], co["ncc"]
    log(f"  main tissue component kept; dropped {co['junk_dropped'][0]:.1%} (fixed) / {co['junk_dropped'][1]:.1%} (moving)")
    rep["junk_dropped_frac"] = co["junk_dropped"]
    c_m_vol = (np.array(M.shape) - 1) / 2.0; c_f_vol = (np.array(F.shape) - 1) / 2.0
    A_naive = similarity(np.zeros(7), c_m_vol, c_f_vol, M.px_um / F.px_um)
    rep["coarse"] = dict(ncc_lowres=ncc_coarse, lowres_um=[f_um, m_um], top2d=co["hits"][0] | {"N": None},
                         orientation_grid_best=dict(ncc=co["grid_best"]["ncc"], z_sign=co["grid_best"]["zsign"],
                                                    mirror=co["grid_best"]["dsign"], rot_deg=co["grid_best"]["tsign"]),
                         **decompose(A_coarse))
    q = apply(A_coarse, ncc.p_m)
    inF = np.all((q >= 0) & (q < np.array(F.shape)), axis=1)
    rep["overlap"] = dict(frac_moving_tissue_inside_fixed=float(inF.mean()),
                          fixed_z_l0=[float(np.percentile(q[inF, 0], 0.5)), float(np.percentile(q[inF, 0], 99.5))] if inF.any() else None,
                          moving_z_l0=[float(np.percentile(ncc.p_m[inF, 0], 0.5)), float(np.percentile(ncc.p_m[inF, 0], 99.5))] if inF.any() else None)
    log(f"  overlap: {rep['overlap']}")
    if not coarse.overlap_ok(dict(frac_inside=float(inF.mean()), ncc=ncc_coarse)):
        rep["status"] = "FAILED: no convincing overlap at low resolution"
        log("  " + rep["status"]); json.dump(rep, open(os.path.join(outdir, "report.json"), "w"), indent=1, default=float)
        return rep
    # ---------------- fine sites
    sites = []
    for i, s in enumerate(fine.pick_sites(ncc, A_coarse, n_sites=n_sites)):
        t = time.time()
        r = fine.refine_site(F, M, A_coarse, s, log=log)
        if r is None:
            log(f"  site {i}: skipped (empty)"); continue
        r["site"] = i; sites.append(r)
        log(f"  site {i}: NCC {r['ncc_before']:.3f} -> {r['ncc_after']:.3f}  residual {r['d_um']:.1f} um  half-split {r['half_diff_um']:.1f} um  ({time.time() - t:.0f} s)")
    good = [s for s in sites if s["ncc_after"] >= 0.3]
    rep["sites"] = sites
    if len(good) < 4:
        rep["status"] = f"FAILED: only {len(good)} fine sites with NCC >= 0.3"
        log("  " + rep["status"]); json.dump(rep, open(os.path.join(outdir, "report.json"), "w"), indent=1, default=float)
        return rep
    reflect = np.linalg.det(A_coarse[:3, :3]) < 0
    fits = {"similarity": fine.fit_sites(good, reflect=reflect, model="similarity", px_f_um=F.px_um)}
    if len(good) >= 7:
        fits["affine"] = fine.fit_sites(good, model="affine", px_f_um=F.px_um)
    chosen = min(fits, key=lambda k: fits[k][1]["loo_rms_um"])
    A_ref, qa = fits[chosen]
    rep["refined"] = dict(model=chosen, n_sites=len(good), **qa, ncc_lowres=ncc(A_ref)[0],
                          site_ncc_mean=float(np.mean([s["ncc_after"] for s in good])),
                          coarse_residual_um=[s["d_um"] for s in good], half_split_um=[s["half_diff_um"] for s in good],
                          alt_fits={k: v[1] for k, v in fits.items()}, **decompose(A_ref))
    rep["naive"] = dict(ncc_lowres=ncc(A_naive)[0])
    log(f"  refined ({chosen}, {len(good)} sites): fit RMS {qa['fit_rms_um']:.1f} um, LOO RMS {qa['loo_rms_um']:.1f} um (max {qa['loo_max_um']:.1f})")
    if qa["loo_rms_um"] > max_loo_fixed_vox * F.px_um:
        # every site matched locally, but no single matrix explains them together: the scroll changed shape between
        # scans (or sites locked on different wraps). A global transform would be wrong by about this much.
        zb = _band_fits(good, F.px_um)
        rep["refined"]["band_fits_um"] = zb
        rep["status"] = (f"FAILED: sites lock locally but disagree globally (LOO RMS {qa['loo_rms_um']:.0f} um > "
                         f"{max_loo_fixed_vox} fixed voxels = {max_loo_fixed_vox * F.px_um:.0f} um); likely non-rigid change between scans")
        log("  " + rep["status"]); log(f"  per-band similarity fits (moving z range -> RMS um): {zb}")
        json.dump(rep, open(os.path.join(outdir, "report.json"), "w"), indent=1, default=float)
        return rep
    pts = ncc.p_m[inF][:: max(1, inF.sum() // 20000)]
    stt = dict(rep=rep, A_ref=A_ref.tolist(), A_coarse=A_coarse.tolist(), A_naive=A_naive.tolist(), pts=pts.tolist(),
               q_in=q[inF][:: max(1, inF.sum() // 20000)].tolist(), qa=qa, chosen=chosen, n_good=len(good))
    json.dump(stt, open(state_f, "w"), default=float)
    del ncc
    return _finish(cat, sample, F, M, moving_id, fixed_id, outdir, stt, gt, transfer_segments, max_seg_write, log, T0)


def _band_fits(sites, px_um, n_per=4):
    """Similarity fits on consecutive groups of sites along the moving z axis: small numbers here with a large global
    error mean a smooth deformation (bend) rather than bad matches."""
    from .transform import umeyama
    ss = sorted(sites, key=lambda x: x["c_m"][0]); out = []
    for i in range(0, max(1, len(ss) - n_per + 1), 2):
        g = ss[i:i + n_per]
        if len(g) < 3:
            continue
        src = np.array([x["c_m"] for x in g]); dst = np.array([x["c_f"] for x in g])
        r = np.linalg.norm(apply(umeyama(src, dst), src) - dst, axis=1) * px_um
        out.append([[float(src[:, 0].min()), float(src[:, 0].max())], float(np.sqrt((r ** 2).mean()))])
    return out


def check_transform(F: Volume, M: Volume, A_m2f, outdir, n_sites=10, lowres_um=300.0, max_rms_fixed_vox=3.0, log=None):
    """Verify an EXISTING moving->fixed transform without fitting a new one: low-res NCC, then independent fine
    crops where the local best match is measured against where the transform puts it, plus a checkerboard."""
    os.makedirs(outdir, exist_ok=True)
    log = log or _log_to(os.path.join(outdir, "log.txt"))
    Fv, f_um, f_fac, f_off = F.lowres(lowres_um, log=log)
    Mv, m_um, m_fac, m_off = M.lowres(lowres_um, log=log)
    Fv, _ = coarse.main_component(Fv); Mv, _ = coarse.main_component(Mv)
    ncc = coarse.NCC3D(Fv, f_fac, f_off, Mv, m_fac, m_off)
    n0 = ncc(A_m2f)[0]
    log(f"  low-res NCC under the given transform: {n0:.3f}")
    sites = []
    for i, s in enumerate(fine.pick_sites(ncc, A_m2f, n_sites=n_sites)):
        r = fine.refine_site(F, M, A_m2f, s, log=log)
        if r is not None:
            sites.append(r); log(f"  site {i}: NCC {r['ncc_before']:.3f} -> {r['ncc_after']:.3f}  local offset {r['d_um']:.1f} um")
    good = [s for s in sites if s["ncc_after"] >= 0.3]
    off = np.array([s["d_um"] for s in good]) if good else np.array([np.inf])
    rms = float(np.sqrt(np.mean(off ** 2)))
    ok = len(good) >= 4 and n0 >= 0.3 and rms <= max_rms_fixed_vox * F.px_um
    rep = dict(ncc_lowres=n0, n_sites=len(sites), n_locked=len(good), offset_rms_um=rms, offset_median_um=float(np.median(off)),
               offset_rms_fixed_vox=rms / F.px_um, pass_rule=f">=4 locked sites, low-res NCC >= 0.3, offset RMS <= {max_rms_fixed_vox} fixed voxels",
               status="PASS" if ok else "FAIL", sites=sites)
    json.dump(rep, open(os.path.join(outdir, "check_report.json"), "w"), indent=1, default=float)
    log(f"  CHECK {rep['status']}: {len(good)}/{len(sites)} sites locked, offset RMS {rms:.1f} um ({rms / F.px_um:.2f} fixed voxels)")
    return rep


def _finish(cat, sample, F, M, moving_vid, fixed_vid, outdir, stt, gt, transfer_segments, max_seg_write, log, T0):
    rep = stt["rep"]; A_ref = np.array(stt["A_ref"]); A_coarse = np.array(stt["A_coarse"]); A_naive = np.array(stt["A_naive"])
    pts = np.array(stt["pts"]); qin = np.array(stt["q_in"]); qa = stt["qa"]; chosen = stt["chosen"]
    good = [None] * stt["n_good"]
    # ---------------- ground truth (only used AFTER the blind fit, for scoring)
    if gt and cat is not None:
        refs = published_revisions(cat, sample, moving_vid, fixed_vid)
        if refs:
            key = sorted(refs)[-1] if not any(k.startswith("volume_transforms") for k in refs) else [k for k in refs if k.startswith("volume_transforms")][0]
            Aref = refs[key]
            rep["ground_truth"] = dict(reference=key, all_revisions=list(refs))
            for name, A in (("naive", A_naive), ("coarse", A_coarse), ("refined", A_ref)):
                rep["ground_truth"][name] = compare(A, Aref, pts, F.px_um)
                rep["ground_truth"][name]["in_moving_vox_rms"] = rep["ground_truth"][name]["rms_um"] / M.px_um
            ks = list(refs)
            rep["ground_truth"]["between_official_revisions"] = {f"{a} vs {b}": compare(refs[a], refs[b], pts, F.px_um)
                                                                 for i, a in enumerate(ks) for b in ks[i + 1:]}
            g = rep["ground_truth"]
            log(f"  vs official ({key}): naive {g['naive']['rms_um']:.0f} um | coarse {g['coarse']['rms_um']:.1f} um | "
                f"refined {g['refined']['rms_um']:.1f} um RMS (max {g['refined']['max_um']:.1f}) = {g['refined']['in_moving_vox_rms']:.2f} moving vox")
            for k, v in g["between_official_revisions"].items():
                log(f"    official revisions {k}: {v['rms_um']:.1f} um RMS")

    # ---------------- official JSON (both directions)
    qa_out = dict(fit_rms_um=qa["fit_rms_um"], loo_rms_um=qa["loo_rms_um"], n_sites=len(good), model=chosen,
                  ncc_lowres=rep["refined"]["ncc_lowres"])
    vt = official_pair(moving_vid, fixed_vid, A_ref)
    json.dump(vt, open(os.path.join(outdir, "volume_transforms.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    json.dump(dict(sample=sample, from_volume_id=moving_vid, to_volume_id=fixed_vid, method="vesuvius-volume-align: blind FFT + 3D orientation search + NCC, fine-crop refinement",
                   **qa_out), open(os.path.join(outdir, "valign_qa.json"), "w"), indent=1, default=float)
    json.dump({"transformation_matrix": zyx_to_official(A_ref)}, open(os.path.join(outdir, f"transform_{moving_vid}-to-{fixed_vid}.json"), "w"), indent=1)
    json.dump({"transformation_matrix": zyx_to_official(np.linalg.inv(A_ref))}, open(os.path.join(outdir, f"transform_{fixed_vid}-to-{moving_vid}.json"), "w"), indent=1)

    # ---------------- checkerboard before/after
    try:
        zc = float(np.mean(rep["overlap"]["fixed_z_l0"]))
        pq = qin; cy, cx = np.median(pq[:, 1]), np.median(pq[:, 2])
        he = 0.5 * max(np.ptp(pq[:, 1]), np.ptp(pq[:, 2])) * 1.05
        view = max(F.px_um, 2 * he * F.px_um / 900)
        f0, m0, pxv = viz.resample_plane(F, M, A_naive, zc, view_um=view, centre_yx=(cy, cx), half_extent_l0=he)
        f1, m1, _ = viz.resample_plane(F, M, A_ref, zc, view_um=view, centre_yx=(cy, cx), half_extent_l0=he)
        hz = 4000.0 / F.px_um                       # 8 mm zoom at the fixed L0 resolution
        f2, m2, pxz = viz.resample_plane(F, M, A_ref, zc, view_um=F.px_um, centre_yx=(cy, cx + he * 0.4), half_extent_l0=hz, size=800)
        png = os.path.join(outdir, f"align_check_{sample}.png")
        viz.figure([viz.checker(f0, m0), viz.checker(f1, m1), viz.checker(f2, m2, n=10)],
                   ["BEFORE: naive (nominal scale, centres matched)", "AFTER: valign refined", "AFTER, 8 mm zoom"],
                   [pxv, pxv, pxz], png, header=f"{sample}: {moving_vid} ({M.px_um} um) onto {fixed_vid} ({F.px_um} um), fixed z={zc:.0f}; checkerboard of fixed/moving")
        # the zoom panel has a different pixel size: redraw its scale bar text in title only
        rep["checkerboard_png"] = os.path.basename(png)
        rep["checker_ncc_full_section"] = dict(before=fine._ncc(f0, m0), after=fine._ncc(f1, m1), zoom_after=fine._ncc(f2, m2))
        log(f"  checkerboard: {png}  section NCC before {rep['checker_ncc_full_section']['before']:.3f} after {rep['checker_ncc_full_section']['after']:.3f}")
    except Exception as e:                       # a figure must never kill the run
        log("  checkerboard failed:", repr(e))

    # ---------------- segments unlocked in the moving volume
    if transfer_segments and cat is not None:
        rep["segments"] = transfer_all(cat, sample, F, M, fixed_vid, moving_vid, A_ref, None, outdir, max_seg_write, log)
    rep["status"] = "OK"
    rep["minutes"] = (time.time() - T0) / 60
    json.dump(rep, open(os.path.join(outdir, "report.json"), "w"), indent=1, default=float)
    log(f"  done in {rep['minutes']:.1f} min")
    return rep


def transfer_all(cat, sample, F, M, fixed_vid, moving_vid, A_m2f, ncc, outdir, max_write, log):
    """Every segment on the fixed volume (or on any volume with a published transform to it) mapped into the
    moving volume; cm^2 inside the moving volume's tissue."""
    A_f2m = np.linalg.inv(A_m2f)
    Mlow_thr = None
    segs = cat.segments(sample)
    res = dict(n_total=len(segs), n_with_overlap=0, cm2_unlocked=0.0, cm2_total_considered=0.0, items=[])
    # tissue mask from the low-res moving copy held by the NCC object? It holds only points; resample from Level.
    Lm = M.levels[min(len(M.levels) - 1, M.level_for(150.0))]
    mask_cache = {}

    def mask_fn(P):
        v = Lm.sample(Lm.from_l0(P))
        return v > 20
    written = 0
    for s in segs:
        if not s["tifxyz"]:
            continue
        if s["volume_id"] == fixed_vid:
            A = A_f2m
        else:
            t = cat.published(sample, s["volume_id"], fixed_vid)
            if t is None:
                if s["volume_id"] == moving_vid:
                    continue
                res["items"].append(dict(id=s["id"], skipped="no published transform from its volume to the fixed volume")); continue
            A = A_f2m @ official_to_zyx(t["matrix"])
        try:
            X, Y, Z, meta = mesh.load_tifxyz(s["tifxyz"])
        except Exception as e:
            res["items"].append(dict(id=s["id"], error=repr(e))); continue
        st = 1.0 / float(meta.get("scale", [1, 1])[0] or 1)
        # tifxyz coordinates are voxels of the segment volume downscaled by `original_volume_downscale`
        ds = s.get("downscale", 1.0)
        if ds != 1:
            v0 = mesh.valid(X, Y, Z)
            X, Y, Z = (np.where(v0, a * ds, -1.0) for a in (X, Y, Z))
        Xm, Ym, Zm = mesh.transform(X, Y, Z, A)
        cov = mesh.coverage(Xm, Ym, Zm, M.shape, M.px_um, mask_fn=mask_fn)
        item = dict(id=s["id"], long_id=s["long_id"], source_volume=s["volume_id"], **cov)
        res["cm2_total_considered"] += cov["total_cm2"]
        if cov["inside_cm2"] > 0.01:
            res["n_with_overlap"] += 1; res["cm2_unlocked"] += cov["inside_cm2"]
            if written < max_write:
                d = os.path.abspath(os.path.join(outdir, "transferred_tifxyz", s["long_id"]))
                r0, r1 = cov["node_rows"]; c0, c1 = cov["node_cols"]
                Xc, Yc, Zc = mesh.crop(Xm, Ym, Zm, (r0, r1), (c0, c1))
                mesh.write_tifxyz(d, Xc, Yc, Zc, meta, extra=dict(valign=dict(source=s["tifxyz"], source_volume=s["volume_id"],
                                  target_volume=moving_vid, node_rows=[r0, r1], node_cols=[c0, c1])))
                # matrix from the ORIGINAL tifxyz coordinates (which are in voxels downscaled by `ds`) to target L0 voxels
                A_tif = A @ np.diag([ds, ds, ds, 1.0])
                json.dump({"transformation_matrix": zyx_to_official(A_tif), "note": f"source tifxyz coords (x{ds:g} = source volume L0) -> {moving_vid} L0 voxels, xyz rows"},
                          open(os.path.join(d, "transform_source_to_target.json"), "w"), indent=1)
                src_vol = F if s["volume_id"] == fixed_vid else Volume(cat.volume_url(sample, s["volume_id"]), cat.px_um(sample, s["volume_id"]))
                Xs, Ys, Zs = mesh.crop(X, Y, Z, (r0, r1), (c0, c1))
                try:
                    item["render_check"] = mesh.render_check(src_vol, M, Xs, Ys, Zs, Xc, Yc, Zc)
                except Exception as e:
                    item["render_check"] = dict(error=repr(e))
                item["written"] = os.path.relpath(d, outdir)
                item["vc_render"] = mesh.vc_render_commands(s["tifxyz"], d, os.path.join(d, "transform_source_to_target.json"),
                                                            cat.volume_url(sample, moving_vid), M.px_um, os.path.join(d, "render"))
                written += 1
        res["items"].append(item)
        log(f"  segment {s['long_id']}: {cov['inside_cm2']:.2f} of {cov['total_cm2']:.2f} cm2 inside {moving_vid}"
            + (f"  render-check NCC {item['render_check'].get('ncc', float('nan')):.3f}" if "render_check" in item else ""))
    log(f"  segments: {res['n_with_overlap']}/{res['n_total']} overlap, {res['cm2_unlocked']:.1f} cm2 unlocked")
    return res
