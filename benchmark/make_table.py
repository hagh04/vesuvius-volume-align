"""Collect runs/*/report.json into one benchmark table (Markdown + JSON)."""
import glob
import json
import os
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "runs"
rows = []
for f in sorted(glob.glob(os.path.join(root, "*", "report.json"))):
    r = json.load(open(f))
    name = os.path.basename(os.path.dirname(f))
    g = r.get("ground_truth") or {}
    ref = r.get("refined") or {}
    seg = r.get("segments") or {}
    ov = r.get("overlap") or {}
    rc = [i["render_check"]["ncc"] for i in seg.get("items", []) if isinstance(i.get("render_check"), dict) and "ncc" in i["render_check"]]
    rows.append(dict(
        run=name, sample=r["sample"], pair=f"{r['moving']} ({r['px_moving_um']} um) -> {r['fixed']} ({r['px_fixed_um']} um)",
        status=r.get("status"),
        ncc_naive=(r.get("naive") or {}).get("ncc_lowres"), ncc_coarse=(r.get("coarse") or {}).get("ncc_lowres"),
        ncc_refined=ref.get("ncc_lowres"), site_ncc=ref.get("site_ncc_mean"),
        coarse_residual_um_median=(sorted(ref.get("coarse_residual_um", [float("nan")]))[len(ref.get("coarse_residual_um", [0])) // 2] if ref else None),
        fit_rms_um=ref.get("fit_rms_um"), loo_rms_um=ref.get("loo_rms_um"), loo_max_um=ref.get("loo_max_um"),
        model=ref.get("model"), n_sites=ref.get("n_sites"), scale=ref.get("scale"), det_sign=ref.get("det_sign"),
        overlap_fixed_z=ov.get("fixed_z_l0"), overlap_frac=ov.get("frac_moving_tissue_inside_fixed"),
        gt_naive_um=(g.get("naive") or {}).get("rms_um"), gt_coarse_um=(g.get("coarse") or {}).get("rms_um"),
        gt_refined_um=(g.get("refined") or {}).get("rms_um"), gt_refined_max_um=(g.get("refined") or {}).get("max_um"),
        gt_refined_moving_vox=(g.get("refined") or {}).get("in_moving_vox_rms"),
        gt_official_rev_spread_um=min([v["rms_um"] for v in (g.get("between_official_revisions") or {}).values() if v["rms_um"] > 1e-3] or [None]) if g else None,
        checker_ncc=r.get("checker_ncc_full_section"), segments_overlapping=seg.get("n_with_overlap"), segments_total=seg.get("n_total"),
        cm2_unlocked=seg.get("cm2_unlocked"), render_check_ncc=rc, minutes=r.get("minutes"), png=r.get("checkerboard_png")))
json.dump(rows, open(os.path.join(root, "benchmark_table.json"), "w"), indent=1, default=float)


def f(x, d=1):
    return "-" if x is None else (f"{x:.{d}f}" if isinstance(x, (int, float)) else str(x))


md = ["| run | status | NCC naive / coarse / refined | coarse resid. (um, median) | fit RMS / LOO RMS (um) | vs OFFICIAL naive / coarse / refined (um RMS) | official r1 vs r2 (um) | overlap z (fixed L0) | segments overlapping | cm2 unlocked | mesh render-check NCC |",
      "|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    md.append(f"| {r['run']} | {r['status']} | {f(r['ncc_naive'], 3)} / {f(r['ncc_coarse'], 3)} / {f(r['ncc_refined'], 3)} | {f(r['coarse_residual_um_median'])} | "
              f"{f(r['fit_rms_um'])} / {f(r['loo_rms_um'])} | {f(r['gt_naive_um'], 0)} / {f(r['gt_coarse_um'])} / {f(r['gt_refined_um'])} | {f(r['gt_official_rev_spread_um'])} | "
              f"{[round(z) for z in r['overlap_fixed_z']] if r['overlap_fixed_z'] else '-'} | {f(r['segments_overlapping'], 0)}/{f(r['segments_total'], 0)} | {f(r['cm2_unlocked'], 2)} | "
              f"{', '.join(f'{x:.2f}' for x in r['render_check_ncc']) or '-'} |")
open(os.path.join(root, "benchmark_table.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md))
