"""Turn finished benchmark runs into the release artefacts: catalogue-schema volume_transforms JSON + QA sidecar
+ checkerboard PNG per verified pair.  usage: python benchmark/export_results.py RUNS_DIR OUT_DIR RUN_NAME..."""
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from valign.transform import official_pair  # noqa: E402


def export(run_dir, out_dir):
    rep = json.load(open(os.path.join(run_dir, "report.json")))
    if rep.get("status") != "OK":
        raise SystemExit(f"{run_dir}: not OK ({rep.get('status')}), refusing to export")
    st = json.load(open(os.path.join(run_dir, "state.json")))
    A = np.array(st["A_ref"]); s, a, b = rep["sample"], rep["moving"], rep["fixed"]
    os.makedirs(out_dir, exist_ok=True)
    base = f"{s}_{a}-to-{b}"
    json.dump(official_pair(a, b, A), open(os.path.join(out_dir, base + ".volume_transforms.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    r = rep["refined"]; seg = rep.get("segments") or {}
    qa = dict(sample=s, from_volume_id=a, to_volume_id=b, px_from_um=rep["px_moving_um"], px_to_um=rep["px_fixed_um"],
              model=r["model"], n_sites=r["n_sites"], fit_rms_um=r["fit_rms_um"], loo_rms_um=r["loo_rms_um"],
              loo_max_um=r["loo_max_um"], site_ncc_mean=r["site_ncc_mean"], ncc_lowres_naive=rep["naive"]["ncc_lowres"],
              ncc_lowres_refined=r["ncc_lowres"], scale=r["scale"], det_sign=r["det_sign"],
              checker_section_ncc=rep.get("checker_ncc_full_section"),
              segments_overlapping=seg.get("n_with_overlap"), segments_total=seg.get("n_total"),
              mesh_cm2_inside=seg.get("cm2_unlocked"),
              render_check_ncc=[i["render_check"].get("ncc") for i in seg.get("items", []) if isinstance(i.get("render_check"), dict) and "ncc" in i["render_check"]],
              ground_truth=({k: rep["ground_truth"][k] for k in ("reference", "refined")} | {"official_revisions_disagree_um": {k: v["rms_um"] for k, v in rep["ground_truth"]["between_official_revisions"].items()}}) if "ground_truth" in rep else None)
    json.dump(qa, open(os.path.join(out_dir, base + ".qa.json"), "w"), indent=1, default=float)
    png = os.path.join(run_dir, rep.get("checkerboard_png") or "")
    if os.path.isfile(png):
        shutil.copy(png, os.path.join(out_dir, f"align_check_{s}_{a}.png"))
    print("exported", base)


if __name__ == "__main__":
    runs, out = sys.argv[1], sys.argv[2]
    for name in sys.argv[3:]:
        export(os.path.join(runs, name), out)
