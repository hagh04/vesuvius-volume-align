# vesuvius-volume-align

**Carry existing segmentation work into new scans.** Many scrolls in the Vesuvius Challenge open data have been
scanned more than once, but the catalogue has no `volume_transforms` entry linking the scans, so meshes traced on
one scan cannot be rendered from the other. This tool finds the link from the image data alone, writes it in the
catalogue's own schema, and moves the existing `tifxyz` meshes across.

What it has produced so far (details and checks below):

| | |
|---|---|
| **Scan pairs newly linked** (no published matrix before) | PHerc0846A 2.4 ↔ 9.4 µm, PHerc0009B Mar 2026 2.4 ↔ 8.6 µm, PHercParis4 2023 two-part 7.9 µm scan |
| **Existing meshes carried into a newly linked scan** | **614 cm²**: 336 cm² on PHerc0009B (18 meshes) + 277 cm² on PHercParis4 (7 meshes). Render checks: all 7 PHercParis4 meshes (NCC 0.93–0.97) and 6 of the 18 PHerc0009B meshes (0.77–0.92) |
| **Accuracy where a published matrix exists** | 3.5 µm and 9.3 µm from the official matrix, within the spread between the team's own published revisions (13–17 µm) |
| **Refuses bad links** | PHerc1451 (scroll bent between scans) is reported FAILED, with no matrix written |

Inputs: OME-Zarr volumes (catalogue IDs, URLs or local paths). Outputs: a `volume_transforms` JSON in the exact
catalogue schema, an affine file for `vc_render_tifxyz --affine`, transferred `tifxyz` meshes, and a checkerboard
figure for visual checking.

A caveat on the 614 cm²: the PHerc0009B meshes could already be reached through a different export of the same
2.4 µm scan, which has a published matrix. Our link gives them a second, independently verified route; the
PHercParis4 meshes had no route at all before.

![PHercParis4 before/after](results/transforms/align_check_PHercParis4_20230206171837.png)

## What it does

Blind registration of two CT scans of the same Herculaneum scroll from the Vesuvius Challenge open data, for
example an older 8.6–9.4 µm scan and a newer 2.4 µm scan. Its outputs:

- The 3×4 matrix in the **exact catalogue `volume_transforms` schema**, in both directions.
- A `{"transformation_matrix": ...}` file that `vc_render_tifxyz --affine` reads.
- A before/after **checkerboard figure**.
- Optionally, every existing **tifxyz mesh carried into the new scan**, with its cm² inside the scan and a render check.

"Blind" means the tool reads only image data. It uses no stored matrix, no stage metadata and no hand-placed points.
Where a published matrix exists, it is used only **after** the fit, to score it.

The tool runs on a laptop CPU. It streams OME-Zarr chunks over HTTPS (or reads them from a local directory), writes
nothing to disk but its outputs, and peaks at about 1.3–1.7 GB of RAM (measured on an 8-core CPU-only Linux machine:
PHerc0846A in 12 min, the PHerc0841 check in 6 min).

## Install

```
pip install git+https://github.com/hagh04/vesuvius-volume-align
# or, from a clone:
pip install .                 # numpy, scipy, pillow, tifffile
pip install .[compressed]     # + numcodecs, for compressed zarr arrays
pip install .[test]           # + pytest
```

## Use

`--vol-a` is the scan to link (moving) and `--vol-b` is the reference (fixed). A volume is given either as
`SAMPLE:VOLUME_ID` from the open-data catalogue, or as an OME-Zarr URL or path plus its voxel size.

```
# align, write the a->b transform
vesuvius-align --vol-a PHerc0846A:20260319102732 --vol-b PHerc0846A:20250728152254 --out-transform 0846A.json

# any two OME-Zarr volumes (pixel sizes in um): URLs, s3://, file:// or local directories
vesuvius-align --vol-a https://host/scanA.zarr --px-a 2.4 --vol-b https://host/scanB.zarr --px-b 9.36 --out-transform t.json
vesuvius-align --vol-a /data/scanA.zarr --px-a 2.4 --vol-b /data/scanB.zarr --px-b 9.36 --out-transform t.json

# also carry every existing tifxyz mesh into the new scan
vesuvius-align --vol-a PHerc0009B:20260319104112 --vol-b PHerc0009B:20250521125136 --out-transform t.json --transfer-meshes

# verify an existing transform (yours or the catalogue's) without fitting anything
vesuvius-align --vol-a PHerc0841:20260319124803 --vol-b PHerc0841:20250821151531 --check-only t.json
```

- A local volume is the OME-Zarr directory (the one holding `.zattrs` and `0/`, `1/`, …); pointing at a single
  level such as `scan.zarr/0` also works, using that level only. Windows paths, relative paths and trailing slashes
  are fine.
- A mistyped `SAMPLE:VOLUME_ID` prints the valid volume IDs for that sample (`python -m valign list SAMPLE` shows
  them too) and exits with code 2.
- Exit code **0** means aligned, or check passed. Exit code **2** means it failed cleanly, and no transform is written.
- The output folder (`--out-dir`, by default next to the transform) holds:
  - `volume_transforms.json` (catalogue schema)
  - `valign_qa.json` (fit error, NCC, sites)
  - `report.json`
  - `align_check_<sample>.png`
  - with `--transfer-meshes`, `transferred_tifxyz/`
- Maintenance commands:
  - `python -m valign list SAMPLE`
  - `python -m valign bench --out runs`, the benchmark below
  - `python benchmark/make_table.py runs`

## Method

1. **Low resolution (~300 µm).**
   - Both scans are streamed slab by slab and block-averaged.
   - Only the largest connected tissue component is kept, which drops unmasked junk such as mounting hardware.
2. **Orientation search.**
   - **2D FFT search:** moving slices at 15%, 50% and 85% of the moving scan's height are each matched against every
     fixed slice, over 120 rotations × mirror. Several heights are needed for scans that share only one end.
   - **3D orientation grid:** a sweep over z direction × mirror × 24 rotations. It finds scans taken **upside down**
     relative to each other, which no single slice can reveal.
3. **3D NCC with staged Powell.** The fit runs translation first, then rotation, then the full 7-parameter similarity,
   so the scale cannot drift before the pose is right.
4. **Full-resolution sites.**
   - Ten cubes spread over the overlap are compared at level 0 of the fixed scan against the matching pyramid level
     of the moving scan.
   - Each cube gets 3D phase correlation followed by sub-voxel NCC refinement.
   - A half-cube split estimates each site's precision.
5. **Fit and QA.**
   - The site correspondences are fitted with a similarity and with a 12-parameter affine. The fit with the lower
     **leave-one-out** error is kept.
   - **Fail-clean rules:**
     - fewer than 4 sites locking at NCC ≥ 0.3 → FAILED
     - low-res NCC < 0.3 → FAILED
     - less than 5% of the tissue overlapping → FAILED
     - leave-one-out RMS above 4 fixed voxels (sites that lock locally but disagree globally, as in a scroll that bent
       between scans) → FAILED

   A failed run writes no transform.

## Validation against published matrices

These pairs already have official matrices. They were aligned blind, and only afterwards compared with the
published matrix. The error is the RMS displacement between the two matrices over the overlapping tissue, measured
in the fixed scan.

| pair | our fit vs official | official revisions vs each other | fit / LOO RMS | low-res NCC naive → ours |
|---|---|---|---|---|
| PHerc0841 2.403 → 9.366 µm | **9.3 µm** (≈1.0 fixed voxel) | r1 vs r2: 13.1 µm | 9.0 / 15.5 µm | 0.11 → 0.96 |
| PHerc0009B 2.401 → 8.64 µm | **3.5 µm** (≈0.4 fixed voxel) | r1 vs r2: 16.6 µm | 5.0 / 8.8 µm | 0.34 → 0.97 |

Our blind fits land within the spread between the team's own published revisions of these matrices. That is
consistent with a correct alignment. It **does not** show that we are more accurate than the official matrices:
nobody has the true matrix to score either against.

On PHerc0841, three existing meshes carried into the 2.403 µm scan give render-check NCC 0.95–0.96. The render check
compares the same mesh rendered from the old scan and from the newly linked one.

## New links (no published matrix)

| pair (moving → fixed) | result | fit / LOO RMS | sites locked | low-res NCC naive → ours | checkerboard section NCC | existing meshes carried in | render check |
|---|---|---|---|---|---|---|---|
| PHerc0846A 2.403 → 9.362 µm | **aligned** | 3.8 / 6.4 µm | 10/10 | 0.06 → 0.85 | see figure | none exist yet | — |
| PHerc0009B 2.401 µm (Mar 2026 export) → 8.64 µm | **aligned** | 4.9 / 8.5 µm | 10/10 | 0.35 → 0.97 | see figure | 18 of 19, **336 cm²** | 0.77–0.92 |
| PHercParis4 7.91 µm (2023-02-06) → 7.91 µm (2023-02-05) | **aligned**: scanned in two parts, 29 mm end overlap | 4.2 / 7.4 µm | 10/10 | 0.05 → 0.96 | −0.004 → 0.961 | 7 of 11, **277 cm²** | 0.93–0.97 |
| PHerc1451 2.399 → 8.64 µm | **FAILED**: scroll bent between scans | 143 / 193 µm | 10/10 locally | 0.05 → 0.91 (coarse) | 0.05 → 0.39 | none exist | — |

PHerc0009B March 2026 has an independent cross-check:
- Our blind fit is within **3.6 µm** of the official matrix published for the other export of the same scan.
- Two independent blind runs, one per export, agree with each other to **0.6 µm**.

**PHerc1451** is the failure the tool is built to report rather than hide:
- The 2.4 µm scan is upside down relative to the 8.64 µm scan. The 3D orientation grid finds the flip.
- All ten full-resolution sites lock at NCC 0.92–0.97, with 4–11 µm precision.
- But the sites disagree with each other: the residuals bow smoothly along the scroll's 108 mm height.
- Fitted to about 25 mm bands of height separately, the sites agree to 5–8 µm (one band 40 µm).

The scroll changed shape between the two scans, and no single matrix can link them. The tool reports FAILED and writes no transform.

**PHercParis4, 2023 pair:**
- The two scans share only one end. The search at mid-height alone fails on this, so templates are tried at several heights.
- The 71 meshes traced on the 2026 2.4 µm scan reach the 2023 moving scan only through the published 2026→2023 matrix. Their cm² are **not** counted above.
- In the region those meshes cover, our link alone still checks at 0.94–0.95.
- The published 2026→2023 link alone checks at 0.72. Chained with ours, it reaches only 0.23–0.49.

Paris4's two 45.5 µm scans also align (2.0 / 3.3 µm LOO). They are left out here: that pair was already nearly in register, and 45 µm is too coarse for ink work.

The PHerc0846A and PHerc0009B transforms were produced by the pre-release version of this code. It used the same fit but searched only one template height and had no global-consistency rule. Both runs pass the release rules.

Each figure below shows a checkerboard of fixed and moving tiles:
- **Left:** naive placement (nominal scale, centres matched).
- **Middle:** after alignment.
- **Right:** an 8 mm full-resolution zoom.

After alignment, the papyrus sheets run continuously across the tile seams. The seams remain visible only as small
brightness steps, because the two scanners' contrast differs.

**PHerc0846A** (2.403 µm onto 9.362 µm)

![PHerc0846A](results/transforms/align_check_PHerc0846A_20260319102732.png)

**PHerc0009B** (March 2026 2.401 µm onto 8.64 µm)

![PHerc0009B](results/transforms/align_check_PHerc0009B_20260319104112.png)

**PHercParis4** (2023 scan in two parts, 7.91 µm)

![PHercParis4](results/transforms/align_check_PHercParis4_20230206171837.png)

The transforms are in `results/transforms/`:
- `*.volume_transforms.json` is the catalogue schema, with both directions.
- `*.qa.json` holds the fit statistics and mesh coverage.

The validation pairs are in `results/validation/`:

**PHerc0841** (2.403 µm onto 9.366 µm, published matrix exists, used only for scoring)

![PHerc0841](results/validation/align_check_PHerc0841_20260319124803.png)

**PHerc0009B** (2.401 µm onto 8.64 µm, published matrix exists, used only for scoring)

![PHerc0009B validation](results/validation/align_check_PHerc0009B_20250820154339.png)

## Tests

```
pytest            # 27 tests, ~11 min on a laptop CPU
```

- **Synthetic scroll phantoms:**
  - recovery of an upside-down scan, a mirrored scan, both together, and a 0.5× scale, each with arbitrary
    rotation, to < 1 voxel
  - a two-part scan sharing only one end (the mid-height-only search is asserted to fail on it)
  - clean refusal of an unrelated volume
  - removal of detached junk
- **Schema round-trips** against the catalogue format.
- A bent scroll rejected by the global-consistency rule.
- Umeyama / affine / leave-one-out fits.
- Mesh area and coverage.
- CLI parsing, local OME-Zarr directories end to end (Windows/POSIX/file:// paths, single-level arrays) and the
  friendly errors for mistyped IDs and missing paths.

## Limits

- The output is one global similarity or affine. Where a scroll deformed between scans (PHerc1451), the tool refuses
  rather than writing a matrix that is wrong by about 150 µm. Piecewise, per-height-band transforms would be the next
  step, but they do not fit the catalogue's one-matrix schema.
- The two scans must share real tissue. Pairs that do not are reported as FAILED and never forced.
- The tool needs uint8 OME-Zarr v2, which is what the open-data bucket serves. A zarr v3 store is reported as
  such rather than failing obscurely.

## Changelog

- **0.1.1**
  - Local OME-Zarr directories now work as `--vol-a/--vol-b`; before, only web addresses did. `file://` URLs,
    `s3://` URLs, single-level arrays and OME-Zarr `multiscales` dataset paths are also handled.
  - A mistyped sample or volume ID gives a one-line error listing the valid IDs instead of a Python traceback, and so
    do a missing path, a missing `--px-a/--px-b` and a missing `--check-only` file.
  - The RAM figure is corrected to the measured 1.3–1.7 GB peak. The old "under 1 GB" claim was wrong.
  - New tests run the CLI end to end on local OME-Zarr directories and check the error messages.
  - Thanks to **jamiejmann** for testing 0.1.0 on a CPU-only Linux machine, independently reproducing the PHerc0846A
    and PHerc0841 numbers, and reporting both bugs.
- **0.1.0**: first release.

## License

MIT, see `LICENSE`.
