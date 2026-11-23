# FaceBlur v4 labels — report (labels agent)

Date: 2026-11-22 (evening, PKT). Project dir: `~/workspace/faceblur-model/`.
Goal: `goal_e87805867549`. All work CPU-only, 0 GPU hours. No Kaggle 429s.

## Deliverables (both PRIVATE, byte-exact verified)

| Dataset | Slug | Version | Files | Bytes | Verified |
|---|---|---|---|---|---|
| **Labels** (train.json + val.json + README.md + stats.json) | `zainislamicstudio/faceblur-v4-person-upper-labels` | **v2** | 4 | 90,306,574 | files True, bytes diff 0 |
| **New images** (35,322 MIAP images + new_labels.json) | `zainislamicstudio/faceblur-v4-person-images` | v1 | 9 | 2,350,534,656 | files True, bytes diff 0 |

- Labels v1 was created, then v2 re-uploaded to correct the eye-check
  verdict tallies in stats.json/README (train.json/val.json identical).
- First v1 create attempt 400'd transiently on CreateDataset (after README
  uploaded); immediate retry succeeded. No 429 anywhere in this task.

## Final counts (measured)

- **Total: 60,739 images, 278,785 boxes**, single class `person-upper`
- **Train: 58,739 images, 269,761 boxes** (mean 4.59 boxes/image, max 133)
- **Val: 2,000 images, 9,024 boxes** — held out, disjoint (0 overlap),
  mixed sources, stratified by image source, seed 44
- Train by source: oid 6,593 / miap 17,987 / miap_new 34,159
- Val by source: oid 224 / miap 613 / miap_new 1,163
- Boxes by label source: miap 270,802 / oid 7,983
- frac 0.50 (truncated) 182,676 / 0.35 96,109 total (train 176,797 /
  92,964; val 5,879 / 3,145); face-anchored: 65,134 boxes total
  (train 63,072, val 2,062)
- Independent re-check of the upload files: 0 out-of-bounds boxes, min box
  dim at 384 input exactly 8.0 px, 0 train images with 0 boxes.

## The key finding: OID Person boxes mostly DON'T exist for the v1 images

The task assumed OID V7 Person boxes (`/m/01g317`) for the v1 40,000
images. Measured (kernel v1, full 14.6M-row scan, 1.03M Person rows):

- **Only 5,162 / 40,000 v1 images have ANY OID Person box** (12,124 boxes).
  Open Images annotates each image for only some classes — a
  face-annotated image usually has no Person box.
- The two existing image sets therefore yield only **22,645 usable
  images** (4,045 OID + 18,600 MIAP), not ~60,000.

Fix (kept the ~58k train target, still license-cleared, still 0 GPU):

1. **MIAP rescue (local, 31 s):** 3,382 v1 images are in the MIAP train
   set; MIAP boxes are exhaustive, so those images get MIAP-derived boxes
   (preferred over OID where both exist): **3,129 images, 12,883 boxes** —
   2,772 newly added, 357 replaced.
2. **Fresh MIAP images (CPU kernels):** sampled 37,500 from the 46,618
   MIAP train images not in v1/additions; downloaded 37,500 (0 failed);
   kept **35,322 images, 179,875 boxes** (2.29 GB) in the new dataset
   `faceblur-v4-person-images` (see its README for the same rule).
3. Merged + re-split (seed 44, stratified): **60,739 images** total.

**Training-kernel consequence (for the coordinator / train-prep agent):**
training now needs THREE image datasets, not two:
`faceblur-oid-face-train` + `faceblur-v3-data-additions` +
`faceblur-v4-person-images`. `file_name` is `<oid_image_id>.jpg` in all
three; image `source` field in train.json/val.json says which one
(`oid` / `miap` / `miap_new`). Note the train set is MIAP-heavy
(88.8% of train images are MIAP-sourced) — people-dense by construction,
which matches the blur task, but it is a distribution shift vs v1's
OID-only set.

## Sources (all license-cleared for TRAIN)

- OID V7 train Person boxes (`/m/01g317`, resolved from the official class
  descriptions and asserted) from `oidv6-train-annotations-bbox.csv`
  (V7 reuses V6 train boxes) — annotations CC BY 4.0, images CC BY 2.0.
- MIAP exhaustive person boxes from
  `open_images_extended_miap_boxes_train.csv` — CC BY 4.0.
- OID Human-face boxes (`/m/0dzct`) for the same images, used ONLY as
  anchors for the upper-part rule (real OID labels, not teacher labels).
  Only 3,465/37,500 fresh-MIAP images have OID face boxes, so most
  fresh boxes use the pure fraction rule.
- MIAP GenderPresentation / AgePresentation columns were NEVER read.
- NO teacher labels, NO WIDER FACE (eval-only), NO vlog clips, NO street
  videos. No FairFace (not needed — person boxes, not crops).

## Upper-part rule — EXACT, v1.1 (final)

From each person box P (pixels). F = OID Human-face boxes whose CENTER
falls inside P (if any).

```
x_min = P.x_min
x_max = P.x_max                      # no width expansion: shoulders already
                                     # span the body width; expansion would
                                     # merge adjacent people in crowds
y_min = P.y_min
frac  = 0.50 if P.is_truncated else 0.35
y_max = P.y_min + frac * P.height
if F:
    y_max = max(y_max, max(F.y_max) + 0.5 * max(F.height))
    y_min = min(y_min, min(F.y_min) - 0.25 * (that face's height))   # v1.1
    y_min = max(y_min, 0)
y_max = min(y_max, P.y_max)
```

- v1.0 had no top anchor; the eye-check found a face cut off at the top
  (person box starting below the head) → v1.1 added the `y_min` extension.
  Face fully-inside coverage rose 89.59% → 91.78% (+1,533 faces);
  face-center-inside 95.19% → 95.32% (kernel-set check, 70,164 faces).
- Rationale: top 35% of a full-body box covers head + shoulders + upper
  chest; 50% for truncated boxes (waist-up: the visible box is mostly
  upper body already). The face anchors guarantee the head is covered
  with a shoulder margin below the chin and a hair margin above.
  Err bigger throughout (over-blur = success).

## Filters — decisions (all documented, all counted)

| Flag | Decision | Reason |
|---|---|---|
| IsDepiction / IsDepictionOf | **DROP** (20,972) | Pictures of people (posters, screens, statues) are not real people to blur |
| IsGroupOf | **KEEP** (5,925 kept) | A group's upper part is the heads of the group; blurring it is correct |
| IsOccluded | **KEEP** (86,953 kept) | Occlusion doesn't remove the need to blur the visible upper part |
| IsTruncated | **KEEP**, frac 0.50 (183,026 kept) | Bottom-truncated (waist-up) persons have a larger upper fraction |
| IsInsideOf | **KEEP** (144 kept) | A person inside another object (e.g. a car) is still a person |
| Degenerate (<8 px at 384 input) | **DROP** (32,218) | Below the recognizable-face scope; unlearnable at train resolution |
| Exact-duplicate upper boxes | **DROP** (46) | Same rounded coords |
| Images with 0 valid boxes | **DROP** (4,948) | Person boxes present but all depiction/degenerate |
| Images with NO person box | **DROP** (34,838) | Almost all v1 images — the OID partial-annotation gap (see above) |

Totals: 332,789 person boxes processed (incl. ~1,500 double-counted
rescue replacements); kept upper boxes 278,785 (arithmetic closes:
332,789 − 20,972 depiction − 32,218 degenerate − 46 dup − 768 replaced
kernel boxes = 278,785).

## Eye-check (mandatory, BEFORE training) — all renders inspected by me

Legend: red thick = upper-part label, blue thin = source person box,
green thin = OID face box (reference only).

### Round 1 — rule v1.0, existing 22,645-image set
29 renders, 202 boxes, `data/v4-eye-check/`.
**24 GOOD, 4 PARTIAL, 1 BAD. Precision 198/202 = 98.0%.**

| Render | Boxes | Verdict |
|---|---|---|
| fullbody_0428488bc8d3eedc | 1 | GOOD |
| fullbody_0958a9396e7543f1 | 1 | GOOD |
| fullbody_0d13cd8c2540fbb3 | 1 | GOOD |
| fullbody_a494d1589cd79401 | 1 | GOOD |
| waistup_17943b5c499e7423 | 1 | GOOD |
| waistup_31123a68742bbd71 | 10 | GOOD |
| waistup_9e9db168a4d73521 | 5 | GOOD |
| waistup_ec1e79791f041f0a | 31 | GOOD (dense carnival) |
| crowd_2337bbab29fcb4f1 | 24 | GOOD |
| crowd_48c9f073c281e22d | 13 | GOOD |
| crowd_77f8b2fa3bb59257 | 18 | GOOD |
| crowd_a1e5bde56d5ad338 | 9 | GOOD (1 small box uncertain, likely a person behind) |
| small_4efd19497a79441f | 3 | GOOD |
| small_7d791de56608c080 | 22 | GOOD |
| small_b4ee20c424428f43 | 4 | PARTIAL — 3 boxes on a framed photo (depictions; source flag miss) |
| small_e59b716d680cba9c | 8 | GOOD |
| occluded_28c93c0d69fc183a | 1 | GOOD |
| occluded_c2caca4ad2147b9e | 6 | GOOD |
| occluded_eab759f434422783 | 2 | GOOD |
| occluded_fc0b68337041de3e | 1 | GOOD |
| anchored_5327ca940d42e912 | 1 | PARTIAL — man lying horizontal; box oversized (torso+dog) but face covered via anchor |
| anchored_b43ce9c274ca8fcc | 1 | GOOD |
| anchored_dde69bd65d17f1be | 1 | GOOD |
| group_04246420df009184 | 5 | PARTIAL — photo rotated 90°; 2 long boxes oversized, faces covered |
| group_07a86d36bf41decc | 6 | GOOD (group box over balcony crowd) |
| random_2237182e8a81fcfe | 10 | GOOD |
| random_807dd3ede8a2c407 | 1 | **BAD — face top cut off** (person box starts below the helmet). Fix: v1.1 top anchor; re-render `v2verify_807dd3ede8a2c407.jpg` confirms the face is now fully inside |
| random_ac1d77983a56fb03 | 14 | GOOD |
| random_dba23ad4bfe21eb6 | 1 | PARTIAL — 1 giant group box over the whole crowd (all faces covered; weak localization signal, accepted) |

Incorrect boxes in round 1: 4 (1 cut-off face + 3 framed-photo depictions).

### Round 2 — rule v1.1, merged 60,739-image set
29 renders, 213 boxes, `data/v4-eye-check-final/` (incl. 13 fresh-MIAP images).
**23 GOOD, 5 PARTIAL, 1 BAD. Precision 206/213 = 96.7%.**

| Render | Boxes | Verdict |
|---|---|---|
| fullbody_03037ee9dd4a5cc5 | 3 | GOOD |
| fullbody_4e51f51e787a507c | 1 | GOOD |
| fullbody_5582cb5a38673fc5 | 1 | **BAD — legs-only box on sky** (person reclining, head out of frame; nothing recognizable to blur, yet a box is emitted) |
| fullbody_873f6639cc96badd | 1 | GOOD |
| anchored_5ab000a96d0cea2e | 1 | GOOD |
| anchored_b4ac549a64ac2e14 | 2 | GOOD |
| anchored_cbea6a90486c2be7 | 2 | GOOD |
| crowd_32358918b8f64990 | 8 | GOOD |
| crowd_503dd1c4f0b568e4 | 11 | GOOD |
| crowd_91143a743cb9e25c | 9 | GOOD |
| crowd_d22ebdcb88cb3d7f | 28 | GOOD |
| group_62c82ac5904a3e87 | 18 | GOOD |
| group_7f25c8a2f38af8fa | 15 | GOOD |
| occluded_3a056936f67f2fd5 | 2 | GOOD |
| occluded_9a792578612e7954 | 4 | PARTIAL — 1 box on a TV screen (depiction; source flag miss) |
| occluded_ae348bc7d00ecabe | 1 | PARTIAL — vintage photo behind a grille (depiction; source flag miss) |
| occluded_f2f66486105487d4 | 2 | GOOD (elaborate costume) |
| random_4f524d2911abd1d1 | 9 | GOOD |
| random_6d71134ed05166c0 | 2 | PARTIAL — 1 box on a projected silhouette (depiction; source flag miss) |
| random_bed4eebd0a3c9626 | 5 | GOOD |
| random_e1c56e0f59c65ac4 | 9 | GOOD (costumed stormtrooper = real person, correct to blur) |
| small_2b643530b8f71e1d | 3 | PARTIAL — poster + display boxes (depictions; source flag miss) |
| small_328d3e26f0afd126 | 5 | GOOD |
| small_5ad9a1c580a4cdc8 | 7 | GOOD |
| small_6d84918fbe8349cf | 25 | GOOD (leaning cyclists) |
| waistup_2e9bfe34d54af468 | 9 | GOOD |
| waistup_60efbf4b330f7e27 | 2 | GOOD |
| waistup_6173c14b2c7f02ad | 13 | PARTIAL — 1 box on a protest sign instead of the head (raised arms extend the person box top above the head; no OID face box existed to anchor it) |
| waistup_90179ce5dab43b63 | 15 | GOOD (foreground bottom-edge heads unboxed — source recall gap, not a rule error) |

Incorrect boxes in round 2: 7 (1 sky + 1 sign + 5 depictions).
Combined precision over both rounds: **404/415 = 97.3%**.

### Why no further rule change
The remaining errors are all **source-annotation limits**, not rule errors:
depiction flags missing in OID/MIAP (~1% of boxes), head out of frame
(legs-only), and raised-arms boxes with no face box to anchor. No geometric
filter separates these from good boxes without also dropping valid ones
(back-view heads have no face box either; group boxes are legitimately
wide). The v1.1 rule is accepted as final.

## Verification evidence

- Kernel `faceblur-v4-labels-prep` v2 log: 14.6M OID rows scanned, 1.03M
  Person rows, 5,162 v1 images with Person boxes; MIAP 0.37M rows, 20,000
  images; split asserts (disjoint, in-bounds) passed.
- B1 log: fresh pool 46,618; 37,500 downloads, 0 failed; 35,322 kept.
- B2 log: zip 35,322 entries, testzip clean, 2,292,182,869 B.
- Local zip check: entries 35,322, testzip None; split parts md5 match
  the original zip (`00a73dc021d18959390abc4544b68fd4`).
- Merge asserts: 0 train/val overlap, 0 out-of-bounds boxes.
- Kaggle verification (`verify_kaggle_dataset.py`): both datasets files
  True, bytes diff 0 (see table above).
- Both datasets created with `"private": true`; create output confirmed
  "Your private Dataset is being created" for both.

## Build stages (all CPU, 0 GPU)

| Stage | What | Time |
|---|---|---|
| `faceblur-v4-labels-prep` v1 | OID+MIAP boxes for existing 60k, rule v1.0 | 103 s |
| Eye-check round 1 | 29 renders, all inspected | — |
| `faceblur-v4-labels-prep` v2 | Same, rule v1.1 (top anchor) | 94 s |
| `v4_rescue_miap.py` (local) | MIAP boxes for 3,382 v1 images | 31 s |
| `faceblur-v4-new-miap-prep` v1 | 37.5k fresh MIAP images + labels | 651 s |
| `faceblur-v4-new-miap-zip` v1 | Single images.zip | 3,853 s |
| `v4_merge.py` (local) | Merge + stratified split | 57 s |
| Eye-check round 2 | 29 renders, all inspected | — |
| Uploads | Images 2.35 GB (~14 min) + labels v1/v2 | — |

Kernels: `kaggle/v4-labels-prep/`, `kaggle/v4-new-miap-prep/`,
`kaggle/v4-new-miap-zip/`. Scripts: `data/v4_labels_prep.py`,
`data/v4_new_miap_prep.py`, `data/v4_new_miap_zip.py`,
`data/v4_rescue_miap.py`, `data/v4_merge.py`,
`data/v4_build_stats.py`, `data/render_v4_eye_check.py`.

## Notes for training (coordinator)

- Train images 58,739 → at batch 32, 1,835 steps/epoch (vs the 1,812
  assumed for 58k — negligible difference; 8 epochs ≈ 2.56 h at the
  measured 0.63 s/step).
- Val (2,000, upper-part boxes) is the best.pt selection set — WIDER
  mAP is NOT the headline for v4 (see STATUS.md v4 eval plan).
- `frac` is 0.50 for ~65% of boxes (MIAP marks IsTruncated liberally);
  upper boxes are therefore on the generous side by design.
- Group boxes (5,898 kept in the final set, 2.1%) include a few very
  large boxes (whole crowds); the max-box filter (60% frame) in eval/tracker will filter
  predictions of that size, but they are valid GT for blur purposes.
- Local bulk (2.29 GB zip + parts) deleted after verification; JSONs,
  renders, scripts, logs kept in `data/`.
