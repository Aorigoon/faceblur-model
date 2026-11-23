# FaceBlur v5 crowd labels — report (labels agent)

Date: 2026-11-23 (morning, PKT). Project dir: `~/workspace/faceblur-model/`.
Goal: `goal_e87805867549`. All work CPU-only, 0 GPU hours.

## Deliverables (both PRIVATE, byte-exact verified)

| Dataset | Slug | Version | Files | Bytes | Verified |
|---|---|---|---|---|---|
| **Labels** (train.json + stats.json + README.md) | `zainislamicstudio/faceblur-v5-crowd-labels` | **v1** | 3 | 49,525,808 | files True, bytes diff 0 |
| **Images** (18,590 crowd images + new_labels.json) | `zainislamicstudio/faceblur-v5-crowd-images` | v1 | 8 | 1,424,070,261 | files True, bytes diff 0 |

- Also live (no labels, still valid): `zainislamicstudio/faceblur-v5-crowd-candidates`
  v1 — candidates.json (20,734 IDs) + selection_stats.json, 1,021,969 bytes,
  byte-exact verified.
- The v1.1-rule labels built first (kernel C1, 246,278 boxes) were
  DISCARDED after Zain's rule change and NEVER uploaded as a dataset.
  Only the v2.0 labels below ship.

## Final counts (measured)

- **Total: 18,590 images, 161,112 boxes**, single class `person-upper`
- **All TRAIN** (no crowd val — v5 training uses v4's val.json, 2,000 imgs)
- Mean 8.67 boxes/image (crowd-dense by construction, vs v4's 4.59)
- By pool: miap_fresh 3,407 imgs / 27,658 boxes; oid_fresh 15,183 imgs /
  133,454 boxes
- Face-anchored: 5,509 boxes (3.4%); frac 0.28 (truncated) vs 0.20
  (full-body) for the rest
- Kept by flag: group 8,334 / occluded 95,789 / truncated 42,947 /
  inside 21
- Overlap vs v4 train.json + val.json (60,739 images): **0** (asserted at
  selection and re-asserted at labeling). 0 out-of-bounds boxes.

## Why v5 exists

V4 (person-upper-part, best val mAP@0.5 0.5306 @ep47) is still NOT
shippable: TRUE flicker 0.0309 at the best tracker config (10fps, 2.0s
grace + freeze + reid_last_det @0.15); faces flash unblurred in all 4
vlog clips. The tracker is squeezed dry (GRACE-FIX-REPORT.md §6) — the
remaining problem is **detection dropouts >2s in dense crowds**. V5
training resumes from v4 best.pt after the Kaggle GPU refresh on 28 Nov
(30 h) and mixes this crowd-dense data with the v4 train set.

## Selection (crowd-dense, local, exact criterion)

Sources downloaded locally to `data/v5-tmp/`: MIAP train boxes CSV
(37,065,903 B), MIAP train list (70,000 images), OID V7 train bbox CSV
`oidv6-train-annotations-bbox.csv` (2,258,447,590 B, 14,610,229 rows),
class descriptions (Person `/m/01g317`, Human face `/m/0dzct` asserted).

| Pool | Criterion | Selected |
|---|---|---|
| MIAP fresh | Remaining MIAP train images (pool 11,296) with **>= 5 MIAP person boxes** (MIAP boxes are exhaustive, so >= 5 = truly 5+ people) | 3,774 |
| OID fresh | OID V7 train images NOT in MIAP train / v1 40k / v3 additions / v4 train+val, with **>= 12 OID Person boxes** (OID annotation is partial, so >= 12 = genuinely dense; top 7.6% of the 222,080-image fresh-OID pool with >= 1 Person box, 933,455 Person boxes total) | 16,960 |
| V1 leftovers | v1 40k images not in v4, >= 5 Person boxes | 106 selected, **0 kept** |

**Total: 20,734 kernel candidates (3,774 MIAP + 16,960 OID).**

**V1 leftovers contributed 0 images by construction:** they are exactly
the images v4 already rejected — 893/905 Person boxes (98.7%) are
`IsDepiction=1` in the source data (overall leftover depiction rate
99.0%). The fresh-OID pool is healthy by contrast (8.1% depiction;
15,736/16,960 candidates keep >= 5 non-depiction boxes; 812 keep 0).

## The rule change (Zain, 23 Nov 09:34) — v1.1 built, then discarded

The original brief said: label with the v4 rule v1.1 EXACT. That build
ran first (kernel C1 `faceblur-v5-crowd-prep` v1, COMPLETE ~04:15 UTC,
419 s: 20,734 downloads, 0 failed; **19,442 images, 246,278 boxes,
1.43 GB** — all v1.1 rule). Kernel C2 `faceblur-v5-crowd-zip` v1
COMPLETE 04:39 UTC (~22 min) zipped those 19,442 images.

Then Zain changed the rule: **v4's top-35% boxes are too loose — blur
lands on shoulders/body. V5 labels use RULE v2.0, TIGHTER, HEAD ONLY.**
The v1.1 labels were discarded (never uploaded as a dataset version)
and the labels rebuilt locally with v2.0. The image SELECTION stayed
valid — only the labels changed. (C2's zip of the 19,442 v1.1-kept
images remains on Kaggle as a backup; the v2.0 build re-downloaded
images locally and re-zipped exactly the 18,590 v2.0-kept images.)

## Kaggle API 429 incident (~04:36–04:39 UTC)

`kaggle kernels output` for C1 (ListKernelSessionOutput, even with
`--file-pattern`) returned "You have been rate limited" twice. Per the
hard-stop rule, NO retries were made. Consequence: C1's `new_labels.json`
/ `stats.json` and C2's outputs were never downloaded; they remain on
Kaggle as backup. `kernels status` kept working through the window
(endpoint-scoped limit). Dataset-create calls (a different endpoint)
were attempted only after a ~1 h cooldown and succeeded with no 429.

The blocked kernel-output download is why the v2.0 build went fully
local: images re-downloaded from the S3 mirror
(`data/v5_download_local.py`, same resize as kernels: max dim 640,
JPEG q85, LANCZOS, resume-safe) — **20,734/20,734, 0 failed, 1.53 GB,
2,116 s, 60 workers** (~9.5/s; the kernel did ~50/s).

## Head-only rule — EXACT, v2.0 (final)

From each person box P (pixels). F = OID Human-face boxes (`/m/0dzct`,
real OID labels, anchors only) whose CENTER falls inside P (if any).
Implemented in `data/v5_label_v2.py` (env knobs `V2_FACE_MARGIN`,
`V2_FRAC_BASE`, `V2_FRAC_TRUNC`; start values below are the FINAL ones,
confirmed by the eye-check).

```
if F:
    union = union of all face boxes in F
    m = 0.25 * max(face height over F)
    x_min = union.x_min - m;  x_max = union.x_max + m
    y_min = union.y_min - m;  y_max = union.y_max + m
    clamp the box to P (and the image)
else:
    frac = 0.28 if P.is_truncated else 0.20
    x_min = P.x_min;  x_max = P.x_max        # full person width
    y_min = P.y_min
    y_max = P.y_min + frac * P.height
```

- v1.1's +0.5x bottom extension is explicitly NOT reused (too big for
  head-only).
- Diagnostic `face_above_person_top`: 700 cases where the face starts
  above the person-box top, so the P-clamp cuts the head top. The
  eye-check found no visible harm (the 0.25 margin + clamp still covers
  the face); allowing y_min above P.y_min was considered and rejected —
  no evidence of harm.
- Face anchors are rare here (only 902/20,734 candidates have OID face
  boxes; 8,855 faces) — 96.6% of kept boxes use the pure fraction rule.

## Filters — decisions (all documented, all counted)

| Flag | Decision | Count |
|---|---|---|
| IsDepiction | **DROP** | 34,149 person boxes |
| IsGroupOf | **KEEP** | 8,334 kept |
| IsOccluded | **KEEP** | 95,789 kept |
| IsTruncated | **KEEP**, frac 0.28 | 42,947 kept |
| IsInsideOf | **KEEP** | 21 kept |
| Degenerate (<8 px at 384 input) | **DROP** | **218,372 (57.5% of 379,530 non-depiction)** — the v2.0 tightening cost |
| Exact-duplicate boxes | **DROP** | 46 |
| Images with 0 valid boxes | **DROP** | 2,144 candidates |

Totals: 413,679 person boxes processed; kept upper boxes 161,112
(413,679 − 34,149 depiction − 218,372 degenerate − 46 dup = 161,112).
v1.1 post-filter on the same inputs would keep 246,279 boxes vs v2.0's
161,112 (−35%). The local v1.1 count 246,279 vs the kernel's actual
246,278 (off by 1) validates the local pipeline.

## Box-size distribution (v2.0, kept boxes)

- Median box area: **0.00412** of the image (mean 0.00998, p10 0.00148,
  p90 0.02193). Face-anchored subset median 0.0065; no-face subset
  median 0.00407.
- Min-dim at 384 input: **<16 px: 60.68%** of boxes; **<32 px: 90.2%**;
  <8 px: 0.0% (by filter).
- **vs v4 rule (v1.1): paired median area ratio v2.0/v1.1 = 0.571**
  (n=379,530 person boxes, same inputs) — per-box, v2.0 boxes are 57%
  the area of v1.1. (Kept-set medians look similar — 0.00412 vs 0.00420,
  ratio 0.981 — only because both distributions are floored at the 8 px
  degenerate threshold.)
- **Tradeoff (Zain knows it):** smaller boxes are harder to catch in
  crowds — that is why v4 went big. Recall is decided by the 28 Nov
  training + eval; these labels are tight and correct.

## Eye-check (mandatory, BEFORE packaging) — PASSED, all renders inspected by me

30 renders, 299 upper boxes, `data/v5-eye-check/` (strata: crowd 6,
group 4, occluded 4, small 4, waistup 4, fullbody 2, anchored 3,
random 3). Legend: red thick = v2.0 label, blue thin = source person
box, green thin = OID face box (reference only).
Criterion: the red box must sit ON THE HEAD, not the body.

- **Placement precision: 298/299 = 99.7%** (target >= 95% — PASS).
- Strict precision (box on a REAL person's head): 281/299 = 94.0%.
  The 18 strict errors are 17 depiction-flag misses in the SOURCE data
  + 1 placement error (below).
- Render verdicts (strict): 27 GOOD, 1 PARTIAL, 2 BAD.
  (Placement: 29 GOOD, 1 PARTIAL, 0 BAD.)

| Render | Boxes | Verdict (strict) |
|---|---|---|
| anchored_4e270d200e66dac9 | 11 | BAD — art collage: 8 boxes on drawings/dolls/toys (depiction-flag misses). Placement on heads correct throughout. |
| anchored_4e289b2ab9387f16 | 9 | GOOD (conference audience, backs of heads) |
| anchored_706d59edb37340bf | 11 | GOOD (COP20 panel; face-anchored boxes tight, green/red aligned) |
| crowd_3c5c5b5cf693c26d | 9 | BAD — painted wargaming miniatures (all depictions, flags missed). Boxes on figurine heads. |
| crowd_4c956fe7c957c8e5 | 12 | GOOD (UN meeting) |
| crowd_930105652aef3882 | 13 | GOOD (soccer players, full-body) |
| crowd_abd61a1f8e63c7c2 | 17 | GOOD (race finish line) |
| crowd_c158e59c9d850bad | 13 | GOOD (arena crowd + mascots; mascots correctly unboxed) |
| crowd_e58b62687f050ed1 | 19 | GOOD (auditorium audience) |
| fullbody_0cc5d043513a3f06 | 12 | GOOD (martial-arts gym; frac 0.20 on heads) |
| fullbody_b1d02dc5f0c1440e | 3 | GOOD (desert runners; boxes wide but vertically tight on heads) |
| group_16c18a4fb398d3dc | 7 | GOOD (citizenship ceremony; big group box over crowd heads) |
| group_43921365dd531ae6 | 4 | GOOD (street pedestrians, distant) |
| group_6f6e5b91e6ce2f64 | 3 | GOOD (aerial paragliding field; group boxes over tiny crowds) |
| group_b86e8fe6bcdff478 | 3 | GOOD (outdoor cafe) |
| occluded_2096c7e9769d5c63 | 3 | GOOD (LAN party) |
| occluded_5f093805a959ccee | 4 | GOOD (press photographers; one box also covers a camera) |
| occluded_ac27f818e36d35c8 | 14 | GOOD (concert: band + audience silhouettes) |
| occluded_f09c85ce57780a36 | 12 | GOOD (lakeside) |
| random_078c7d5a9ebe65e7 | 13 | GOOD (buffet, overhead view) |
| random_4e3732bb2bcb5c96 | 9 | GOOD (LEGO display; LEGO models correctly unboxed) |
| random_f3fa4a4ce17ff14d | 12 | GOOD (motorcycle rally) |
| small_0199d2e2a3e17ba9 | 7 | GOOD (city square; ad posters correctly unboxed) |
| small_599df1bab32905b3 | 8 | GOOD (group in purple shirts) |
| small_7390ad73ab2456e8 | 12 | GOOD (meeting room; box 2 a loose group box — heads covered) |
| small_f06dcba3b4d30ade | 18 | GOOD (stage aerial lift; box 2 loose on horizontal dancer — head covered, same known limitation as v4's lying-man case) |
| waistup_0c52e64a1c6787c4 | 10 | GOOD (gymnastics; frac 0.28 on heads, not shoulders) |
| waistup_54617690d2325ea6 | 14 | GOOD (church congregation, backs of heads) |
| waistup_8fd409c44ba90864 | 6 | PARTIAL — **the 1 placement error: box 0**, a face-anchored UNION of 3 faces inside one person box (lifted man + carrier + onlooker) → tall box spanning head+torso. Other 5 boxes tight on faces. |
| waistup_a4f47363d02b59a4 | 11 | GOOD (conference audience) |

### Why no rule change
- Frac 0.20 / 0.28 confirmed: boxes sit on heads in every stratum;
  waist-up boxes do not dip onto shoulders. No frac/margin adjustment.
- The 17 depiction errors are **source-annotation limits** (OID/MIAP
  IsDepiction flags missed an art collage and painted miniatures),
  not rule errors. Crowd-dense selection by box count pulls in such
  images (many depicted figures, each boxed by annotators); the sample
  over-represents them (crowd stratum = highest box counts). All 17
  boxes sit geometrically on heads, so the cost is a small amount of
  over-blur training signal, not missed people. No geometric filter
  exists; v4 accepted the same class of error.
- **Multi-face unions (known limitation, measured):** the anchored rule
  unions ALL faces inside P. Measured over all 5,509 anchored boxes:
  3,784 single-face (68.7%, median area 0.00437) vs 1,723 multi-face
  >=2 (31.3%, median area 0.01864, 4.3x larger) — but only 1.07% of
  ALL kept boxes, and every union box still covers real heads
  (over-blur, not missed heads). v4's v1.1 rule used the same union
  behaviour. Candidate fix for a future v5.1: largest-face-only.
  NOT applied — precision passes and it would touch only 1.07% of boxes.
- Loose boxes on horizontal/group persons (top-frac of a wide person
  box is wide by construction) — heads covered in every case seen.
  Same limitation as v4; no fix (face-only would drop the 96.6% of
  boxes with no face box).

Full per-render verdicts + findings: `data/v5-eye-check/VERDICTS.md`.

## Sources (all license-cleared for TRAIN)

- OID V7 train Person boxes (`/m/01g317`) from
  `oidv6-train-annotations-bbox.csv` — annotations CC BY 4.0, images
  CC BY 2.0.
- MIAP exhaustive person boxes from
  `open_images_extended_miap_boxes_train.csv` — CC BY 4.0.
- OID Human-face boxes (`/m/0dzct`) for the same images, used ONLY as
  anchors for the head-only rule (real OID labels, not teacher labels).
- MIAP GenderPresentation / AgePresentation columns were NEVER read.
- NO teacher labels, NO WIDER FACE (eval-only), NO vlog clips, NO street
  videos. No FairFace (not needed — person boxes, not crops).

## Verification evidence

- Selection: MIAP scan 3,774 imgs/43,999 boxes; OID scan 14.6M rows,
  369,680 Person boxes in candidates; 902 candidate images with face
  boxes (8,855 faces) — local counts match the kernel C1 log exactly.
- Labeling asserts: 0 overlap vs v4 train/val; all boxes in-bounds.
- Local v1.1 re-count (246,279) vs kernel C1 actual (246,278) — off by
  1, validates the local pipeline.
- Rezip: 18,590 entries, testzip clean, 1,374,235,056 B, md5
  `f517fd28222b7f1d2546cbae8cad2ed1` (reassembled parts md5-match the
  original zip), 3 parts (600,000,000 + 600,000,000 + 174,235,056 B).
- Kaggle verification (`verify_kaggle_dataset.py`): BOTH datasets files
  True, bytes diff 0 (see table above).
- Both datasets created with `"private": true`; create output confirmed
  "Your private Dataset is being created" for both.

## Build stages (all CPU, 0 GPU)

| Stage | What | Time |
|---|---|---|
| Local selection | `v5_analyze_miap.py`, `v5_analyze_oid.py`, `v5_select.py` — full CSV scans, 20,734 candidates, 0 overlap asserted | — |
| Candidates dataset | `faceblur-v5-crowd-candidates` v1 (2 files, 1,021,969 B, verified) | ~04:00 UTC |
| Kernel C1 `faceblur-v5-crowd-prep` v1 | 20,734 downloads (0 failed) + v1.1 labels (246,278 boxes) — **DISCARDED after rule change** | 419 s |
| Kernel C2 `faceblur-v5-crowd-zip` v1 | Zipped the 19,442 v1.1-kept images (backup only) | ~22 min |
| Kaggle 429 incident | `kernels output` rate-limited twice (~04:36–04:39 UTC); hard-stop, no retries | — |
| Local download `v5_download_local.py` | 20,734/20,734 from S3 mirror, 0 failed, 1.53 GB | 2,116 s |
| Local labeling `v5_label_v2.py` | Rule v2.0: 18,590 imgs / 161,112 boxes | ~2 min/run (3 runs) |
| Eye-check | 30 renders, all inspected by hand | — |
| Re-zip `v5_rezip.py` | Exactly the 18,590 kept images, parts <= 600 MB, verified | 451 s (2nd run; 1st run killed by a runtime restart at ~15,000 entries — partial zip discarded, script rebuilds cleanly) |
| Uploads | Labels 49.5 MB (~24 s) + images 1.42 GB (~381 s) | ~7 min |

Kernel dirs: `kaggle/v5-crowd-prep/`, `kaggle/v5-crowd-zip/` (CPU,
`enable_gpu: false`). Scripts: `data/v5_analyze_miap.py`,
`data/v5_analyze_oid.py`, `data/v5_select.py`,
`data/v5_label_v1leftover.py`, `data/v5_download_local.py`,
`data/v5_label_v2.py`, `data/v5_extract_faces.py`,
`data/render_v5_eye_check.py`, `data/v5_rezip.py`,
`data/verify_kaggle_dataset.py`.

## Gotchas found during this task

- OID train bbox CSV rows have **21 columns** (13 standard + 8 XClick
  fields), not 13. A `!= 13` check silently dropped all rows twice
  (fixed in `v5_analyze_oid.py` and `v5_extract_faces.py`).
- OID bbox CSV column order is XMin, XMax, YMin, YMax — NOT XMin, YMin,
  XMax, YMax. A swapped read silently produced garbage face boxes in a
  one-off count (caught by the 0-face sanity check, fixed, re-counted).
- `kaggle kernels output` downloads ~1 file/s — never use it for 20k-image
  kernel outputs (that's why the C2 zip kernel exists). It also 429s on
  ListKernelSessionOutput paging.
- Fresh Kaggle datasets 403 for ~3 min after creation (wait before use
  as kernel input). Stale `/tmp/.kaggle-uploads-0` causes HTTP 411 on
  upload.
- Local S3 download rate on this VM is ~9.5/s with 60 workers (kernel
  did ~50/s).
- The v1-leftover pool was a dead end by construction: v1 images with
  Person boxes not in v4 are exactly the ones v4's filters already
  rejected (99% depiction).
- A runtime restart mid-rezip left a partial `images.zip` (BadZipFile,
  no central directory); the script truncates + rebuilds cleanly and
  `zip_stats.json` is the completion checkpoint.

## Notes for training (coordinator)

- **Merge:** v4 train.json (58,739 imgs) + this train.json (18,590 imgs)
  = **77,329 images**. Concatenate COCO lists, renumber ids. **Val stays
  v4's val.json (2,000 imgs).**
- **Images:** FOUR datasets now (route by `source`): `oid` →
  `faceblur-oid-face-train`, `miap` → `faceblur-v3-data-additions`,
  `miap_new` → `faceblur-v4-person-images`, `crowd` →
  `faceblur-v5-crowd-images`. `file_name` is `<oid_image_id>.jpg` in all
  four; `crowd` images are in `images.zip` (split parts, `cat` +
  `unzip` like the v4 `miap_new` set).
- **Resume:** from v4 best.pt (`kaggle/train-v4/output/checkpoints/
  best.pt`, ep47, val mAP@0.5 0.5306). Reset LR (fresh cosine, new data
  mix) + reset best_map.
- **Budget:** 8 epochs on 77,329 images at the measured 0.63 s/step,
  batch 32 = 2,417 steps/ep ≈ 25.4 min/ep ≈ **3.4 h total**. Kaggle GPU
  refreshes 28 Nov (30 h).
- **Recall watch:** v2.0 boxes are small (60.68% < 16 px at 384 input;
  median area 0.00412). Smaller boxes are harder to catch in crowds —
  the v5 eval must measure recall on crowd clips specifically, not just
  overall mAP. If recall collapses, the fallback is mixing v1.1-rule
  boxes (the discarded kernel labels are still on Kaggle as C1 output)
  — a coordinator decision, not this agent's.
- Local bulk (2.26 GB OID CSV in `data/v5-tmp/`, 1.53 GB
  `data/v5-crowd/images/`, zip parts) deleted after verification; JSONs,
  renders, scripts, logs kept in `data/`.
