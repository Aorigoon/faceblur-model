# Face-Blur Model — Data Manifest

Prepared 2026-11-21 by the data engineer (subagent). All five datasets are
**PRIVATE** on Kaggle under account `zainislamicstudio`. All five were
verified byte-exact against their local builds (`verify_kaggle_dataset.py`:
file count + total bytes match, diff 0) before local bulk copies were deleted.

No identity/recognition data was collected — v1 is detection-first, per the
license verdict (`../DATA-LICENSES.md`).

## 1. TRAIN — Open Images V7 "Human face" subset

- **Slug:** `zainislamicstudio/faceblur-oid-face-train`
- **URL:** https://www.kaggle.com/datasets/zainislamicstudio/faceblur-oid-face-train
- **Version:** v1 (PRIVATE)
- **Use:** TRAIN
- **Counts:** 40,000 images, 125,506 face boxes, single class `face`, COCO format
  (`annotations.json`). Boxes per image: min 1, max 193. First 20,000 boxes
  checked in-bounds. Download attempted 40,000, failed 0.
- **Size:** 2,284,495,734 bytes (2.284 GB) across 10 files on Kaggle.
- **Image prep:** max dimension 640 px, JPEG quality 85, seed 42, face MID
  `/m/0dzct`. Images inside `images.zip` total 2,250,830,284 bytes (~2.25 GB);
  zip CRC verified (`testzip` clean, 40,000 entries).
- **Files on Kaggle:** `images.zip.part00`–`part04` (5 × ~451 MB),
  `annotations.json` (28,320,459 B), `image_list.txt` (680,000 B),
  `stats.json`, `zip_stats.json`, `README.md`.
- **Reassembly (needed before use):**
  ```
  cat images.zip.part* > images.zip
  mkdir images && unzip -q images.zip -d images
  ```
  `annotations.json` `file_name` is `<oid_image_id>.jpg` relative to `images/`.
  Annotations carry `is_group`, `is_depiction`, `is_occluded`, `is_truncated`
  flags, and `oid_image_id` is preserved (see license caveat).
- **Source:** Open Images V7 — train boxes from the V6 train annotations CSV
  (V7 reuses V6 train boxes; per TFDS/FiftyOne). Class descriptions from
  `storage.googleapis.com/openimages/2018_04/class-descriptions-boxable.csv`
  (`/m/0dzct` = Human face, verified). Images from the official CVDF S3 mirror
  bucket `open-images-dataset`, key `train/<id>.jpg`.
- **License:** CLEARED for commercial training — annotations CC BY 4.0
  (Google LLC), images listed CC BY 2.0. **Caveat (Google):** "make no
  representations or warranties regarding the license status of each image and
  you should verify the license for each image yourself" — OID image IDs are
  kept in `annotations.json` and `image_list.txt` so any image can be traced.
- **Built by (CPU kernels, no GPU quota used):**
  - `zainislamicstudio/oid-human-face-train-prep` (v2; v1 failed on a wrong
    GCS path) — download + resize + COCO conversion, ~12 min.
  - `zainislamicstudio/oid-face-train-zip` — single `images.zip` (ZIP_STORED)
    + JSONs, ~41 min.
  - Scripts: `oid_face_prep.py`, `oid_zip.py` (in this dir and `../kaggle/`).
- **Sample check:** `000004f4400f6ec5.jpg` is a real photo with 2–3 visible
  faces; sample box aligns with the central face.

## 2. EVAL — WIDER FACE validation split

- **Slug:** `zainislamicstudio/faceblur-widerface-val`
- **URL:** https://www.kaggle.com/datasets/zainislamicstudio/faceblur-widerface-val
- **Version:** v3 (PRIVATE)
- **Use:** EVAL ONLY — never in the train set.
- **Counts:** 3,226 images, 39,112 face boxes, single class `face`, COCO format
  (`annotations.json`). Ground truth listed 39,708 boxes; 585 invalid +
  11 degenerate boxes skipped. 0 GT images missing from the zip, 0 zip images
  without GT.
- **Size:** 369,908,936 bytes (0.370 GB) across 3,229 files on Kaggle
  (3,226 images + `README.md` + `annotations.json` + `stats.json`).
- **Source:** public Kaggle mirror `mksaad/wider-face-a-face-detection-benchmark`
  (3,662,993,623 bytes, downloaded and deleted after extraction). Only the
  val split + `wider_face_split/wider_face_split/wider_face_val_bbx_gt.txt`
  were used. The mirror zip held 32,228 entries; val images counted 6,452 raw
  (doubled directory prefixes, deduplicated by relative path to 3,226).
- **License:** EVAL-ONLY — CC BY-NC-ND 4.0 + academic-only challenge terms.
  Commercial training use is NOT cleared.
- **Prep script:** `wider_prep.py` (this dir).

## 3. EVAL — Vlog-style test set (sparse frames + continuous clips)

- **Slug:** `zainislamicstudio/faceblur-vlog-test`
- **URL:** https://www.kaggle.com/datasets/zainislamicstudio/faceblur-vlog-test
- **Version:** v3 (PRIVATE)
- **Use:** EVAL ONLY — visual eval, detection-recall spot-checks, and
  tracking/flicker evaluation on continuous video. No hand labels.
- **Counts:** 4 continuous clips (45 s each, 720p, original fps), 600 sparse
  frames (150 per video, 1 per 2 s over the first 5 min), 900 dense frames
  (10 fps over the 45 s clip, tokyo + nyc only, 450 each). No hand labels.
- **Size:** 400,431,836 bytes (0.400 GB) across 1,507 files on Kaggle
  (3 root files + 4 clips + 900 dense frames + 600 sparse frames).
- **Sources** (all intentionally-public YouTube walking tours; full per-clip
  record — URL, title, window, fps, frame counts, frame→clip mapping — is in
  the dataset's `manifest.json`):

  | Clip | Source video | Clip window | fps | Frames in clip |
  |---|---|---|---|---|
  | tokyo_shibuya | https://www.youtube.com/watch?v=TUBDzfl5Hrk — "Tokyo Walking Tour 4K 🇯🇵 \| Shibuya Crossing & Shibuya Streets" (HP Walking Tours, 2506 s) | 60–105 s | 60.00 | 2700 |
  | nyc_times_square | https://www.youtube.com/watch?v=u68EWmtKZw0 — "[4K] TIMES SQUARE in New York City USA Virtual Walking Tour Vlog & Vacation Travel Guide" (Wind Walk Travel Videos, 1537 s) | 60–105 s | 29.97 | 1348 |
  | london_oxford | https://www.youtube.com/watch?v=hYs5BsEP2QQ — "Walking London's Oxford Street 🛍️ Friday Shopping Crowd from Oxford Circus to Marble Arch \| 4K HDR" (Wanderizm, 1238 s) | 60–105 s | 59.94 | 2697 |
  | istanbul_istiklal | https://www.youtube.com/watch?v=Fd-JRUM8pCM — "ISTANBUL ISTIKLAL STREET 2026 \| Turkey 4K Walking Tour of the City's Most Crowded & Famous Street" (MJ Walking Tours, 2277 s) | 60–105 s | 50.00 | 2250 |

  Dense frames (10 fps) exist for tokyo_shibuya and nyc_times_square only.
  Sparse frames are `frames_sparse/<slug>_NNNN.jpg`, time of frame i = i × 2 s
  from segment start. Dense frames are `frames_dense/<slug>_NNNN.jpg`.
- **License / rules:** public YouTube videos, eval-only, never redistributed,
  never private cameras. Frames/clips are for internal evaluation of the
  face-blur model only.
- **Visual spot-check (2026-11-21):** Tokyo t=60 s = Shibuya crossing, many
  pedestrians with visible faces (excellent). Istanbul t=60 s = Taksim Square,
  people mostly distant/small faces with a "September 2026" overlay — acceptable
  as 1 of 4 clips; later frames cover the crowded Istiklal street.
- **Prep script:** `vlog_prep.py` (this dir; yt-dlp 720p video-only via
  `-g` + ffmpeg stream-copy, 45 s clips re-encoded libx264 crf 18).

## 4. TRAIN ADDITIONS (v3) — MIAP images + OID face boxes

- **Slug:** `zainislamicstudio/faceblur-v3-data-additions`
- **URL:** https://www.kaggle.com/datasets/zainislamicstudio/faceblur-v3-data-additions
- **Version:** v1 (PRIVATE)
- **Use:** TRAIN (stage-2 fine-tuning; merge with §1 at training-kernel
  setup time — see "Merging" below). v3's lever is more data: v2
  plateaued on the 40k (mAP 0.3517→0.3550), recall ~0.31 is the
  bottleneck.
- **Counts:** 20,000 images, 63,889 face boxes, single class `face`, COCO
  format (`annotations.json`). Boxes per image: min 1, max 316, mean 3.19.
  All 63,889 boxes checked in-bounds (0 invalid). Download attempted
  20,000, failed 0. **Merged totals: 60,000 images, 189,395 boxes**
  (40,000 + 20,000; 125,506 + 63,889).
- **Size:** 1,147,872,879 bytes (1.148 GB) across 7 files on Kaggle.
- **Image prep:** max dimension 640 px, JPEG quality 85, seed 43, face MID
  `/m/0dzct`. Images inside `images.zip` total 1,130,516,271 bytes
  (~1.13 GB); zip CRC verified (`testzip` clean, 20,000 entries).
- **Files on Kaggle:** `images.zip.part00` (600,000,000 B),
  `images.zip.part01` (532,836,293 B), `annotations.json` (14,691,707 B),
  `image_list.txt` (340,000 B), `stats.json`, `zip_stats.json`,
  `README.md`. Concatenated parts md5-verified against the original zip
  (`6cc61278f1cc063d055d5d409a215b73`).
- **Reassembly (needed before use):**
  ```
  cat images.zip.part* > images.zip
  mkdir images && unzip -q images.zip -d images
  ```
  `annotations.json` `file_name` is `<oid_image_id>.jpg` relative to
  `images/`. Annotations carry `is_group`, `is_depiction`, `is_occluded`,
  `is_truncated` flags (OID convention: `-1` = unknown — some
  `is_group` values are `-1`, same as v1), and each image carries
  `oid_image_id` + `source` (`miap` on all 20,000).
- **Method — (a) MIAP images, OID face boxes (NO top-up needed):**
  MIAP annotates WHOLE PERSONS, so MIAP boxes are NEVER used as face
  boxes — MIAP only selects which images to take; every box is an OID
  V6/V7 "Human face" box for the same image ID. Overlap measured twice
  (local stream of the 2.26 GB train bbox CSV + in-kernel scan,
  identical numbers): 331,627 face-box images in OID train (1,037,710
  boxes); 27,722 MIAP train images have OID face boxes; **24,340 are
  new (not in v1)** — more than the 20,000 target, so 20,000 were
  sampled (seed 43) with **zero OID-extra top-up** (method (b) pool:
  267,287 images / 833,950 boxes, unused). Method (c) teacher
  pseudo-labels NOT used — real labels only. The separate BlazeFace
  teacher pool (stage 1) may overlap these images by design (different
  labels, different stage).
- **Dedup (verified):** 0 overlap with v1 train (checked against
  `image_list.txt`, 40,000 IDs; 3,382 MIAP images overlapped v1 and were
  excluded). No WIDER val image and no vlog-test frame — structurally
  impossible (WIDER/vlog images are not OID images; OID IDs are Flickr
  photo IDs).
- **Eye-check (2026-11-22, 8 renders with boxes drawn, all seen):**
  1-box (woman outdoors; older man on phone), 2-box (two women on
  street), 4-box (concert audience), 5-box (vintage triptych portraits),
  7-box (event crowd), 23-box (Paris street protest), 21-box (courtyard
  gathering) — every box sits tight on a face, at many scales including
  small distant faces in crowds; no box on a body or on empty space.
  Known OID property (same as v1): annotations are partial — some
  visible background faces have no box. Renders kept in
  `data/v3-eye-check/`.
- **Merging with v1 at training time:** same COCO format, same
  `file_name` convention, disjoint image-ID sets. Concatenate the two
  `images/` dirs and concatenate the annotation lists with an image-id
  offset on the v3 side (v3 image ids 0–19,999; add 40,000).
- **Source:** Open Images V7 train split, class Human face (`/m/0dzct`).
  Boxes from `oidv6-train-annotations-bbox.csv` (V7 reuses V6 train
  boxes); MIAP train image list from
  `open_images_extended_miap_images_train.lst` (70,000 IDs); images from
  the official CVDF S3 mirror (`open-images-dataset` bucket, key
  `train/<id>.jpg`).
- **License:** CLEARED for commercial training — OID annotations CC BY
  4.0, images listed CC BY 2.0; MIAP CC BY 4.0. Same per-image
  verification caveat as §1; `oid_image_id` kept for traceability.
- **Built by (CPU kernels, no GPU quota used):**
  - `zainislamicstudio/faceblur-v3-data-additions-prep` (v1) — MIAP list
    + bbox scan + download + resize + COCO conversion, 380 s.
  - `zainislamicstudio/faceblur-v3-data-additions-zip` (v1) — single
    `images.zip` (ZIP_STORED) + JSONs, 1,424 s.
  - Scripts: `v3_data_prep.py`, `kaggle/v3-zip/v3_zip.py` (in this dir
    and `../kaggle/v3-prep/`, `../kaggle/v3-zip/`). Overlap analysis:
    `v3_overlap_stats.json`, `v3_miap_face_ids.txt`,
    `v3_oid_extra_face_ids.txt`.
- **Upload gotchas hit (2026-11-22):** (1) VM runtime restart mid-upload
  (part00 at 47%) — no dataset had been created, safe to re-run create.
  (2) Re-run failed because the create log itself sat inside the dataset
  dir and got picked up as an upload file — keep logs OUT of the dataset
  dir. (3) Next run failed immediately with HTTP 411 — stale
  `/tmp/.kaggle-uploads-0` from the interrupted run; `rm -rf` it and
  retry. No Kaggle 429 in this task.

## 5. TRAIN (v3 stage 1) — BlazeFace teacher pseudo-labels

- **Slug:** `zainislamicstudio/faceblur-v3-teacher-labels`
- **URL:** https://www.kaggle.com/datasets/zainislamicstudio/faceblur-v3-teacher-labels
- **Version:** v1 (PRIVATE)
- **Use:** TRAIN — stage 1 of the two-stage teacher-student recipe (Zain,
  22 Nov 12:20): train the from-scratch FaceBlurNet student on teacher
  pseudo-labels over a large pool, then fine-tune (stage 2) on real labeled
  data (§1 + §4). The tight teacher boxes also address the loose-OID-box
  problem that froze the v1/v2 centerness branch.
- **Teacher:** MediaPipe BlazeFace FULL-RANGE (`blaze_face_full_range.tflite`,
  1,083,786 B), Tasks API FaceDetector, `min_detection_confidence` **0.3**,
  mediapipe 1.2.3. The teacher NEVER ships in the app; it only labels
  training data. (Legacy `mp.solutions.face_detection` does NOT exist in
  mediapipe 1.x — Tasks API is the only path. The Tasks runtime needs
  system `libEGL.so.1` + `libGLESv2.so.2`; present on Kaggle kernels, had
  to be apt-installed on this VM.)
- **Threshold choice (evidence, not default):** 0.5 was tried first and
  MISSED a clearly visible profile face (scored 0.449, tight box at 0.3);
  0.2 added nothing over 0.3 on the smoke images. 0.3 was used, and every
  annotation records `teacher_score`, so training can re-filter by score
  later without relabeling.
- **Counts:** 39,981 images, 94,442 face boxes, single class `face`, COCO
  format (`annotations.json`), 2.362 boxes/image. Max boxes/image 27
  (the "~10 detections/frame" cap does not bind via the Tasks API).
  Every annotation carries `teacher_score`; every image carries `source`
  (`oid` or `street:<video_id>`); OID images also carry `oid_image_id`.
  - OID pool: 36,914 images, 86,865 boxes (2.353/img).
  - Street frames: 3,067 images, 7,577 boxes (2.470/img).
  - All 94,442 boxes checked in-bounds (0 invalid). NMS dedup
    (IoU > 0.5, keep higher score) removed 5 duplicate OID boxes.
- **Size:** 2,245,577,545 bytes (2.246 GB) across 8 files on Kaggle.
- **Image prep:** max dimension 640 px, JPEG quality 85 (both sources).
  Images inside `images.zip` total 2,227,131,494 bytes (~2.23 GB).
- **Files on Kaggle:** `images.zip.part00` (786,432,000 B),
  `images.zip.part01` (786,432,000 B), `images.zip.part02`
  (654,267,494 B), `annotations.json` (17,811,710 B), `image_list.txt`
  (627,538 B), `stats.json`, `street_manifest.json`, `README.md`.
- **Reassembly (needed before use):**
  ```
  cat images.zip.part* > images.zip
  mkdir images && unzip -q images.zip -d images
  ```
  `annotations.json` `file_name` is `<oid_image_id>.jpg` (OID) or
  `<slug>_NNNN.jpg` (street) relative to `images/`.
- **OID pool method:** OID train images WITH Human-face boxes (`/m/0dzct`)
  — the same face-image pool v1 drew from, beyond the first 40k. Pool
  measured: 331,627 face-box images (matches §4's independent count);
  291,627 new after excluding v1; sampled seed 777; download attempted
  40,000, failed 0 (CVDF S3 mirror). The OID boxes are NOT used as labels
  (loose — that froze centerness); only the teacher's tight boxes are
  written. Images where the teacher found 0 faces were DROPPED (3,086 /
  40,000, 7.7%) — a teacher miss kept as a negative would teach the
  student that a real face is not a face.
- **Street frames method:** first 5 min (720p) of 5 NEW public YouTube
  walking-tour videos at 3 fps, resized to max dim 640 — 4,500 frames,
  3,067 kept after the 0-detection drop (1,433 dropped, 31.8%). Same
  kind of source as the vlog-test eval set (§3) but DIFFERENT videos;
  the 4 eval clips and all their frames stay EVAL-ONLY (0 overlap,
  asserted in the merge step).

  | Slug | Source video | Kept / 900 | Boxes |
  |---|---|---|---|
  | seoul_myeongdong | https://www.youtube.com/watch?v=K-Wmbnw_7AM — "Spring Crowds in Myeongdong Street, Seoul" (Seoul Walker, 4826 s) | 571 | 1,324 |
  | paris_summer | https://www.youtube.com/watch?v=DgmktUJDi_E — "Paris Summer Walk, 32°C, Crowded Streets" (YANROW, 3677 s) | 424 | 1,122 |
  | bangkok_night | https://www.youtube.com/watch?v=GhAJUYwjkU8 — "Bangkok's CRAZIEST Night Markets - Chinatown Street Food Tour 4K" (World Wanderings, 6189 s) | 668 | 1,594 |
  | hongkong_kowloon | https://www.youtube.com/watch?v=2M7LCKBNpBo — "HONG KONG: The Chaos of Kowloon" (Gimbal Walk TV, 1786 s) | 717 | 1,990 |
  | mumbai_evening | https://www.youtube.com/watch?v=kWFagum6Y2Y — "Mumbai India Walking Tour - Street Evening Rush [4K]" (Life Ambience, 3614 s) | 687 | 1,547 |

  Full per-video record (title, uploader, license, segment, fps) is in
  the dataset's `street_manifest.json`.
- **Dedup (verified):** 0 overlap with v1 train (checked against
  `image_list.txt`, 40,000 IDs). 2,554 images overlap the §4 v3-additions
  set — expected and harmless (different labels, different stage: teacher
  labels here, real OID labels there). No WIDER val image and no
  vlog-test frame — structurally impossible for OID (Flickr IDs) and
  asserted for street (video-ID check in merge).
- **Eye-check BEFORE training use (2026-11-22, mandatory — all renders
  seen, kept in `../eval/teacher-check/`):** 10 OID + 10 street renders
  with boxes drawn, plus 10 zero-detection frames.
  - **Spot-check precision: OID 37/39 boxes on real faces (~95%)**,
    **street 22/30 (~73%)**, overall ~86%. OID boxes are tight at all
    scales (portraits, crowds, even a 90°-rotated photo); 2 FPs were
    overlapping boxes on one back-of-head, plus 1 duplicate pair (NMS
    dedup now removes such pairs).
  - **Street FPs are systematic:** neon signs with face-like characters,
    roast meat at a food stall, backs of heads, a leg, an arm. Scores do
    NOT separate FP from real on street: an FP scored 0.66 (the highest
    box in the check set) while real distant faces scored 0.31–0.48 —
    so raising the threshold to 0.5 would NOT fix street precision
    (it would keep the 0.66 sign FP and drop 75% of street boxes,
    mostly real distant faces).
  - **Recall impression:** good on frontal/medium faces; misses on
    profile faces, small/distant crowd faces, and occasionally a clear
    medium frontal face (one zero-drop Mumbai frame has a prominent
    unboxed man). Not "most faces missed" — the majority of prominent
    faces are caught — so the build proceeded (no teacher switch: YuNet /
    RetinaFace stay excluded per the WIDER grey-area rule).
  - **Recommendation for stage-1 training:** street is 7.7% of images;
    its ~73% precision is a documented caveat, not a blocker. If
    stage-1 shows FP tendencies on street-like textures, filter street
    boxes by `teacher_score` or down-weight the street source in the
    loss — the per-box scores and per-image `source` fields exist for
    exactly this.
- **License:** teacher model Apache-2.0 (MediaPipe); labels derived from
  it. OID images listed CC BY 2.0 (annotations CC BY 4.0; same per-image
  verification caveat as §1, `oid_image_id` kept). Street frames: public
  YouTube walking tours under the standard YouTube license (yt-dlp
  `license` field None for all 5; a Creative Commons search found no
  identifiable CC-licensed walking-tour video of this kind) — sources +
  license status recorded per video in `street_manifest.json`; frames
  are for internal training only, never redistributed.
- **Built by (CPU kernels for OID, local VM for street; no GPU quota used):**
  - `zainislamicstudio/faceblur-v3-teacher-oid-pool` (v2; v1 failed —
    dataset mounts live under
    `/kaggle/input/datasets/<owner>/<slug>/`, not `/kaggle/input/<slug>/`;
    v2 walks the mount tree) — bbox scan + download + BlazeFace
    labeling, 1,205 s.
  - `zainislamicstudio/faceblur-v3-teacher-oid-zip` (v1) — single
    `images.zip` (ZIP_STORED) + JSONs, 2,141 s. (Needed because
    `kaggle kernels output` downloads ~85 files/min — ~7 h for 37k
    images; the zip downloads as one file.)
  - Street: `street_prep.py` (yt-dlp + ffmpeg, with retry/backoff —
    YouTube bot-checks this VM's IP intermittently and one stream URL
    403'd) + `label_street.py` (BlazeFace, 87 s for 4,500 frames) in
    `~/workspace/faceblur-teacher-venv` (mediapipe 1.2.3).
  - Merge: `merge_teacher_dataset.py` (NMS dedup, in-bounds + file-set
    verification, eval-contamination assert, zip + split); eye-check:
    `render_teacher_check.py`. Kernel scripts in
    `../kaggle/teacher-oid-pool/`, `../kaggle/teacher-oid-zip/`.
- **Local retention:** merged `data/teacher-v3/` kept intact (parts +
  JSONs); street frames + manifests kept in `data/_staging/street/`;
  kernel stats in `data/teacher-v3-meta/`; eye-check renders in
  `../eval/teacher-check/`. Kernel-output bulk (zip + 37k images) and
  street video segments deleted after verification.

## Cleared but NOT collected (future additions)

- **FairFace** (CC BY 4.0, face crops, no identity labels) — ASSESSED for
  v3 detection and SKIPPED (2026-11-22): face crops are not scenes, and
  the only sound detection use (pasting crops onto backgrounds) does not
  address the recall bottleneck — small/distant/occluded faces in real
  scenes — while risking distribution harm from crop-boundary and
  lighting artifacts the detector can latch onto instead of face
  features. FairFace crops are mostly large, frontal, well-lit faces;
  v3's need is the opposite. Stays a candidate for later recognition /
  embedding work (diversity-balanced crops) and SSL pretrain data.
- **MIAP** — collected for v3 (see §4 above).

## Verification

Each dataset was verified with `verify_kaggle_dataset.py`, which pages
`kaggle datasets files --format json` and compares file count + total bytes
against the local build:

| Dataset | Kaggle files | Kaggle bytes | Match |
|---|---|---|---|
| faceblur-oid-face-train | 10 | 2,284,495,734 | files True, bytes diff 0 |
| faceblur-widerface-val | 3,229 | 369,908,936 | files True, bytes diff 0 |
| faceblur-vlog-test | 1,507 | 400,431,836 | files True, bytes diff 0 |
| faceblur-v3-data-additions | 7 | 1,147,872,879 | files True, bytes diff 0 (per-file name+size also matched) |
| faceblur-v3-teacher-labels | 8 | 2,245,577,545 | files True, bytes diff 0 |

Local bulk copies (images, frames, clips, zip parts) were deleted after
verification; scripts, manifests, stats, and annotations JSONs are kept in
this directory for reproducibility.
