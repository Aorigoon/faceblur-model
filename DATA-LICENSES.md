# Dataset Licenses — Face-Blur Model (KapShorts)

**Verified:** 2026-11-21, by reading the official license text / terms page for each dataset
(web search + direct page reads). This is a license-facts record, not legal advice.
Project context: a from-scratch unified face detection + face embedding model for a
**commercial** mobile app, so "commercial training use" is the deciding question.

Verdict key — **TRAIN** = cleared for commercial training (conditions noted);
**EVAL-ONLY** = may be used to benchmark/evaluate, never to train a shipped model;
**BANNED** = do not use for this commercial project at all.

## Verdict table

| Dataset | License | Commercial training? | Use in this project | Source URL |
|---|---|---|---|---|
| WIDER FACE | CC BY-NC-ND 4.0 (HF card) + academic-research-only challenge terms | **No** | **EVAL-ONLY** | https://huggingface.co/datasets/CUHK-CSE/wider_face |
| Open Images V7 | Annotations CC BY 4.0 (Google LLC); images listed as CC BY 2.0 | **Yes** (attribution; verify each image's license) | **TRAIN** (detection) | https://openimages.storage.googleapis.com/web/factsfigures_v7.html |
| MIAP (Open Images Extended) | CC BY 4.0 (annotations) | **Yes** (attribution) | **TRAIN** (person boxes) | https://storage.googleapis.com/openimages/open_images_extended_miap/Open%20Images%20Extended%20-%20MIAP%20-%20Data%20Card.pdf |
| FairFace | CC BY 4.0 | **Yes** (attribution) | **TRAIN** (detection/diversity; no identity labels) | https://github.com/joojs/fairface |
| VGGFace2 | CC BY-NC-SA 4.0 (per TOSEM license audit); also **withdrawn** by Oxford | **No** | **BANNED** | https://www.robots.ox.ac.uk/~vgg/data/vgg_face2/ |
| CASIA-WebFace | Custom release agreement — non-commercial research/educational only | **No** | **BANNED** | http://www.cbsr.ia.ac.cn/english/casia-webFace/casia-webfAce_AgreEmeNtS.pdf |
| CelebA | Custom MMLAB agreement — non-commercial research only | **No** | **BANNED** | https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html |
| FFHQ | CC BY-NC-SA 4.0 | **No** | **BANNED** | https://ar5iv.labs.arxiv.org/html/2111.02374 (license audit; see § FFHQ) |
| DigiFace-1M | Research Use of Data Agreement v1.0 (R-UDA) — non-commercial research only | **No** (explicitly bans commercial *models trained on it*) | **BANNED** | https://github.com/microsoft/DigiFace1M/blob/main/LICENSE |
| IDiff-Face | CC BY-NC-SA 4.0 | **No** | **BANNED** | https://github.com/fdbtrs/IDiff-Face |
| GANDiffFace | Custom signed license — research use only, 2-year term | **No** | **BANNED** | https://bidalab.eps.uam.es/static/licenses/GANDiffFace_License.pdf |
| DCFace | **No license stated anywhere** (no LICENSE file, no terms in README) | **Unclear — treat as No** | **BANNED** (until a license is published) | https://github.com/mk-minchul/dcface |
| Vec2Face / HSFace | **No license stated anywhere** (model card, project page, paper all silent) | **Unclear — treat as No** | **BANNED** (until a license is published) | https://huggingface.co/BooBooWu/Vec2Face |
| FDDB | **No license found** (official site unreachable; tech report states none) | **Unclear — treat as No** | **EVAL-ONLY** at most; do not train on it | http://vis-www.cs.umass.edu/fddb/ |
| SynAdult | Custom terms — "Open research use, non-commercial" | **No** | **BANNED** | https://huggingface.co/datasets/MAli-Farooq/SynAdult-Mulmodality-Face-Dataset |
| FLUXSynID | CC BY-NC 4.0 + FLUX.1 [dev] non-commercial license | **No** | **BANNED** | https://zenodo.org/records/15172770 |
| Digi2Real | Custom agreement — non-commercial research use only | **No** | **BANNED** | https://www.idiap.ch/en/dataset/digi2real |
| Axonlabs face-recognition dataset (89K selfies/videos, 5,600+ people) | Commercial license via paid purchase (quote-only, no public price) | **Yes — if purchased** | **PAID OPTION, NOT PURCHASED** (zero-spend rule) | https://www.kaggle.com/datasets/axondata/face-recognition-dataset-selfies-videos |

## 1. WIDER FACE — EVAL-ONLY

- **License:** CC BY-NC-ND 4.0, as listed on the official Hugging Face dataset card
  (`CUHK-CSE/wider_face`, "Licensing Information: Creative Commons
  Attribution-NonCommercial-NoDerivatives 4.0 International"). The official project page
  (http://shuoyang1213.me/WIDERFACE/) as fetched on 2026-11-21 shows **no license
  section at all**; a third-party audit (computervisiononline.com) reports it previously
  ended with "Creative Common License (cc by-nc-nd)" with no version given.
- **Key term (WIDER Face Challenge terms and conditions):** "The datasets are released
  for academic research only and it is free to researchers from educational or research
  institutions for non-commercial purposes. When downloading the dataset you agree not to
  reproduce, duplicate, copy, sell, trade, resell or exploit for any commercial purposes,
  any portion of the images and any portion of derived data."
  (https://xieqiaokang.com/snapshot/wider-challenge/terms_and_conditions_2019.html)
- **Verdict:** Research-only, non-commercial, and the ND clause bars derivatives. Use as
  a detection **benchmark only** (it is the standard face-detection benchmark); never
  train a shipped model on it.

## 2. Open Images V7 (Google) — TRAIN (detection)

- **License:** Verified on the official V7 description page itself:
  "The annotations are licensed by Google LLC under CC BY 4.0 license. The images are
  listed as having a CC BY 2.0 license." Both CC BY licences permit commercial use with
  attribution.
- **Key caveat (same page):** "Note: while we tried to identify images that are licensed
  under a Creative Commons Attribution license, we make no representations or warranties
  regarding the license status of each image and you should verify the license for each
  image yourself." The image-ID files record each image's Flickr license URL and author,
  so per-image verification/attribution is doable — keep the OID image ID and source
  reference in the training manifest for every image used.
- **What it gives this project:** ~9M Flickr images; 16M boxes over 600 classes on 1.9M
  images, including `Person` and human-body-part classes (boxes for body parts were drawn
  on 95,335 images). No identity labels — detection only, not the embedding head.
- **Verdict:** Commercial-safe for training the detection head, with attribution and the
  per-image verification caveat above.

## 3. MIAP — Open Images Extended — TRAIN (person boxes)

- **License:** CC BY 4.0, per Google's official MIAP data card: "LICENSE TYPE(S):
  CC-BY-4.0 … You are free to share and adapt. Attribution required."
- **What it is:** 100,000 Open Images V6 images with exhaustive bounding boxes for every
  visible person (useful for person detection and fairness/diversity auditing). Images are
  accessed separately (OID V6, CC BY 2.0 listed).
- **Acceptable-use condition (data card):** the perceived-gender / perceived-age
  annotations are for fairness evaluation only — Google does not condone building gender
  or age classifiers from them. We only need the boxes, so this does not bite.
- **Verdict:** Commercial-safe for training (person-level detection). Note: boxes are
  whole-person, not face boxes.

## 4. FairFace — TRAIN (detection/diversity; no identity labels)

- **License:** CC BY 4.0 — stated in the official repo README ("License: CC BY 4.0",
  https://github.com/joojs/fairface; also mirrored at
  https://github.com/dchen236/FairFace and the Hugging Face card
  `HuggingFaceM4/FairFace`, `license: cc-by-4.0`).
- **What it is:** 108,501 face images balanced across 7 race groups, with race/gender/age
  labels. Images sourced from YFCC-100M (Flickr).
- **Limitation:** attribute labels only — **no identity labels**, so it cannot train the
  embedding/recognition head. Useful for detection training and for bias/diversity checks
  of the detector.
- **Verdict:** Commercial-safe for training, attribution required.

## 5. VGGFace2 — BANNED (non-commercial AND withdrawn)

- **License:** CC BY-NC-SA 4.0, per the TOSEM license-compliance audit of public image
  datasets ("FFHQ and VGGFace2 creators license their datasets using CC-NC-SA-4.0",
  https://ar5iv.labs.arxiv.org/html/2111.02374). The predecessor VGG-Face v1 licence.txt
  states CC BY-NC 4.0. Either way: non-commercial, share-alike.
- **Withdrawn:** the official Oxford page now states: "The download links for the
  VGGFace2 dataset are no longer available from this website."
  (https://www.robots.ox.ac.uk/~vgg/data/vgg_face2/)
- **Verdict:** Non-commercial and no longer distributed by its authors. Do not use —
  not even via third-party mirrors/torrents.

## 6. CASIA-WebFace — BANNED

- **License:** Custom database release agreement (Institute of Automation, Chinese
  Academy of Sciences), not a CC licence.
- **Key term:** "Any one or group is allowed to use this database for educational or
  noncommercial use free of charge." Rule 1: "Researcher shall use the Database only for
  noncommercial research and educational purposes." The agreement also notes "The images
  in the Database may be subject to copyright" and requires a signed agreement.
  (http://www.cbsr.ia.ac.cn/english/casia-webFace/casia-webfAce_AgreEmeNtS.pdf)
- **Verdict:** Research-only. Do not use for commercial training. Note: CASIA-WebFace is
  also the training data behind several synthetic generators (DCFace, IDiff-Face
  variants), which taints their provenance.

## 7. CelebA — BANNED

- **License:** Custom MMLAB agreement on the official page (no standard CC licence is
  named on the page; some third-party lists label it CC BY-NC-SA 4.0, but the agreement
  is the operative text).
- **Key term:** "The CelebA dataset is available for non-commercial research purposes
  only." / "You agree not to reproduce, duplicate, copy, sell, trade, resell or exploit
  for any commercial purposes, any portion of the images and any portion of derived
  data." / "The face identities are released upon request for research purposes only."
  (https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html)
- **Verdict:** Non-commercial research only; identities research-only even for access.
  Do not use.

## 8. FFHQ — BANNED

- **License:** CC BY-NC-SA 4.0, per the TOSEM license audit
  (https://ar5iv.labs.arxiv.org/html/2111.02374) and the licence table in
  "LARGE: Latent-Based Regression through GAN" (arXiv:2107.11186), which lists
  "FFHQ — CC BY-NC-SA 4.0".
- **Why it matters here:** FFHQ is the base training data for several synthetic-face
  generators (IDiff-Face, StyleGAN lineage), so its non-commercial terms propagate into
  the provenance question for those generators' outputs.
- **Verdict:** Non-commercial. Do not use for commercial training.

## 9. DigiFace-1M (synthetic identities) — BANNED

- **License:** Research Use of Data Agreement v1.0 (R-UDA), Microsoft — read in full at
  https://github.com/microsoft/DigiFace1M/blob/main/LICENSE. GitHub lists the repo
  licence as "Other (NOASSERTION)". The README states: "The DigiFace-1M dataset can be
  used for **non-commercial** research".
- **Key term (§2.1):** "You agree that you will use the Data solely for Computational
  Use for non-commercial research. … you may not use the Data or any Results in any
  commercial offering, including as part of a product or service (or to improve any
  product or service) you use or provide to others." And §5.5 defines "Results" to
  explicitly include: "Artificial intelligence models trained on Data … are Results."
- **Verdict:** This is the most explicit ban in the whole list — it names trained models
  and forbids their commercial use. Synthetic does **not** mean commercially free.
  Do not train on DigiFace-1M. (The CemiFace paper notes the legitimate commercial
  route is to *render your own* images from a 3DMM following the DigiFace pipeline,
  not to use their data.)

## 10. IDiff-Face (synthetic identities) — BANNED

- **License:** CC BY-NC-SA 4.0. The official repo README states: "This project is
  licensed under the terms of the Attribution-NonCommercial-ShareAlike 4.0
  International (CC BY-NC-SA 4.0) license. Copyright (c) 2023 Fraunhofer Institute for
  Computer Graphics Research IGD Darmstadt." (https://github.com/fdbtrs/IDiff-Face)
- **Provenance note:** its diffusion models are trained on FFHQ (CC BY-NC-SA 4.0) and
  CASIA-WebFace (research-only).
- **Verdict:** Non-commercial. Do not use for commercial training.

## 11. GANDiffFace (synthetic identities) — BANNED

- **License:** Custom signed "License Agreement for Research Use of Synthetic Face
  Generator: GANDiffFace" (Universidad Autónoma de Madrid).
- **Key term (§4):** the licence is granted "for research use only, for a period of
  2 years … renewable upon the discretion of LICENSOR". §4.3: "GANDiffFace will only
  be used for research purposes and will not be used nor included in commercial
  applications in any form." §4.5: if not renewed after 2 years, "the license will
  expire and LICENSEE shall permanently destroy all copies of GANDiffFace."
  (https://bidalab.eps.uam.es/static/licenses/GANDiffFace_License.pdf)
- **Verdict:** Research-only, time-limited, signed agreement required. Do not use.

## 12. DCFace (synthetic identities) — BANNED (no licence stated)

- **License:** **None found.** The official repo (https://github.com/mk-minchul/dcface,
  read in full 2026-11-21) has **no LICENSE file** (root files: `assets`, `dcface`,
  `.gitignore`, `README.md`, `install.sh`, `requirements.txt`) and the README states no
  licence or use terms for either the code or the released synthetic dataset (Google
  Drive links). Web searches for a DCFace licence returned nothing.
- **Provenance note:** the repo's own "Training generator" section instructs users to
  "Download casia webface dataset" — the generator is trained on research-only
  CASIA-WebFace.
- **Verdict:** No licence = no permission granted (all rights reserved by default), and
  the upstream training data is research-only anyway. Treat as banned unless/until the
  authors publish a licence. Could be worth emailing the authors (MSU) to ask.

## 13. Vec2Face / HSFace (synthetic identities) — BANNED (no licence stated)

- **License:** **None found.** No licence is stated on the Hugging Face model card
  (https://huggingface.co/BooBooWu/Vec2Face, read in full), the project page
  (https://haiyuwu.github.io/vec2face.github.io/, read in full), or the paper
  (arXiv:2409.02979). The HSFace datasets live at
  `huggingface.co/datasets/BooBooWu/Vec2Face` — that page could **not** be checked: it
  returned HTTP 429 on 2026-11-21 (see "Could not verify" below), so a licence tag
  there, if any, is unconfirmed.
- **Provenance note:** the released weights include ArcFace/MagFace models trained on
  Glint360K (per the model card's download list).
- **Verdict:** Unverifiable = unusable for a commercial product. Treat as banned
  unless/until a licence is published. This is the most promising lead to re-check
  (strongest synthetic results: HSFace300K), e.g. by asking the authors (Notre Dame /
  ANU) directly.

## 14. FDDB — EVAL-ONLY at most (no licence found)

- **License:** **None found.** The official site (http://vis-www.cs.umass.edu/fddb/) could
  not be reached from this VM on 2026-11-21 (DNS/resolution failure — see "Could not
  verify" below), and the 2010 technical report (Jain & Learned-Miller,
  UM-CS-2010-009) states no licence or terms of use. The images derive from LFW
  ("Faces in the Wild"), which itself carries no clear licence.
- **Warning:** a Roboflow Universe re-host labels FDDB "CC BY 4.0"
  (https://universe.roboflow.com/fddb/face-recognition-3olze) — that is a third-party
  re-label, not the authors' terms, and cannot be relied on.
- **Verdict:** Small (2,845 images / 5,171 faces) and licence-unclear. Eval-only at most;
  do not train a shipped model on it.

## 15. SynAdult (synthetic identities) — BANNED

- **License:** Custom terms on the Hugging Face dataset card
  (https://huggingface.co/datasets/MAli-Farooq/SynAdult-Mulmodality-Face-Dataset):
  "License: Open research use, non-commercial". Ethics & Licensing section: "Released
  for research and educational purposes only. Redistribution and commercial use are not
  permitted without written consent." (Farooq et al., IEEE Access 2025; the *paper*
  itself is CC BY 4.0, but the *dataset* terms above govern the data.)
- **Verdict:** Non-commercial. Do not use for commercial training.

## 16. FLUXSynID (synthetic identities) — BANNED

- **License:** CC BY-NC 4.0, per the Zenodo record
  (https://zenodo.org/records/15172770): "This dataset is licensed under the Creative
  Commons Attribution Non Commercial 4.0 International (CC BY-NC 4.0) license."
  Double ban: the images were generated with FLUX.1 [dev] (Black Forest Labs), "made
  available under their Non-Commercial License", and Zenodo warns users are responsible
  for complying with the FLUX.1 [dev] licence.
- **What it is:** 14,889 synthetic identities, each with a document-style image + three
  live-capture variants (Ismayilov et al., arXiv:2505.07530).
- **Verdict:** Non-commercial twice over. Do not use for commercial training.

## 17. Digi2Real (synthetic identities) — BANNED

- **License:** Custom agreement — the official Idiap page states: "Digi2Real dataset is
  published for non-commercial research use only, please check the license agreement."
  (https://www.idiap.ch/en/dataset/digi2real; also Zenodo record 14066541.)
- **What it is:** 20,000 synthetic identities, realism-transfer enhanced DigiFace renders
  (George & Marcel, WACV 2025, arXiv:2411.02188). Note for the record: Digi2Real-20K
  trained supervised reaches 98.58% LFW — synthetic identity data *can* work well;
  the licence, not the quality, is the blocker here.
- **Verdict:** Non-commercial research only. Do not use for commercial training.

## 18. Axonlabs face-recognition dataset — PAID OPTION, NOT PURCHASED

- **What it is:** 89,000+ selfies and videos from 5,600+ real people (14 images per
  person across conditions + 2 videos each: zoom-in and head turn), with structured
  demographics/device metadata. A second dataset (Selfie + Official ID Photo) has
  12,000+ people / 150,000+ images. Vendor claims all data collected with participant
  consent and GDPR-compliant.
  (https://www.kaggle.com/datasets/axondata/face-recognition-dataset-selfies-videos;
  https://www.kaggle.com/datasets/axondata/selfie-and-official-id-photo-dataset-18k-images)
- **License / price — checked 2026-11-21:** the Kaggle page states "Commercial license
  for immediate download" but gives NO price: "Full version of dataset is availible for
  commercial usage — leave a request on our website Axonlabs to purchase the dataset."
  Two aggregator pages confirm contact-for-pricing only (theaireport.ai: "Contact-for-
  pricing / Enterprise pricing"; XIX.AI: "Pricing information is not detailed on the
  main website, requiring contact for quotes"). The free Kaggle/Hugging Face downloads
  are SAMPLES only — the full commercial version is a separate paid purchase (one HF
  README carries a cc-by-4.0 tag on the sample; do not mistake that for the full
  dataset's terms).
- **Verdict:** A genuine commercial route exists, but the price is unknown and can only
  be obtained by submitting a request on axonlabs.pro (outward vendor contact — NOT
  done; needs Zain's approval). Nothing purchased, per the zero-spend rule. If Zain
  ever wants a price, the ask goes through the Axonlabs request form.

## 19. v2 recognition path — EVALUATED 2026-11-21 (self-supervised embeddings)

**The idea:** train the embedding head without any identity labels, by self-supervised
contrastive learning (SimCLR-style) on UNLABELLED face crops from Open Images V7
(CC BY 2.0 — commercially cleared, §2). Two augmented views of the same crop = positive
pair; different crops = negatives. No identity dataset needed, so no licence blocker.

**Honest evaluation — the papers do NOT show this is production-ready.** The
LatentFace paper (arXiv:2309.08273, Table 2, face verification on LFW, frozen
features) reports: SimCLRv2 **63.38%**, PCL **67.50%**, best self-supervised method
(LatentFace itself, generative 3D-aware diffusion) **72.05%** LFW accuracy. Supervised
ArcFace-style models score ~99.8% on the same benchmark. Self-supervised face
verification "works" only in the research sense — it is ~28 points behind supervised,
because plain contrastive learning treats two different photos of the SAME person as a
negative pair. A 72%-LFW embedding is not good enough as a standalone allowlist: with a
fail-closed threshold most enrolled faces would still match (multi-photo enrolment
helps), but the margin for a stranger falsely matching is far too thin for a privacy
product. (VCL numbers were not verified in this check — no VCL figures are claimed here.)

**What WOULD make the free route viable (recommended v2 plan):**
1. **SSL pretrain** the encoder on OID unlabeled face crops (legal, free) — learns
   general face features.
2. **Supervised fine-tune** on a SMALL consented labelled set (friends/family with
   written consent, e.g. 20–50 people × 10–20 photos each) with ArcFace loss — this is
   the step that teaches identity discrimination and closes most of the gap. Small-scale
   and 100% clean.
3. **Video-track pseudo-labels** as a free extra signal: faces tracked in one video
   track are the same person (positives), different tracks are negatives — genuinely
   same-person-different-pose pairs, which plain SimCLR lacks.
4. Evaluate the fine-tuned embedding on a held-out consented set before shipping:
   require high precision at the allowlist threshold (false-match rate near zero);
   fail-closed (blur unless confident match) stays mandatory.

**Bottom line for v2:** pure self-supervised contrastive is a research result, not a
shipping recognition model. The clean, free, shippable path is SSL pretrain (OID) +
consented fine-tune. Axonlabs (§18) remains the buy-it shortcut if Zain ever approves
spend. ONOT's licence was not checked — not needed while the hybrid route exists.

## Note: SFace (OpenCV Zoo) — a model, not a dataset

SFace is sometimes listed alongside synthetic face datasets, but it is a face
*recognition model*, not training data. It is relevant as a possible reference/teacher
route for the embedding head: OpenCV Zoo distributes the SFace weights
(`face_recognition_sface_2021dec.onnx`, 128-dim embeddings) under an explicit
**Apache-2.0** grant — the only face-recognition weights found with an explicit
commercial licence on the weights themselves
(https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface;
confirmed by multiple independent audits, e.g.
https://pkg.go.dev/github.com/leandroveronezi/go-onnxface and
https://github.com/anas-rz/ForensiX). **Caveat:** SFace was trained on research-only
data (MS-Celeb-1M / CASIA-WebFace / VGGFace2 lineage); whether training-data terms
carry over to trained weights is legally unsettled, so get counsel's view before
relying on it in a shipped product. YuNet (detection, MIT weights) is the matching
OpenCV Zoo detector.

## Could not verify

- **Vec2Face / HSFace licence tag on Hugging Face:** the dataset page
  (https://huggingface.co/datasets/BooBooWu/Vec2Face/tree/main/HSFaces) returned
  HTTP 429 (rate-limited) on 2026-11-21 after 3 attempts; the model card, project page
  and paper were all read and state no licence. Re-check the dataset page later, or ask
  the authors.
- **FDDB official terms:** http://vis-www.cs.umass.edu/fddb/index.html failed to resolve
  from this VM on 2026-11-21 (upstream fetch failure); the tech report and mirrors state
  no licence. The site may state terms that this check could not see.
- **DCFace licence:** no licence file or terms exist in the public repo as read on
  2026-11-21; nothing further to check short of contacting the authors.
- **VGGFace2 exact licence variant:** the TOSEM audit records CC BY-NC-SA 4.0; the
  VGG-Face v1 licence.txt records CC BY-NC 4.0; the VGGFace2 licence file itself is no
  longer hosted (dataset withdrawn). The verdict (non-commercial) is the same either way.

## BOTTOM LINE

A clean commercial path exists for the **detection** head but **not** for the
**recognition/embedding** head. Open Images V7 (annotations CC BY 4.0, images listed
CC BY 2.0), MIAP (CC BY 4.0) and FairFace (CC BY 4.0) are all cleared for commercial
training with attribution (OID carries a per-image verification caveat), and WIDER FACE
remains available as an eval-only benchmark — so v1 can be built detection-first on
fully licensed data. For identity-labelled training data, there is no clean commercial
option among the public datasets checked: every real identity dataset is research-only
or withdrawn (VGGFace2, CASIA-WebFace, CelebA, FFHQ), and every synthetic identity
dataset is either explicitly non-commercial (DigiFace-1M's R-UDA even names trained
models and bans their commercial use; IDiff-Face is CC BY-NC-SA; GANDiffFace is a
signed research-only agreement) or publishes no licence at all (DCFace, Vec2Face/HSFace).
So **v1 is detection-first**: ship detection + blur on the cleared data, and open the
embedding head later via one of (a) rendering our own synthetic identities with a
3DMM pipeline, (b) a small consented real-face collection, (c) a paid commercially
licensed dataset, (d) SFace's Apache-2.0 weights as a reference/teacher (counsel to
confirm), or (e) asking the Vec2Face/DCFace authors for a commercial licence.

**Update 2026-11-21 (v2 recognition leads, verified):** three more synthetic identity
datasets checked and REJECTED as non-commercial — SynAdult, FLUXSynID (CC BY-NC 4.0 +
FLUX.1 [dev] non-commercial), Digi2Real (non-commercial research only) — see §§15–17.
Axonlabs (§18) is a genuine paid commercial route (89K selfies/videos, 5,600+ people)
but the price is not public anywhere (contact-for-pricing / enterprise only); nothing
purchased, per the zero-spend rule. The free v2 path — self-supervised contrastive
embeddings on unlabelled OID crops — was evaluated honestly (§19): the best published
self-supervised face-verification result is 72.05% LFW (LatentFace) vs ~99.8%
supervised, so pure SSL is NOT production-ready for the allowlist on its own. The
recommended clean v2 route is SSL pretrain on OID crops + supervised fine-tune on a
small consented labelled set (friends/family, written consent), with video-track
pseudo-labels as a free extra signal.
