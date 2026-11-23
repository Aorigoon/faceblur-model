# All-in-one blur model — phased plan

Zain, 23 Nov 2026. "Ahista ahista" — one model that grows capability step by step.
No phase starts before the previous one is good, and every phase starts with
discussion + Zain's approval.

## Vision

One model inside KapShorts. One backbone, multiple heads. The user chooses
what to blur: faces, nudity, and later more. Everything runs on-device —
no image ever leaves the phone.

## Phase 1 — v5: vlog blur, perfected (NOW)

- Goal: the vlog blur works. Tight head-only boxes (rule v2.0), crowd
  recall, stable tracking.
- Status: data ready — 18,590 crowd images (rule v2.0, head only, eye-check
  placement precision 99.7%) + v4 train = 77,329 images. Training starts
  28 Nov on the GPU refresh (~3.4h for 8 epochs).
- The v5 boxes WILL be smaller: median box area is 0.571x v4 (43% smaller),
  and the labels sit on the head, not the body. Whether crowd recall holds
  with smaller boxes is what the v5 eval measures — that is the open question.
- Ship criteria (to agree before shipping): TRUE flicker target on all 5
  eval clips (4 street + vlogger), crowd recall, no recognizable face in
  still frames.

## Phase 2 — Allowlist (recognition): the vlogger stays sharp

- Why next: the vlogger test shows our own face gets blurred too. The product
  is incomplete until the creator + friends stay sharp.
- Approach (already identified): self-supervised pretrain on unlabeled faces
  + small consented fine-tune. An embedding head on the same backbone.
- Data: consented only. VGGFace2 / CelebA / FFHQ stay banned. A paid
  dataset (e.g. Axonlabs) only with Zain's approval — zero-spend rule.
- Privacy: embeddings stored on-device only, with consent flows
  (GDPR Art. 9 / Illinois BIPA — see the research report).

## Phase 3 — Selective content blur: nudity / soft-porn auto-blur

- The beach scenario: a vlogger films on a beach in the US or Europe; people
  behind are nude or semi-nude; the app blurs those persons/regions
  automatically while other faces stay visible.
- User control: a menu — blur faces / blur nudity / both. The user chooses.
- Approach: a classification head on the same backbone (per-person-box NSFW
  score). Two routes:
  a. Teacher-labelling: an existing open NSFW classifier labels our own clean
     person data; the student learns; the teacher never ships. Candidate
     teachers — license AND data provenance MUST be verified first:
     NudeNet, LAION CLIP-based NSFW classifier, Yahoo open_nsfw.
  b. Consented dataset: fine-tune on a cleanly licensed dataset, if one
     exists. None identified yet — this is the gating question for the phase.
- Honest hard parts:
  1. Data. NSFW training data with clean consent + a clear licence is the
     crux. Most public NSFW datasets are scraped with unclear consent —
     do NOT use any without verification.
  2. Eval. Needs a clean eval set of NSFW-adjacent images; sourcing it
     legally is part of the phase, not an afterthought.
  3. False positives. Swimwear vs nudity is a genuinely hard boundary. The
     eval must measure the FP rate on beach/swimwear images specifically —
     a beach vlog where everyone is in swimwear must NOT blur everyone.
- Privacy: on-device only. This matters MORE here than anywhere — sensitive
  images must never leave the phone.

## Phase 4 — More user-chosen blurs (later)

- Children-only mode (blur minors, keep adults) — needs age estimation;
  hard, and the eval-data problem is worse (no child images without consent).
- Licence plates, screens/documents, user tap-to-blur ("is shakhs ko blur karo").
- Each is a new head or a rule on existing outputs — not a new model.

## Architecture (stays)

- One backbone + heads. The param budget grows carefully; phone-friendly
  stays the constraint (INT8, a few MB).
- Every phase: data (licence verified) → train → eval on the fixed clips →
  ship decision by Zain.

## Rules that never change

- On-device only. Eval clips never train. Licences verified before use.
- No purchases without approval. Each phase starts with discussion.

## Order

v5 (now) → allowlist → nudity blur → more.
