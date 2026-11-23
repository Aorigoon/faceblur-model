#!/usr/bin/env python3
"""
Face tracker — temporal consistency around the face-blur model.

Lightweight CPU logic, NOT a second model. numpy + PIL only (no
OpenCV). Wraps the per-frame face detections and guarantees:

  * The video is NEVER cut or rejoined: frames are processed strictly
    in stream order. update() is called once per frame; apply_blur()
    paints the blur onto that frame and returns it. No reordering,
    no dropped frames, no re-encode boundaries.
  * FAIL-CLOSED blur: a face that was seen keeps its blur through
    detection gaps (grace period, default 0.6 s) and through
    prediction-only frames. A face must NEVER flash unblurred.
  * Persistent IDs: detect at 2-5 fps, track every frame in between
    with a constant-velocity prediction + EMA smoothing.
  * Re-ID: a face that leaves and re-enters is matched by embedding
    cosine similarity against recently-lost tracks (10 s window) and
    gets its old ID + allowlist decision back. When no embeddings are
    available (v1 model), position-based re-ID (IoU vs the lost
    track's predicted box) is used as a fallback.
  * Allowlist: a face whose embedding matches the user's allowlist is
    NOT blurred. No embedding / no match -> blurred (fail-closed).

Typical app loop (30 fps video, detection every 6th frame ~ 5 fps):

    tracker = FaceTracker(fps=30.0)
    for frame in video_stream:                      # in order, no cuts
        dets = model.detect(frame) if frame_i % 6 == 0 else []
        blur_boxes = tracker.update(dets, frame_time_s)
        frame = tracker.apply_blur(frame, blur_boxes)
        write(frame)

Detections are dicts: {"box": [x1, y1, x2, y2], "score": float,
"embedding": np.ndarray(128,) or None}. update() also accepts an
empty list / None on prediction-only frames.
"""

import math
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# v2: a detection wider than this fraction of the frame width (or
# taller than this fraction of the frame height) is dropped — a real
# face that big is inches from the lens; in practice these are the
# giant false-positive boxes that smeared dense crowds in v1
# (EVAL-REPORT.md §5). Configurable per tracker via max_box_frac.
DEFAULT_MAX_BOX_FRAC = 0.6


def box_iou(a, b):
    """IoU of two xyxy boxes (lists/arrays of 4 floats)."""
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(x2 - x1, 0.0) * max(y2 - y1, 0.0)
    area_a = max(a[2] - a[0], 0.0) * max(a[3] - a[1], 0.0)
    area_b = max(b[2] - b[0], 0.0) * max(b[3] - b[1], 0.0)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def cosine_sim(a, b):
    """Cosine similarity of two 1-D vectors (0.0 if either is zero)."""
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class Track:
    """One tracked face: smoothed box, velocity, embedding, state."""

    __slots__ = ("id", "box", "vel", "embedding", "allowlisted",
                 "allow_name", "last_seen_t", "created_t", "missed_s",
                 "n_seen", "state", "last_det_box")

    def __init__(self, track_id, box, t, embedding=None,
                 allowlisted=False, allow_name=None):
        self.id = track_id
        self.box = np.array(box, dtype=np.float64)  # smoothed xyxy
        # Last box actually MEASURED (post-EMA, at the last
        # detection). self.box drifts under velocity prediction
        # during grace; this stays anchored to where the person was
        # last SEEN — the re-ID anchor for reid_last_det (see
        # FaceTracker docstring). Updated in update_measurement and
        # _restore only, never by predict().
        self.last_det_box = np.array(box, dtype=np.float64)
        self.vel = np.zeros(4, dtype=np.float64)    # px/s per coord
        self.embedding = embedding                  # (128,) or None
        self.allowlisted = allowlisted
        self.allow_name = allow_name
        self.last_seen_t = t
        self.created_t = t
        self.missed_s = 0.0
        self.n_seen = 1
        self.state = "active"  # active | grace | lost

    def predict(self, dt):
        """Constant-velocity prediction for a prediction-only step."""
        self.box = self.box + self.vel * dt

    def update_measurement(self, box, t, alpha, vel_alpha,
                           embedding=None):
        """EMA-smooth the box towards the new measurement; update the
        velocity with a SMALLER gain (classic alpha-beta filter: the
        velocity gain must be much lower than the position gain, or
        measurement noise gets amplified into per-frame wobble —
        the residual is divided by dt, so noisy velocity is the
        main jitter source). Also updates the running embedding."""
        prev = self.box.copy()
        dt = max(t - self.last_seen_t, 1e-6)
        measured = np.array(box, dtype=np.float64)
        self.box = alpha * measured + (1.0 - alpha) * self.box
        self.last_det_box = self.box.copy()
        inst_vel = (measured - prev) / dt
        self.vel = vel_alpha * inst_vel + (1.0 - vel_alpha) * self.vel
        if embedding is not None:
            if self.embedding is None:
                self.embedding = embedding.astype(np.float64)
            else:
                avg = 0.5 * self.embedding + 0.5 * embedding
                n = np.linalg.norm(avg)
                self.embedding = avg / n if n > 0 else avg
        self.last_seen_t = t
        self.missed_s = 0.0
        self.n_seen += 1
        self.state = "active"


class FaceTracker:
    """Persistent face IDs + fail-closed blur boxes across frames."""

    def __init__(self, fps=30.0, ema_alpha=0.5, vel_alpha=0.15,
                 grace_period_s=0.6,
                 reid_window_s=10.0, reid_thresh=0.55,
                 iou_thresh=0.3, allowlist=None, allow_thresh=0.6,
                 pad_frac=0.15, min_track_hits=1,
                 max_box_frac=DEFAULT_MAX_BOX_FRAC,
                 centre_gate=0.0, reid_predict=False,
                 reid_last_det=False, freeze_grace=False,
                 freeze_after_s=0.15):
        """
        fps: video frame rate (used to convert frame counts to seconds
            when update() is given a frame index instead of a time).
        ema_alpha: box smoothing factor (0.5 = half new, half old).
            Lower = smoother but laggier.
        vel_alpha: velocity smoothing factor (alpha-beta filter).
            Kept much smaller than ema_alpha (0.15): the velocity is
            estimated from noisy measurements divided by dt, so a
            large gain turns detection noise into per-frame wobble.
        grace_period_s: keep blurring a missed face for this long
            after its last detection (fail-closed). Default 0.4 s.
            Production rule of thumb: >= 3x the detection interval
            (0.6 s at 5 fps) so two consecutive dropped detections
            still cannot flash a face unblurred.
        reid_window_s: how long a lost track stays matchable for re-ID.
        reid_thresh: cosine similarity needed to restore a lost track.
        iou_thresh: IoU needed to match a detection to a live track
            (and, as a fallback, to a lost track when no embeddings
            are available).
        allowlist: optional dict {name: 128-d embedding}; a face
            matching an entry above allow_thresh is NOT blurred.
        pad_frac: blur box is expanded by this fraction on each side
            so tracking error cannot expose a face edge.
        min_track_hits: detections needed before a track starts
            blurring (1 = blur from the first detection; raise to 2
            to suppress single-frame false positives — but a real
            face then flashes for one detection cycle, so 1 is the
            fail-closed default).
        max_box_frac: v2 max-box filter — detections wider than this
            fraction of the frame width (or taller than this fraction
            of the frame height) are dropped as giant false positives.
            Only applies when update() is given frame_size.
        centre_gate: v4-tracking association gate — 0.0 disables it.
            When > 0, a detection may only match a live track if the
            distance between the two box centres is <= centre_gate
            times the track box's geometric-mean size (sqrt(w*h)).
            WHY: v4 upper-part boxes are BIG, so two different
            people standing close have heavily overlapping boxes and
            IoU alone mismatches them (track theft -> the robbed
            track expires -> flicker). Centres are far more
            discriminative than overlap for big boxes. 0.75 is the
            measured value (eval/TRACKING-REPORT.md): a walking
            person moves well under 0.75 box-sizes between detect
            frames, while a neighbouring person sits ~1 box-size
            away. No appearance term: the v4 model has no embedding
            head (with_embed=False), so there is nothing to match on
            but geometry + motion.
        reid_predict: v4-tracking — when True, position-based re-ID
            predicts each lost track's box forward from its last
            seen time with its constant velocity (capped at 2 s)
            before the IoU test, instead of matching against the
            stale frozen box. WHY: a lost track's box freezes at its
            last detection while the person keeps walking, so the
            stale box drifts away from the person and re-ID fails
            (new id issued = ID switch). Predicting forward restores
            more tracks.
            VERDICT (eval/TRACKING-REPORT.md §2b): PROVEN HARMFUL —
            ID switches 29 -> 901, re-ID restores DOWN 12%. The
            velocity estimate is too noisy to extrapolate. OFF.
        reid_last_det: grace-fix round — when True, position-based
            re-ID matches against the lost track's LAST DETECTION
            box (where the person was actually seen) instead of the
            box at expiry, which has drifted under velocity
            prediction through the whole grace period. WHY: at
            2.0 s grace the drifted expiry box is far from the
            person, so re-ID fails and a new ID is issued (hidden
            flicker); the hidden-pairing evidence (781 pairs on
            last-det boxes vs 74 proxy switches on drifted boxes,
            eval/GRACE-REPORT.md §2) says the last-seen position is
            the better anchor. Takes precedence over reid_predict
            when both are set.
            VERDICT (eval/GRACE-FIX-REPORT.md): HELPS at long grace
            — TRUE 0.0428 → 0.0392 (−8%) at 2.0 s, hidden flicker
            ELIMINATED (pairs 1,359 → 7), re-ID restores +74%; at
            1.0 s grace a wash on TRUE (+3%, total unblurred still
            −5%) whose value is honesty (hidden = 0). Adds ~nothing
            on top of freeze_grace (same drift problem, two ends).
            Ship WITH freeze_grace; combined TRUE 0.0309 is the new
            best honest config.
        freeze_grace: grace-fix round — when True, a track's box
            STOPS being velocity-predicted once it has missed
            freeze_after_s seconds of detections (i.e. during
            grace), and stays frozen at its last predicted position
            instead of drifting further. WHY: the velocity estimate
            is noisy, so extrapolating it for up to 2 s moves the
            blur box away from the person — live matching AND re-ID
            both fail more (re-ID restores fell 53% from 1.0 s to
            2.0 s grace, eval/GRACE-REPORT.md §1). A frozen box
            lags a walking person but stays near the last-seen
            position; with the 15% pad and over-blur-as-success,
            that trade is worth testing.
            VERDICT (eval/GRACE-FIX-REPORT.md): the big win — TRUE
            0.0428 → 0.0314 (−27%) at 2.0 s grace (−9% at 1.0 s);
            lost events −17% (live matching during grace works
            better with a frozen box); stale box-seconds −34% (no
            linger cost — it IMPROVES the trade-off). Combined with
            reid_last_det: TRUE 0.0309, the new best honest config.
            Still NOT shippable (925 flicker events, max gap 2.0 s)
            — the remaining gaps are detection dropouts >2 s.
        freeze_after_s: with freeze_grace, how long after the last
            detection the box keeps being velocity-predicted before
            it freezes. 0.15 s covers one 10 fps detect interval
            (0.1 s) plus a frame or two, so the freeze starts just
            after the first MISSED detection — prediction between
            detections (where the person barely moves) is kept.
            Cadence-dependent: at 5 fps detect use ~0.25 s.
        """
        self.fps = float(fps)
        self.ema_alpha = float(ema_alpha)
        self.vel_alpha = float(vel_alpha)
        self.grace_period_s = float(grace_period_s)
        self.reid_window_s = float(reid_window_s)
        self.reid_thresh = float(reid_thresh)
        self.iou_thresh = float(iou_thresh)
        self.allowlist = allowlist or {}
        self.allow_thresh = float(allow_thresh)
        self.pad_frac = float(pad_frac)
        self.min_track_hits = int(min_track_hits)
        self.max_box_frac = float(max_box_frac)
        self.centre_gate = float(centre_gate)
        self.reid_predict = bool(reid_predict)
        self.reid_last_det = bool(reid_last_det)
        self.freeze_grace = bool(freeze_grace)
        self.freeze_after_s = float(freeze_after_s)
        self.n_dropped_oversize = 0  # v2: giant-FP filter count

        self.tracks = {}        # id -> Track (active + grace)
        self.lost = {}          # id -> Track (lost, still re-ID-able)
        self.next_id = 1
        self.frame_idx = 0
        self.events = []        # per-frame eval log (see log_event)

    # -- allowlist ----------------------------------------------------

    def _check_allowlist(self, embedding):
        """(allowlisted, name) for an embedding; (False, None) if the
        embedding is None or matches nothing (fail-closed: blur)."""
        if embedding is None or not self.allowlist:
            return False, None
        best_name, best_sim = None, -1.0
        for name, ref in self.allowlist.items():
            sim = cosine_sim(embedding, ref)
            if sim > best_sim:
                best_name, best_sim = name, sim
        if best_sim >= self.allow_thresh:
            return True, best_name
        return False, None

    # -- main update --------------------------------------------------

    def update(self, detections, t=None, frame_idx=None,
               frame_size=None):
        """Advance one frame. `detections` is a list of dicts
        {box, score, embedding?} — or None/[] on prediction-only
        frames (no new detection this frame). `t` is seconds; if
        omitted it is derived from frame_idx / fps. `frame_size`
        is (width, height) of the frame in pixels; when given, the
        v2 max-box filter drops detections wider than
        max_box_frac * width or taller than max_box_frac * height
        (giant false positives) — this is the single choke point
        every detection passes through, so the app path and
        eval_vlog.py both benefit automatically.

        Returns the list of blur boxes for THIS frame:
        [{"track_id": int, "box": [x1, y1, x2, y2], "allowlisted": bool}]
        — allowlisted faces are included with allowlisted=True and
        must NOT be blurred by the caller (apply_blur skips them).
        """
        if frame_idx is None:
            frame_idx = self.frame_idx
        if t is None:
            t = frame_idx / self.fps
        self.frame_idx = frame_idx + 1
        detections = list(detections or [])

        # 0) v2 max-box filter (choke point): drop giant FPs before
        #    any matching/tracking. Needs frame_size to judge scale.
        if frame_size is not None and detections:
            fw, fh = float(frame_size[0]), float(frame_size[1])
            kept = []
            for det in detections:
                b = det["box"]
                bw, bh = float(b[2] - b[0]), float(b[3] - b[1])
                if (bw > self.max_box_frac * fw
                        or bh > self.max_box_frac * fh):
                    self.n_dropped_oversize += 1
                    continue
                kept.append(det)
            detections = kept

        # 1) Predict every live track forward one frame step
        # (constant velocity). update() is called once per frame.
        # Grace-fix: with freeze_grace, a track that has missed
        # freeze_after_s of detections is FROZEN (no prediction) —
        # the noisy velocity must not drag the blur box away from
        # the person during a long grace (see __init__ docstring).
        step = 1.0 / self.fps
        for tr in self.tracks.values():
            tr.missed_s = t - tr.last_seen_t
            if self.freeze_grace and tr.missed_s > self.freeze_after_s:
                continue
            tr.predict(step)

        # 2) Greedy IoU matching: detections <-> live tracks.
        # v4-tracking: when centre_gate > 0, a pair must ALSO pass
        # the centre-distance gate (see __init__ docstring) — big
        # upper-part boxes of NEIGHBOURING people overlap heavily,
        # so IoU alone steals tracks in dense crowds.
        matched_tr, matched_det = set(), set()
        if detections and self.tracks:
            pairs = []
            for di, det in enumerate(detections):
                db = det["box"]
                dcx = (db[0] + db[2]) * 0.5
                dcy = (db[1] + db[3]) * 0.5
                for tid, tr in self.tracks.items():
                    tb = tr.box
                    if self.centre_gate > 0.0:
                        tcx = (tb[0] + tb[2]) * 0.5
                        tcy = (tb[1] + tb[3]) * 0.5
                        tw = max(tb[2] - tb[0], 1.0)
                        th = max(tb[3] - tb[1], 1.0)
                        gsize = math.sqrt(tw * th)
                        dist = math.hypot(dcx - tcx, dcy - tcy)
                        if dist > self.centre_gate * gsize:
                            continue
                    pairs.append((box_iou(db, tb), di, tid))
            pairs.sort(reverse=True)  # best IoU first
            for iou, di, tid in pairs:
                if iou < self.iou_thresh:
                    break
                if di in matched_det or tid in matched_tr:
                    continue
                matched_det.add(di)
                matched_tr.add(tid)
                det = detections[di]
                self.tracks[tid].update_measurement(
                    det["box"], t, self.ema_alpha, self.vel_alpha,
                    det.get("embedding"))

        # 3) Unmatched detections: re-ID against lost tracks, else new.
        # Tracks created/restored here are already logged ("new"/"reid")
        # and must not be logged again in step 5.
        logged = set()
        for di, det in enumerate(detections):
            if di in matched_det:
                continue
            emb = det.get("embedding")
            restored = self._try_reid(det, emb, t, frame_idx)
            if restored is not None:
                matched_det.add(di)
                logged.add(restored)
                continue
            allowlisted, name = self._check_allowlist(emb)
            tr = Track(self.next_id, det["box"], t, embedding=emb,
                       allowlisted=allowlisted, allow_name=name)
            self.tracks[self.next_id] = tr
            self._log(frame_idx, t, tr, "new",
                      blurred=not allowlisted)
            logged.add(self.next_id)
            self.next_id += 1

        # 4) Expire tracks past the grace period -> lost pool (re-ID).
        expired = [tid for tid, tr in self.tracks.items()
                   if tid not in matched_tr
                   and (t - tr.last_seen_t) > self.grace_period_s]
        for tid in expired:
            tr = self.tracks.pop(tid)
            tr.state = "lost"
            self.lost[tid] = tr
            self._log(frame_idx, t, tr, "lost", blurred=False)
        # Drop lost tracks older than the re-ID window.
        stale = [tid for tid, tr in self.lost.items()
                 if (t - tr.last_seen_t) > self.reid_window_s]
        for tid in stale:
            del self.lost[tid]

        # 5) Mark grace state + log this frame's events, build output.
        out = []
        for tid, tr in self.tracks.items():
            if tid in logged:
                ev = None  # already logged as "new"/"reid" this frame
            elif tid in matched_tr:
                ev = "update"
            else:
                tr.state = "grace"
                ev = "grace"
            blurred = (not tr.allowlisted
                       and tr.n_seen >= self.min_track_hits)
            if ev is not None:
                self._log(frame_idx, t, tr, ev, blurred=blurred)
            out.append({"track_id": tid,
                        "box": [float(v) for v in tr.box],
                        "allowlisted": tr.allowlisted})
        return out

    def _try_reid(self, det, emb, t, frame_idx):
        """Restore a lost track for this detection. Embedding cosine
        first; position (IoU vs the lost track's box) as a fallback
        when no embeddings are available. Returns the track id or None.
        """
        if not self.lost:
            return None
        best_tid, best_score = None, -1.0
        if emb is not None:
            for tid, tr in self.lost.items():
                if tr.embedding is None:
                    continue
                sim = cosine_sim(emb, tr.embedding)
                if sim > best_score:
                    best_tid, best_score = tid, sim
            if best_tid is not None and best_score >= self.reid_thresh:
                return self._restore(best_tid, det, t, frame_idx,
                                     f"reid(emb {best_score:.2f})")
        # Fallback: position-based re-ID (v1 model has no embeddings).
        # v4-tracking: with reid_predict, the lost track's box is
        # predicted forward with its velocity (dt capped at 2 s —
        # beyond that a walking person could be anywhere, and a wild
        # prediction simply fails the IoU test) instead of matching
        # the stale frozen box.
        # Grace-fix: with reid_last_det, match against the lost
        # track's LAST DETECTION box instead — the expiry box has
        # drifted under velocity prediction through the grace
        # period, while the last-seen position is the better anchor
        # (see __init__ docstring). Takes precedence over
        # reid_predict.
        best_tid, best_score = None, -1.0
        for tid, tr in self.lost.items():
            if self.reid_last_det:
                iou = box_iou(det["box"], tr.last_det_box)
            elif self.reid_predict:
                dt = min(max(t - tr.last_seen_t, 0.0), 2.0)
                pred_box = tr.box + tr.vel * dt
                iou = box_iou(det["box"], pred_box)
            else:
                iou = box_iou(det["box"], tr.box)
            if iou > best_score and iou >= self.iou_thresh:
                best_tid, best_score = tid, iou
        if best_tid is not None:
            return self._restore(best_tid, det, t, frame_idx,
                                 f"reid(iou {best_score:.2f})")
        return None

    def _restore(self, tid, det, t, frame_idx, how):
        tr = self.lost.pop(tid)
        tr.box = np.array(det["box"], dtype=np.float64)
        tr.last_det_box = tr.box.copy()
        tr.vel = np.zeros(4, dtype=np.float64)
        tr.last_seen_t = t
        tr.missed_s = 0.0
        tr.n_seen += 1
        tr.state = "active"
        if det.get("embedding") is not None:
            tr.embedding = det["embedding"].astype(np.float64)
        self.tracks[tid] = tr
        self._log(frame_idx, t, tr, how,
                  blurred=not tr.allowlisted)
        return tid

    # -- blur painting ------------------------------------------------

    def padded_box(self, box, img_w, img_h):
        """Expand a box by pad_frac on each side, clipped to the frame."""
        x1, y1, x2, y2 = [float(v) for v in box]
        w, h = x2 - x1, y2 - y1
        px, py = w * self.pad_frac, h * self.pad_frac
        return [max(0.0, x1 - px), max(0.0, y1 - py),
                min(float(img_w), x2 + px), min(float(img_h), y2 + py)]

    @staticmethod
    def blur_radius_for(box_height, blur_radius=None):
        """v2: blur radius scales with the face size — a small distant
        face needs a small radius, a big near face a big one. The
        fixed 24 px radius (min_dim // 30) over-blurred small faces
        and smeared crowds (EVAL-REPORT.md §5). An explicit
        blur_radius overrides the per-box value (test/legacy path)."""
        if blur_radius is not None:
            return int(blur_radius)
        return max(8, int(box_height) // 4)

    def apply_blur(self, frame, blur_boxes, blur_radius=None,
                   feather=12):
        """Paint feathered blur onto ONE frame (PIL Image, RGB).

        blur_boxes: the list returned by update(). Allowlisted entries
        are skipped (never blurred). Returns a NEW image; the input is
        not modified. Call once per frame, in stream order — the video
        is never cut or rejoined.

        v2: the blur radius is per-box (max(8, box_height // 4)) —
        each box is blurred from its own crop, so small faces get a
        small radius and big faces a big one. An explicit blur_radius
        keeps the old single-pass behaviour for all boxes.
        """
        img_w, img_h = frame.size
        todo = [b for b in blur_boxes if not b["allowlisted"]]
        if not todo:
            return frame.copy()
        if blur_radius is not None:
            # Legacy single-pass path (explicit radius for all boxes).
            blurred = frame.filter(
                ImageFilter.GaussianBlur(int(blur_radius)))
            mask = Image.new("L", (img_w, img_h), 0)
            draw = ImageDraw.Draw(mask)
            for b in todo:
                x1, y1, x2, y2 = self.padded_box(b["box"], img_w, img_h)
                r = min(x2 - x1, y2 - y1) * 0.25
                draw.rounded_rectangle([x1, y1, x2, y2], radius=r,
                                       fill=255)
            mask = mask.filter(ImageFilter.GaussianBlur(feather))
            return Image.composite(blurred, frame, mask)
        # Per-box path: blur each box's own crop at its own radius.
        # Source is the running output (not the original frame) so
        # overlapping boxes keep each other's blur instead of
        # un-blurring it.
        out = frame.copy()
        margin = feather * 3  # crop margin for the feathered mask edge
        for b in todo:
            x1, y1, x2, y2 = self.padded_box(b["box"], img_w, img_h)
            radius = self.blur_radius_for(
                b["box"][3] - b["box"][1])
            cx1 = max(0, int(x1) - margin)
            cy1 = max(0, int(y1) - margin)
            cx2 = min(img_w, int(math.ceil(x2)) + margin)
            cy2 = min(img_h, int(math.ceil(y2)) + margin)
            if cx2 <= cx1 or cy2 <= cy1:
                continue
            crop = out.crop((cx1, cy1, cx2, cy2))
            blurred = crop.filter(ImageFilter.GaussianBlur(radius))
            mask = Image.new("L", (cx2 - cx1, cy2 - cy1), 0)
            draw = ImageDraw.Draw(mask)
            r = min(x2 - x1, y2 - y1) * 0.25
            draw.rounded_rectangle(
                [x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1],
                radius=r, fill=255)
            mask = mask.filter(ImageFilter.GaussianBlur(feather))
            out.paste(Image.composite(blurred, crop, mask),
                      (cx1, cy1))
        return out

    # -- eval hooks ---------------------------------------------------

    def _log(self, frame_idx, t, track, event, blurred):
        self.events.append({
            "frame": int(frame_idx),
            "t": round(float(t), 3),
            "track_id": int(track.id),
            "box": [round(float(v), 1) for v in track.box],
            "blurred": bool(blurred),
            "event": event,
            "allowlisted": bool(track.allowlisted),
        })

    def get_events(self):
        """Full per-frame event log (list of dicts)."""
        return list(self.events)

    def summary(self):
        """Counts of new / lost / re-id events + live/lost tracks."""
        counts = {"new": 0, "lost": 0, "reid": 0, "update": 0,
                  "grace": 0}
        for e in self.events:
            ev = e["event"]
            if ev.startswith("reid"):
                counts["reid"] += 1
            elif ev in counts:
                counts[ev] += 1
        counts["live_tracks"] = len(self.tracks)
        counts["lost_tracks"] = len(self.lost)
        counts["total_ids_issued"] = self.next_id - 1
        counts["dropped_oversize"] = self.n_dropped_oversize
        return counts


def summarize_events(events):
    """Tiny eval helper: ID-switch proxy + flicker inputs from a log.

    Returns {"n_new_ids": int, "n_reid": int, "n_lost": int,
    "frames_with_blur": int, "frames_total": int}. Flicker rate itself
    needs ground truth (which frames had a visible face) — the eval
    script joins these events with GT; see test_tracker.py.
    """
    n_new = sum(1 for e in events if e["event"] == "new")
    n_reid = sum(1 for e in events if e["event"].startswith("reid"))
    n_lost = sum(1 for e in events if e["event"] == "lost")
    frames = sorted({e["frame"] for e in events})
    blurred_frames = {e["frame"] for e in events if e["blurred"]}
    return {"n_new_ids": n_new, "n_reid": n_reid, "n_lost": n_lost,
            "frames_with_blur": len(blurred_frames),
            "frames_total": (max(frames) + 1) if frames else 0}
